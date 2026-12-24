"""工具层单元测试：不经过 MCP，直接测函数的行为和错误提示。"""
import json

import pytest

from wastewater_copilot.tools import MAX_ROWS, Toolkit, ToolInputError


@pytest.fixture(scope="module")
def tk():
    return Toolkit()


def test_overview_finds_gap(tk):
    ov = tk.get_data_overview()
    assert len(ov["segments"]) == 2
    assert ov["gaps"][0]["from"].startswith("2026-03-25")
    assert {f["name"] for f in ov["fields"]} >= {"in1_ph", "hs_in_pv", "in_flo"}


def test_query_auto_downsamples(tk):
    q = tk.query_sensor_data(["in1_ph", "in_flo"], "2026-04-02 00:00", "2026-04-09 00:00")
    assert len(q["rows"]) <= MAX_ROWS
    assert q["interval"] == "1h"
    assert q["stats"]["in1_ph"]["count"] > 1000  # 统计量基于原始分钟数据


def test_query_upgrades_too_fine_interval(tk):
    q = tk.query_sensor_data(["in1_ph"], "2026-04-02 00:00", "2026-04-09 00:00", interval="1min")
    assert q["interval"] != "1min" and q["note"]


def test_results_are_json_serializable(tk):
    for result in [tk.get_data_overview(), tk.predict_hs_dosage("2026-04-08 14:00"),
                   tk.query_sensor_data(["in1_ph"], "2026-04-08 10:00", "2026-04-08 12:00")]:
        json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_predict_returns_trace(tk):
    d = tk.predict_hs_dosage("2026-04-08 14:00", ph_target=3.6)
    assert d["final_hs_per"] > 0 and len(d["trace"]) >= 5


def test_replay_summary(tk):
    r = tk.replay_hs_dosage("2026-04-08 12:00", "2026-04-08 13:00")
    assert r["minutes"] == 61
    assert r["add_acid_minutes"] + r["reduce_acid_minutes"] == 61
    assert len(r["rows"]) <= 61


def test_lag_finds_acid_effect(tk):
    """加酸后几分钟 pH 下降：反向相关应出现在 1~10 分钟。"""
    r = tk.estimate_lag("hs_in_pv", "in1_ph", "2026-04-02 00:00", "2026-04-10 11:00", 30)
    assert 1 <= r["opposite_direction"]["lag_minutes"] <= 10
    assert r["opposite_direction"]["corr"] < -0.2


def test_logs_search(tk):
    r = tk.search_algorithm_logs(keyword="硬边界")
    if not r["available_dates"]:
        pytest.skip("本地没有原项目日志")
    assert all("硬边界" in line["message"] for line in r["lines"])


@pytest.mark.parametrize("call, hint", [
    (lambda tk: tk.query_sensor_data(["ph"], "2026-04-08 10:00", "2026-04-08 12:00"), "可用字段"),
    (lambda tk: tk.query_sensor_data(["in1_ph"], "2026-04-08 12:00", "2026-04-08 10:00"), "必须早于"),
    (lambda tk: tk.query_sensor_data(["in1_ph"], "2026-03-28 00:00", "2026-03-29 00:00"), "get_data_overview"),
    (lambda tk: tk.predict_hs_dosage("2025-01-01"), "可用数据范围"),
    (lambda tk: tk.predict_hs_dosage("明天下午"), "YYYY-MM-DD"),
    (lambda tk: tk.replay_hs_dosage("2026-04-08 00:00", "2026-04-09 00:00"), "最长"),
])
def test_errors_tell_llm_how_to_fix(tk, call, hint):
    """错误消息里要有"怎么改"的线索，LLM 才能自我纠正。"""
    with pytest.raises(ToolInputError, match=hint):
        call(tk)


def test_submit_goes_through_sink_and_value_comes_from_model():
    class Recorder:
        def __init__(self): self.published = []
        def publish_hs(self, d): self.published.append(d)

    rec = Recorder()
    tk2 = Toolkit(sink=rec)
    r = tk2.submit_hs_dosage("2026-04-08 14:00", reason="测试：目标 pH 调整", ph_target=3.8)
    assert r["submitted"] and len(rec.published) == 1
    assert r["final_hs_per"] == tk2.predict_hs_dosage("2026-04-08 14:00", ph_target=3.8)["final_hs_per"]
    with pytest.raises(ToolInputError, match="reason"):
        tk2.submit_hs_dosage("2026-04-08 14:00", reason="")

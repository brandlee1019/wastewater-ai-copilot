"""
Agent 工具层：与协议无关的普通 Python 函数。
MCP server（第 1 步）、LangGraph Agent（第 3 步）和单元测试都调用这里。

这些函数是写给 LLM 用的，所以有三条规矩：
1. 输入用简单类型（字符串时间、字段名、数字），LLM 容易填对
2. 输出是可 JSON 序列化的 dict，而且体积受控：工具结果会整段塞进上下文窗口，按 token 计费
3. 出错抛 ToolInputError，消息里要告诉 LLM 怎么改（可用字段、可用时间范围……）
"""
import json
import math
import re
from functools import cached_property

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, Settings
from .data.schema import FIELDS, TIME_COL, validate_columns
from .data.sources import DataSource, make_data_source
from .hs import HsParams, HsPredictor
from .hs.service import DEFAULT_MODEL
from .rag import KnowledgeBase
from .sinks import ActionSink, SqliteDryRunSink, make_sink

MAX_ROWS = 200            # 单次查询最多返回多少行
MAX_REPLAY_MINUTES = 360  # 单次回放最长 6 小时
GAP_MINUTES = 30          # 相邻记录间隔超过多少分钟算断档
INTERVALS = ["1min", "5min", "10min", "30min", "1h", "2h", "6h", "1D"]
LOG_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.\d+)? \| (.*)$")


class ToolInputError(ValueError):
    """调用方（通常是 LLM）传错了参数。消息会原样返回给 LLM，让它自己改。"""


def _clean(v, ndigits=4):
    """把 numpy / pandas 类型转成 JSON 友好的 Python 类型，顺便控制小数位数。"""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), ndigits)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


class Toolkit:
    def __init__(self, settings: Settings | None = None, source: DataSource | None = None,
                 sink: ActionSink | SqliteDryRunSink | None = None):
        self.settings = settings or Settings.from_env()
        self._source = source
        self._sink = sink

    # 数据和模型懒加载：server 启动不卡，第一次用到时才读
    @cached_property
    def source(self) -> DataSource:
        return self._source or make_data_source(self.settings)

    @cached_property
    def knowledge(self) -> KnowledgeBase:
        return KnowledgeBase(self.settings.knowledge_dir, self.settings.embed_model, PROJECT_ROOT / "outputs")

    @cached_property
    def sink(self) -> ActionSink | SqliteDryRunSink:
        return self._sink or make_sink(self.settings)

    @cached_property
    def predictor(self) -> HsPredictor:
        return HsPredictor(self.source, self.settings.model_dir / DEFAULT_MODEL)

    # ── 参数校验 ──────────────────────────────────────────────

    def _time(self, value: str, name: str) -> pd.Timestamp:
        try:
            t = pd.Timestamp(value)
        except (ValueError, TypeError):
            raise ToolInputError(f"{name}='{value}' 不是合法时间，请用 'YYYY-MM-DD HH:MM' 格式")
        lo, hi = self.source.time_range()
        if not lo <= t <= hi:
            raise ToolInputError(f"{name}={t} 超出可用数据范围 {lo} ~ {hi}")
        return t

    def _span(self, start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        t0, t1 = self._time(start, "start"), self._time(end, "end")
        if t0 >= t1:
            raise ToolInputError(f"start ({t0}) 必须早于 end ({t1})")
        return t0, t1

    @staticmethod
    def _fields(fields: list[str]) -> list[str]:
        if not fields:
            raise ToolInputError("fields 不能为空，可先调用 describe_fields 查看可用字段")
        try:
            return validate_columns(list(fields))
        except ValueError as e:
            raise ToolInputError(str(e))

    # ── 工具 ──────────────────────────────────────────────────

    def get_data_overview(self) -> dict:
        """数据覆盖情况：总时间范围、连续段、断档、每个字段有数据的时段。"""
        lo, hi = self.source.time_range()
        df = self.source.fetch_range(lo, hi, list(FIELDS))
        gap = df[TIME_COL].diff().dt.total_seconds() / 60
        seg_id = (gap > GAP_MINUTES).cumsum()
        segments = [{"start": _clean(g[TIME_COL].iloc[0]), "end": _clean(g[TIME_COL].iloc[-1]), "rows": len(g)}
                    for _, g in df.groupby(seg_id)]
        gaps = [{"from": _clean(df[TIME_COL].iloc[i - 1]), "to": _clean(df[TIME_COL].iloc[i]),
                 "minutes": int(gap.iloc[i])} for i in np.flatnonzero(gap > GAP_MINUTES)]

        fields, missing = [], []
        for name, f in FIELDS.items():
            s = df[name].dropna()
            if s.empty:
                missing.append(name)
                continue
            times = df.loc[s.index, TIME_COL]
            fields.append({"name": name, "label": f.label, "coverage_pct": round(len(s) / len(df) * 100, 1),
                           "first": _clean(times.iloc[0]), "last": _clean(times.iloc[-1])})
        return {"time_range": [_clean(lo), _clean(hi)], "total_rows": len(df), "segments": segments,
                "gaps": gaps, "fields": fields, "fields_without_data": missing}

    def describe_fields(self, names: list[str] | None = None) -> list[dict]:
        """字段字典：含义、单位、合理范围、注意事项。"""
        names = self._fields(names) if names else list(FIELDS)
        return [{"name": n, "label": FIELDS[n].label, "unit": FIELDS[n].unit,
                 "valid_range": FIELDS[n].valid_range, "note": FIELDS[n].note} for n in names]

    def query_sensor_data(self, fields: list[str], start: str, end: str, interval: str | None = None) -> dict:
        """按时间段查询传感器数据，自动降采样到不超过 MAX_ROWS 行，并附统计量。"""
        fields = self._fields(fields)
        t0, t1 = self._span(start, end)
        if interval is not None and interval not in INTERVALS:
            raise ToolInputError(f"interval='{interval}' 不支持，可选 {INTERVALS}")

        span_min = (t1 - t0).total_seconds() / 60
        fits = [i for i in INTERVALS if span_min / (pd.Timedelta(i).total_seconds() / 60) <= MAX_ROWS]
        auto = fits[0] if fits else INTERVALS[-1]
        note = None
        if interval is None:
            interval = auto
        elif INTERVALS.index(interval) < INTERVALS.index(auto):
            note = f"按 {interval} 会超过 {MAX_ROWS} 行，已自动放大到 {auto}"
            interval = auto

        raw = self.source.fetch_range(t0, t1, fields)
        if raw[fields].notna().sum().sum() == 0:
            raise ToolInputError(f"{t0} ~ {t1} 内这些字段没有数据，可调用 get_data_overview 查看各字段的覆盖时段")
        stats = {}
        for c in fields:
            s = raw[c].dropna()
            stats[c] = None if s.empty else {k: _clean(v) for k, v in {
                "count": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max(),
                "first": s.iloc[0], "last": s.iloc[-1]}.items()}
        rows = raw.set_index(TIME_COL)[fields].resample(interval).mean().dropna(how="all").reset_index()
        return {"start": str(t0), "end": str(t1), "interval": interval, "note": note,
                "stats": stats, "rows": _records(rows)}

    def predict_hs_dosage(self, as_of: str, ph_target: float | None = None, last_hs: float | None = None) -> dict:
        """在历史某一分钟运行硫酸加药模型，返回下发值和逐步决策轨迹。"""
        t = self._time(as_of, "as_of")
        params = HsParams(ph_target=ph_target if ph_target is not None else self.settings.ph_target)
        try:
            d = self.predictor.predict(params, last_hs=last_hs, as_of=t)
        except ValueError as e:
            raise ToolInputError(str(e))
        return {k: _clean(v) if k != "trace" else v for k, v in d.to_dict().items()}

    def search_knowledge(self, query: str, top_k: int = 5) -> dict:
        """检索工艺知识库（控制逻辑、传感器、COD 联动、芬顿原理、排查手册），返回带出处的段落。"""
        if not query or not query.strip():
            raise ToolInputError("query 不能为空，请用一句话描述要查的问题")
        if not 1 <= top_k <= 8:
            raise ToolInputError("top_k 取 1–8")
        kb = self.knowledge
        hits = kb.search(query, top_k=top_k)
        return {
            "query": query,
            "retrieval": "bm25（向量模型不可用）" if kb.dense is None else "dense",
            "hits": [h.to_dict(max_chars=600) for h in hits],
            "note": "引用时写出 citation；reviewed=false 的段落是通用知识、未经本厂工程师审核，引用时要注明。"
                    "检索结果按相关度排序，但不保证一定包含答案，没有相关内容时如实说明。",
        }

    def submit_hs_dosage(self, as_of: str, reason: str, ph_target: float | None = None,
                         approval_id: str | None = None) -> dict:
        """
        【写操作】按指定目标 pH 重新运行模型，把结果下发到控制系统（默认 dry-run，只记 outputs/actions.jsonl）。
        安全设计：下发值永远由模型 + 限幅逻辑算出，LLM 只能选"用哪个目标 pH"，不能直接填一个数，
        所以再离谱的 LLM 输出也越不过均值限幅和步长限幅这两道闸。
        """
        if not reason or len(reason.strip()) < 5:
            raise ToolInputError("reason 必须写明下发理由（会进入审计记录）")
        sink = self.sink
        params = HsParams(ph_target=ph_target if ph_target is not None else self.settings.ph_target)
        if isinstance(sink, SqliteDryRunSink):
            if not approval_id or not re.fullmatch(r"[0-9a-f]{64}", approval_id):
                raise ToolInputError("持久化模拟执行需要工作流提供审批 ID")
            request = json.dumps({"as_of": as_of, "reason": reason, "ph_target": params.ph_target},
                                 sort_keys=True, ensure_ascii=False)
            try:
                existing = sink.find_submission(approval_id, request)
            except ValueError as e:
                raise ToolInputError(str(e)) from e
            if existing is not None:
                return existing
        t = self._time(as_of, "as_of")
        try:
            d = self.predictor.predict(params, as_of=t)
        except ValueError as e:
            raise ToolInputError(str(e))
        result = {"submitted": True, "sink": type(sink).__name__, "as_of": str(t),
                  "ph_target": params.ph_target, "final_hs_per": _clean(d.final_hs_per), "reason": reason}
        if isinstance(sink, SqliteDryRunSink):
            try:
                return sink.record_submission(approval_id, request, d, result)
            except ValueError as e:
                raise ToolInputError(str(e)) from e
        sink.publish_hs(d)
        return result

    def replay_hs_dosage(self, start: str, end: str, ph_target: float | None = None) -> dict:
        """逐分钟回放模型决策（上一次输出作为下一次的 last_hs），返回汇总和抽样明细。"""
        t0, t1 = self._span(start, end)
        if (t1 - t0) > pd.Timedelta(minutes=MAX_REPLAY_MINUTES):
            raise ToolInputError(f"回放区间最长 {MAX_REPLAY_MINUTES} 分钟，请缩短或分段调用")
        params = HsParams(ph_target=ph_target if ph_target is not None else self.settings.ph_target)
        rows, last_hs = [], None
        for t in pd.date_range(t0, t1, freq="1min"):
            try:
                d = self.predictor.predict(params, last_hs=last_hs, as_of=t)
            except ValueError:
                continue  # 断档附近数据不足，跳过该分钟
            last_hs = d.final_hs_per
            rows.append(d)
        if not rows:
            raise ToolInputError("该区间内没有足够的连续数据完成任何一次预测")

        df = pd.DataFrame([{"time": d.time, "in1_ph": d.in1_ph, "direction": d.direction,
                            "pred_hs_per": d.pred_hs_per, "after_band": d.after_band,
                            "final_hs_per": d.final_hs_per} for d in rows])
        step = max(1, math.ceil(len(df) / 60))
        hs, ph = df["final_hs_per"], df["in1_ph"]
        return {
            "ph_target": params.ph_target,
            "minutes": len(df),
            "final_hs_per": {k: _clean(v) for k, v in {
                "first": hs.iloc[0], "last": hs.iloc[-1], "min": hs.min(), "max": hs.max(), "mean": hs.mean()}.items()},
            "in1_ph": {k: _clean(v) for k, v in {"min": ph.min(), "max": ph.max(), "mean": ph.mean()}.items()},
            "add_acid_minutes": int((df["direction"] > 0).sum()),
            "reduce_acid_minutes": int((df["direction"] < 0).sum()),
            "band_limited_minutes": int((df["after_band"] != df["pred_hs_per"]).sum()),
            "step_limited_minutes": int((df["final_hs_per"] != df["after_band"]).sum()),
            "sample_every_minutes": step,
            "rows": _records(df.iloc[::step]),
        }

    def estimate_lag(self, cause: str, effect: str, start: str, end: str, max_lag_minutes: int = 60) -> dict:
        """
        估计 cause 变化后多久影响到 effect：对两条序列的一阶差分做互相关。

        同向、反向最强的滞后分开报告，而不是只报一个"最强滞后"：
        例如 hs_in_pv→in1_ph，lag=0 时是正相关（流量同时推高了加酸量和 pH，是共同原因），
        3~4 分钟后才是加酸真正带来的 pH 下降。只报最强的那个会误导。
        """
        self._fields([cause, effect])
        t0, t1 = self._span(start, end)
        if not 1 <= max_lag_minutes <= 360:
            raise ToolInputError("max_lag_minutes 取值 1~360")
        raw = self.source.fetch_range(t0, t1, [cause, effect]).set_index(TIME_COL)
        df = raw.resample("1min").mean().interpolate(limit=5)
        # 先 5 分钟平滑再差分：去掉探头噪声，只看"变化"之间的关系
        dx = df[cause].rolling(5).mean().diff()
        dy = df[effect].rolling(5).mean().diff()
        if min(dx.notna().sum(), dy.notna().sum()) < 120:
            raise ToolInputError("有效数据不足 120 分钟，请选择更长或数据更完整的时间段")
        corr = pd.Series({lag: dx.corr(dy.shift(-lag)) for lag in range(max_lag_minutes + 1)}).dropna()
        pos, neg = int(corr.idxmax()), int(corr.idxmin())

        def describe(lag, label):
            r = float(corr[lag])
            strength = "很弱，不可靠" if abs(r) < 0.2 else "中等" if abs(r) < 0.5 else "较强"
            same_time = "；lag=0 表示同时变化，常由共同原因（如流量）驱动，不代表因果" if lag == 0 else ""
            return f"{label}：{cause} 变化后约 {lag} 分钟 {effect} 跟着变，r={r:.2f}（{strength}）{same_time}"

        return {
            "cause": cause, "effect": effect, "start": str(t0), "end": str(t1),
            "same_direction": {"lag_minutes": pos, "corr": round(float(corr[pos]), 3)},
            "opposite_direction": {"lag_minutes": neg, "corr": round(float(corr[neg]), 3)},
            "interpretation": [describe(pos, "同向最强"), describe(neg, "反向最强")],
        }

    def search_algorithm_logs(self, keyword: str | None = None, date: str | None = None, limit: int = 30) -> dict:
        """检索原项目算法日志（硫酸预测的每次决策、限幅触发、报错等）。"""
        files = sorted(self.settings.log_dir.glob("**/hspred_*.log"))
        available = sorted({f.stem.split("_")[1] for f in files})
        if date:
            try:
                day = pd.Timestamp(date).strftime("%Y%m%d")
            except ValueError:
                raise ToolInputError(f"date='{date}' 不是合法日期，请用 'YYYY-MM-DD'")
            files = [f for f in files if f.stem.endswith(day)]
        limit = max(1, min(limit, 100))
        hits = []
        for f in files:
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                m = LOG_LINE.match(line)
                if m and (not keyword or keyword in m.group(2)):
                    hits.append({"time": m.group(1), "source": f.parent.name, "message": m.group(2)})
        hits.sort(key=lambda h: h["time"])
        return {"total_matches": len(hits), "returned": min(len(hits), limit),
                "available_dates": [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in available],
                "lines": hits[-limit:]}

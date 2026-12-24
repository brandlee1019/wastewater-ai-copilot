"""
字段字典：把 "列名 → 含义 / 单位 / 合理范围 / 注意事项" 写成结构化数据。

现在它用来做查询字段白名单；后面会直接喂给 LLM（text-to-SQL 和诊断的上下文），
所以描述要写给"第一次接触这个厂的工程师"看。单位不确定的标注为"待确认"。
"""
from dataclasses import dataclass

TIME_COL = "create_time"


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    unit: str = ""
    valid_range: tuple[float, float] | None = None
    note: str = ""


FIELDS: dict[str, Field] = {f.name: f for f in [
    # ── pH ──
    Field("in1_ph", "加酸后管道 pH", "pH", (3.0, 4.5),
          "探头在浓硫酸投加点后约 2min 处、硫酸亚铁投加点上游；受进水流量影响波动很大。"
          "单步跳变 >0.2 视为探头尖峰。硫酸模型 v2 的调控目标。"),
    Field("fenton1_ph", "芬顿 1 号 pH", "pH"),
    Field("fenton2_ph", "芬顿 2 号 pH", "pH"),
    Field("fenton3_ph", "芬顿反应区 pH", "pH", note="2026-03-20 后才有数据；探头已钝化、数值几乎不变，不可靠，不要用于控制。"),
    # ── 流量 ──
    Field("in_flo", "进水流量", "m³/h（待确认）", note="in_flo<100 视为停水/低负荷，计算吨水药耗时应排除。"),
    # ── 加药 ──
    Field("hs_in_pv", "浓硫酸投加流量", "L/h（待确认）", note="HS=浓硫酸，用于降 pH。吨水药耗 hs_per = hs_in_pv / in_flo。"),
    Field("hs_out_pv", "浓硫酸出口流量"),
    Field("fs_out_pv", "硫酸亚铁投加流量", note="FS=硫酸亚铁，投加点在 in1_ph 探头下游，对 in1_ph 无因果影响。"),
    Field("ho_in_pv", "双氧水投加流量（入口）", note="HO=双氧水。ho_out_pv 很不稳定，分析时用 ho_in_pv 代替。"),
    Field("ho_out_pv", "双氧水投加流量（出口）", note="很不稳定，不建议使用。"),
    Field("oh1_pv", "碱 1 投加量", note="2026-03-20 后才有数据。"),
    Field("oh2_pv", "碱 2 投加量", note="2026-03-20 后才有数据。"),
    # ── 设定值 ──
    Field("hs_per_sp", "浓硫酸吨水药耗设定值"),
    Field("fs_per_sp", "硫酸亚铁吨水药耗设定值"),
    Field("ho_per_sp", "双氧水吨水药耗设定值"),
    # ── 水质 ──
    Field("in_cod", "进水 COD", "mg/L", note="进水→出水检测滞后约 5–6 小时。"),
    Field("in_cod1", "芬顿进水 COD", "mg/L", note="该产线 COD 模型看的是芬顿进水 COD；2026-03-20 后才有数据。"),
    Field("out_cod", "出水 COD", "mg/L", note="单值与上一值变化超过 ±15% 视为异常。"),
    Field("out_tp", "出水总磷", "mg/L"),
    Field("out_tn", "出水总氮", "mg/L"),
    Field("in_tn", "进水总氮", "mg/L"),
    Field("out_nhn", "出水氨氮", "mg/L"),
]}


def validate_columns(columns: list[str]) -> list[str]:
    """字段白名单：只允许查询字典里登记过的列，防止拼出任意 SQL。"""
    unknown = [c for c in columns if c not in FIELDS]
    if unknown:
        raise ValueError(f"未知字段: {unknown}，可用字段: {sorted(FIELDS)}")
    return columns

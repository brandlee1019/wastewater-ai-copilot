"""
硫酸控制后处理：模型输出 → 方向修正 → N 小时均值限幅 → 相对上次输出的步长限幅。

原脚本里这段逻辑和读库、写库、打日志混在一个函数里，且没有返回值。
这里拆成纯函数，每一步的中间结果都记进 HsDecision.trace，
这条"决策轨迹"就是后面 Agent 回答"为什么这次加了这么多酸"的依据。
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class HsParams:
    ph_target: float = 3.6       # in1_ph 目标值，调用方通常传 Settings.ph_target
    num: int = 500               # 预测时取最近多少条数据
    limit_hour: int = 2          # 用近 N 小时药耗均值做限幅
    percent_low: float = 20      # 低于均值多少 % 截断
    percent_high: float = 20     # 高于均值多少 % 截断


@dataclass
class HsDecision:
    time: pd.Timestamp
    in1_ph: float
    ph_target: float
    model_raw: float           # 模型输出的药耗增量（未修正）
    direction: int             # +1 加酸 / -1 减酸（由 pH 偏差决定）
    model_adjusted: float      # 经方向一致性修正后的增量
    hs_per_lag: float          # 当前（滞后 2min）吨水药耗
    pred_hs_per: float         # 模型给出的吨水药耗
    band_low: float
    band_high: float
    after_band: float          # 均值限幅后
    last_hs: float             # 上一次下发值
    step_percent: float        # 相对上次允许的变化幅度 %
    step_low: float
    step_high: float
    final_hs_per: float        # 最终下发的吨水药耗
    hs_flow: float             # 对应投加流量 = 进水流量 × 吨水药耗
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = str(self.time)
        return d


def apply_direction(df: pd.DataFrame, y_pred: np.ndarray) -> pd.Series:
    """pH 偏差方向与 pH 变化趋势相反（已在往目标走）→ 增量缩到 0.2 倍；同向（越走越远）→ 放大 1.3 倍。"""
    agree = df["direction"] * np.sign(df["ph_diff"])
    y = np.where(agree == -1, y_pred * 0.2, y_pred)
    return pd.Series(np.where(agree == 1, y * 1.3, y), index=df.index)


def band_limit(pred: float, mean: float, p_low: float, p_high: float) -> tuple[float, float, float]:
    """限制在 [均值×(1-p_low), 均值×(1+p_high)]。"""
    low, high = mean * (1 - p_low), mean * (1 + p_high)
    return min(max(pred, low), high), low, high


def step_percent_for(ph_mean: float, ph_target: float) -> float:
    """pH 离目标越远，允许相对上次的调整幅度越大（单位 %）。"""
    gap = abs(ph_mean - ph_target)
    if gap < 0.15:
        return 0.5
    if gap < 0.25:
        return 0.8
    if gap > 0.5:
        return 1.6
    return 1.0


def decide(features: pd.DataFrame, y_pred: np.ndarray, last_hs: float, params: HsParams) -> HsDecision:
    """根据特征表和模型输出，计算最后一个时刻的下发值。"""
    adjusted = apply_direction(features, y_pred)
    row = features.iloc[-1]
    raw, adj = float(y_pred[-1]), float(adjusted.iloc[-1])
    direction = int(row["direction"])
    pred = round(float(row["hs_per_lag"] + direction * adj), 3)

    after_band, low, high = band_limit(
        float(row["hs_per_lag"] + direction * adj), float(row["hs_per_hours"]),
        params.percent_low / 100, params.percent_high / 100)
    after_band, low, high = round(after_band, 3), round(low, 3), round(high, 3)

    agree = direction * np.sign(row["ph_diff"])
    agree_text = {1: "与偏差同向（越走越远），放大 1.3 倍", -1: "与偏差反向（正在回归），缩至 0.2 倍"}.get(agree, "为 0，不修正")
    ph_mean = float(features["in1_ph"].iloc[-5:].mean())
    pct = step_percent_for(ph_mean, params.ph_target)
    last_hs = round(float(last_hs), 3)
    step_low, step_high = round(last_hs * (100 - pct) / 100, 3), round(last_hs * (100 + pct) / 100, 3)
    final = min(max(step_low, after_band), step_high)

    trace = [
        f"当前 in1_ph={row['in1_ph']:.3f}，目标 {params.ph_target}，去趋势后偏差均值 {row['ph_delta_mean']:+.3f} → "
        f"方向 {'加酸' if direction > 0 else '减酸'}",
        f"模型增量 {raw:.4f}；pH 变化趋势{agree_text} → {adj:.4f}",
        f"当前药耗 {row['hs_per_lag']:.4f} {'+' if direction > 0 else '-'} 增量 → 模型建议 {pred}",
        f"{params.limit_hour}h 均值 {row['hs_per_hours']:.4f}，允许区间 [{low}, {high}] → {after_band}"
        + ("（触发均值限幅）" if after_band != pred else ""),
        f"近 5 分钟 pH 均值 {ph_mean:.3f}，距目标 {abs(ph_mean - params.ph_target):.3f} → 本次最多变化 ±{pct}%，"
        f"上次 {last_hs}，允许 [{step_low}, {step_high}] → 最终 {final}"
        + ("（触发步长限幅）" if final != after_band else ""),
    ]
    return HsDecision(
        time=row["create_time"], in1_ph=float(row["in1_ph"]), ph_target=params.ph_target,
        model_raw=raw, direction=direction, model_adjusted=adj, hs_per_lag=float(row["hs_per_lag"]),
        pred_hs_per=pred, band_low=low, band_high=high, after_band=after_band,
        last_hs=last_hs, step_percent=pct, step_low=step_low, step_high=step_high,
        final_hs_per=final, hs_flow=round(float(row["in_flo"]) * final, 2), trace=trace,
    )

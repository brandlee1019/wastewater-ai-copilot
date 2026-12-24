"""
硫酸预测服务：把 数据源 → 特征 → 模型 → 后处理 → 下发 串起来。

这一层是后面 MCP 工具直接调用的入口，所以：
- 依赖（数据源、写出口）从外面传进来，不读全局变量
- 返回结构化的 HsDecision，而不是 print / 只写日志
"""
from pathlib import Path

import joblib
import pandas as pd

from ..data.schema import TIME_COL
from ..data.sources import DataSource
from .controller import HsDecision, HsParams, decide
from .features import FEATURE_COLS, RAW_COLS, build_predict_features

DEFAULT_MODEL = "hs_dosage_model.pkl"
LAST_HS_WINDOW = 30  # 没有上次下发值时，用最近 30 分钟实际吨水药耗代替


def recent_actual_hs_per(raw: pd.DataFrame) -> float:
    """最近 30 分钟实际吨水药耗（排除 in_flo<=100 的停水时段）= Σ硫酸流量 / Σ进水流量。"""
    df = raw.tail(90)
    df = df[df["in_flo"] > 100].tail(LAST_HS_WINDOW)
    return float(df["hs_in_pv"].sum() / df["in_flo"].sum())


def max_gap_minutes(raw: pd.DataFrame) -> float:
    """窗口内相邻两条记录的最大时间间隔。间隔过大说明数据断档，滚动特征不可信。"""
    return float(raw[TIME_COL].diff().max().total_seconds() / 60)


class HsPredictor:
    def __init__(self, source: DataSource, model_path: Path):
        self.source = source
        self.model = joblib.load(model_path)

    def predict(self, params: HsParams | None = None, last_hs: float | None = None,
                as_of: pd.Timestamp | None = None) -> HsDecision:
        params = params or HsParams()
        raw = self.source.fetch_recent(params.num, RAW_COLS, as_of=as_of)
        features = build_predict_features(raw, params.ph_target, params.limit_hour)
        if features.empty:
            raise ValueError(f"有效数据不足：取到 {len(raw)} 条，特征计算后为空（至少需要约 "
                             f"{params.limit_hour * 60 + 60} 条连续数据）")
        y_pred = self.model.predict(features[FEATURE_COLS])

        note = None
        if last_hs is None:
            last_hs = recent_actual_hs_per(raw)
            note = f"无上次下发值，用最近 {LAST_HS_WINDOW} 分钟实际吨水药耗 {last_hs:.4f} 代替"

        decision = decide(features, y_pred, last_hs, params)
        if note:
            decision.trace.insert(0, note)
        gap = max_gap_minutes(raw)
        if gap > 5:
            decision.trace.insert(0, f"⚠ 数据窗口内存在 {gap:.0f} 分钟断档，滚动特征可能失真，结果仅供参考")
        return decision

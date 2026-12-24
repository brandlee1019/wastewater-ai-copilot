"""
硫酸模型特征工程，移植自 copilot/copilot/code/copilot_hs_predict1.py（v2.0，in1_ph 为调控目标）。

原脚本里训练和预测各写了一遍几乎相同的特征代码，这里合成一份，
训练/预测的差异用参数显式表达。所有函数：DataFrame 进，DataFrame 出，不读库、不写库。
"""
import numpy as np
import pandas as pd

from ..data.schema import TIME_COL

RAW_COLS = ["in1_ph", "hs_in_pv", "in_flo"]
FEATURE_COLS = [
    "in1_ph_detrended",       # 去趋势后的 pH（消除流量偏差）
    "in1_ph_reverse",         # 反向 pH（H+ 浓度域）
    "target_ph_reverse",      # 反向目标 pH
    "ph_delta_mean_abs",      # pH 与目标值偏差绝对值
    "ph_diff",                # pH 变化率
    "ph_reverse_delta",       # H+ 浓度域偏差
    "ph_reverse_delta_mean",  # H+ 浓度域偏差平滑
    "in_flo_diff",            # 流量变化率（流量突变影响 pH 读数）
]
DETREND_WIN = 60  # 流量去趋势滑动窗口（分钟）
T_PH = 2          # in1_ph 响应时间约 2min：训练时用 2min 后的 pH 作 target
T_HS_LAG = 2      # 硫酸药耗滞后 2min


# ==================== 异常检测 ====================

def detect_in1_ph_outliers(series: pd.Series) -> pd.Series:
    """in1_ph 专用：物理范围越界 | 3σ 全局异常 | 单步突变 >0.2。返回 True=异常。"""
    diff_abs = series.diff().abs()
    mean, std = series.mean(), series.std()
    range_bad = (series <= 3) | (series >= 4.5)
    sigma_bad = (series < mean - 3 * std) | (series > mean + 3 * std)
    jump_bad = diff_abs > 0.2
    return range_bad | sigma_bad | jump_bad


def detect_common_outliers(series: pd.Series) -> pd.Series:
    """通用（hs_in_pv、in_flo）：3σ + 突变检测。"""
    mean, std = series.mean(), series.std()
    diff_abs = series.diff().abs()
    sigma_bad = (series < mean - 3 * std) | (series > mean + 3 * std)
    trend_bad = diff_abs > 3 * diff_abs.std()
    return sigma_bad | trend_bad


def clean_outliers_train(df: pd.DataFrame) -> pd.DataFrame:
    """训练：异常点置 NaN，后续 dropna 删除（数据多，删几个点不影响，且不引入假数据）。"""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    for col in RAW_COLS:
        bad = detect_in1_ph_outliers(df[col]) if col == "in1_ph" else detect_common_outliers(df[col])
        df.loc[bad, col] = np.nan
    return df


def clean_outliers_predict(df: pd.DataFrame, window_minutes: int = 5) -> pd.DataFrame:
    """预测：异常点必须填补而不能删（删行会破坏滚动窗口、还可能删掉最新一行）。"""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    for col in RAW_COLS:
        if col == "in1_ph":
            bad = detect_in1_ph_outliers(df[col])
        else:
            # 预测窗口小，用滑动统计量代替全局统计量
            roll_mean = df[col].rolling(120, min_periods=10).mean().fillna(df[col].mean())
            roll_std = df[col].rolling(120, min_periods=10).std().fillna(df[col].std())
            diff_abs = df[col].diff().abs()
            diff_roll_std = diff_abs.rolling(120, min_periods=10).std().fillna(diff_abs.std())
            bad = (df[col] < roll_mean - 3 * roll_std) | (df[col] > roll_mean + 3 * roll_std) | (diff_abs > 3 * diff_roll_std)
        if bad.sum() == 0:
            continue
        df.loc[bad, col] = np.nan
        df[col] = df[col].ffill()
        df[col] = df[col].fillna(df[col].rolling(window=window_minutes, min_periods=1).median())
        df[col] = df[col].fillna(df[col].median())
    return df


# ==================== 特征 ====================

def ph2h(ph):
    """pH → H+ 浓度。"""
    return 10 ** (-ph)


def detrend_ph_by_flow(df, ph_col, flo_col, window=240, min_periods=30) -> pd.Series:
    """
    去除流量对 pH 的线性影响。滑动窗口内的回归斜率 = 相关系数 × (σ_pH / σ_flo)，
    pH 减去 "斜率 × 流量偏离均值" 就是剔除流量影响后的 pH。
    """
    flo_roll_mean = df[flo_col].rolling(window, min_periods=min_periods).mean()
    ph_roll_std = df[ph_col].rolling(window, min_periods=min_periods).std().replace(0, np.nan)
    flo_roll_std = df[flo_col].rolling(window, min_periods=min_periods).std().replace(0, np.nan)
    roll_corr = df[ph_col].rolling(window, min_periods=min_periods).corr(df[flo_col])
    local_slope = roll_corr * (ph_roll_std / flo_roll_std)
    return df[ph_col] - local_slope * (df[flo_col] - flo_roll_mean)


def _base_features(df: pd.DataFrame) -> pd.DataFrame:
    """训练、预测共用：平滑 → 去趋势 → 吨水药耗 → 滞后。"""
    df["in1_ph_smooth"] = df["in1_ph"].ewm(span=10, adjust=False).mean()
    df["in_flo_smooth"] = df["in_flo"].ewm(span=10, adjust=False).mean()
    df["hs_in_pv_smooth"] = df["hs_in_pv"].ewm(span=10, adjust=False).mean()
    df["in1_ph_detrended"] = detrend_ph_by_flow(
        df, ph_col="in1_ph_smooth", flo_col="in_flo_smooth", window=DETREND_WIN, min_periods=30)
    df["hs_per"] = df["hs_in_pv_smooth"] / df["in_flo_smooth"]
    df["hs_per_lag"] = df["hs_per"].shift(T_HS_LAG)
    df["hs_per_delta"] = abs(df["hs_per_lag"] - df["hs_per"])
    return df


def _target_features(df: pd.DataFrame, reverse_src: str) -> pd.DataFrame:
    """依赖 target_ph 的特征。"""
    df["in1_ph_reverse"] = ph2h(df[reverse_src])
    df["target_ph_reverse"] = ph2h(df["target_ph"])
    df["ph_delta"] = df["in1_ph_detrended"] - df["target_ph"]
    df["ph_delta_mean"] = df["ph_delta"].ewm(span=10, adjust=False).mean()
    df["ph_delta_mean_abs"] = abs(df["ph_delta_mean"])
    df["ph_diff"] = df["in1_ph_detrended"].diff(1).ewm(span=10, adjust=False).mean()
    df["ph_reverse_delta"] = abs(df["in1_ph_reverse"] - df["target_ph_reverse"])
    df["ph_reverse_delta_mean"] = df["ph_reverse_delta"].ewm(span=12, adjust=False).mean()
    df["in_flo_diff"] = df["in_flo_smooth"].diff(1).ewm(span=10, adjust=False).mean()
    return df


def build_train_features(raw: pd.DataFrame) -> pd.DataFrame:
    """训练集：target_ph 是 2min 后真实的 pH。"""
    df = clean_outliers_train(raw[[TIME_COL] + RAW_COLS].astype({c: float for c in RAW_COLS}))
    df = _base_features(df)
    df["target_ph"] = df["in1_ph_smooth"].shift(-T_PH)
    df = _target_features(df, reverse_src="in1_ph_smooth")
    df = df[DETREND_WIN:-T_PH].dropna()
    return df.sort_values(TIME_COL).reset_index(drop=True)


def build_predict_features(raw: pd.DataFrame, ph_target: float, limit_hour: int) -> pd.DataFrame:
    """预测：target_ph 是设定的目标值。"""
    df = clean_outliers_predict(raw[[TIME_COL] + RAW_COLS].astype({c: float for c in RAW_COLS}))
    df = _base_features(df)
    df["target_ph"] = ph_target
    # 注意：原脚本训练时 in1_ph_reverse 基于 in1_ph_smooth，预测时却基于 in1_ph_detrended，
    # 存在训练/预测特征不一致（train/serve skew）。这里先保持与线上行为一致，待确认后再修。
    df = _target_features(df, reverse_src="in1_ph_detrended")
    df["direction"] = np.where(df["ph_delta_mean"] > 0, 1, -1)
    df["hs_per_hours"] = df["hs_per"].rolling(limit_hour * 60).mean()  # 近 N 小时药耗均值，用于限幅
    df = df[DETREND_WIN:].dropna()
    return df.sort_values(TIME_COL).reset_index(drop=True)

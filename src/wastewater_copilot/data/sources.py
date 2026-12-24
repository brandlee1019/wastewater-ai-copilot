"""
数据源抽象：业务代码只认 DataSource 这个"插座"，不关心背后是 CSV 还是 MySQL。

- CsvDataSource：离线模式，读原项目导出的历史数据，支持 as_of "时间旅行"
  （假装现在是历史上的某一分钟，只能看到那之前的数据）
- MySQLDataSource：在线模式，连生产库
"""
from pathlib import Path
from typing import Protocol

import pandas as pd

from .schema import TIME_COL, validate_columns


class DataSource(Protocol):
    def fetch_recent(self, n: int, columns: list[str], as_of: pd.Timestamp | None = None) -> pd.DataFrame:
        """返回截至 as_of（含）的最近 n 条记录，按时间升序，含 create_time 列。"""
        ...

    def fetch_range(self, start: pd.Timestamp, end: pd.Timestamp, columns: list[str]) -> pd.DataFrame:
        """返回 [start, end] 内的原始记录（列缺失的行保留为 NaN）。"""
        ...

    def time_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        ...


class CsvDataSource:
    def __init__(self, paths: list[Path]):
        frames = []
        for p in paths:
            df = pd.read_csv(p)
            time_col = "create_time" if "create_time" in df.columns else "time"
            df[TIME_COL] = pd.to_datetime(df.pop(time_col), format="mixed")
            frames.append(df)
        # 多个导出文件时间上可能重叠：按时间合并，同一分钟保留最后出现的那条
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(subset=TIME_COL, keep="last")
        self._df = df.sort_values(TIME_COL).set_index(TIME_COL, drop=False)

    def fetch_recent(self, n, columns, as_of=None):
        validate_columns(columns)
        df = self._df if as_of is None else self._df.loc[: pd.Timestamp(as_of)]
        # 只取这几列都有值的行，避免拼接不同导出文件时混入缺列的时段
        out = df[[TIME_COL] + columns].dropna(subset=columns).tail(n)
        return out.reset_index(drop=True)

    def fetch_range(self, start, end, columns):
        validate_columns(columns)
        cols = [c for c in columns if c in self._df.columns]
        out = self._df.loc[pd.Timestamp(start): pd.Timestamp(end), [TIME_COL] + cols]
        return out.reindex(columns=[TIME_COL] + columns).reset_index(drop=True)

    def time_range(self):
        return self._df[TIME_COL].iloc[0], self._df[TIME_COL].iloc[-1]


class MySQLDataSource:
    def __init__(self, db_config: dict):
        self._db = db_config

    def fetch_recent(self, n, columns, as_of=None):
        from .db import fetch_recent_by_quarter
        if as_of is not None:
            raise NotImplementedError("在线模式只支持取最新数据")
        cols = ", ".join(["time"] + validate_columns(columns))
        df = fetch_recent_by_quarter(self._db, n, cols)
        df[columns] = df[columns].astype(float)
        return df

    def fetch_range(self, start, end, columns):
        raise NotImplementedError("在线模式暂未实现按时间段查询")

    def time_range(self):
        raise NotImplementedError


def make_data_source(settings) -> DataSource:
    if settings.data_source == "csv":
        return CsvDataSource(list(settings.csv_paths))
    if settings.data_source == "mysql":
        return MySQLDataSource(settings.db)
    raise ValueError(f"未知数据源: {settings.data_source}")

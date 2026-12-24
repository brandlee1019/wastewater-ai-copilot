"""
MySQL 访问层，合并自原项目 code/db_api.py 与 cod/db_api.py（两份内容重复）。
pymysql 延迟导入：离线模式下不需要安装。
"""
import datetime
import time
from functools import wraps

import pandas as pd

from .schema import TIME_COL

CONNECT_TIMEOUT = 10
READ_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 2


def retry_strategy(max_retries=MAX_RETRIES, delay=RETRY_DELAY):
    """异常重试装饰器。"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for i in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if i < max_retries - 1:
                        time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


def _connect(db_config: dict):
    import pymysql
    return pymysql.connect(**db_config, connect_timeout=CONNECT_TIMEOUT, read_timeout=READ_TIMEOUT)


@retry_strategy()
def db_fetch(sql: str, db_config: dict, params=None) -> list[dict]:
    import pymysql
    conn = _connect(db_config)
    try:
        with conn.cursor(cursor=pymysql.cursors.DictCursor) as cursor:
            cursor.execute(sql, params)
            return cursor.fetchall()
    finally:
        conn.close()


@retry_strategy()
def db_insert(sql: str, db_config: dict, rows: list[tuple]) -> None:
    conn = _connect(db_config)
    try:
        with conn.cursor() as cursor:
            cursor.executemany(sql, rows)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def quarter_table(t: datetime.datetime) -> str:
    """设备数据按季度分表：device_data_{年}_{季度}。"""
    return f"device_data_{t.year}_{(t.month - 1) // 3 + 1}"


def fetch_recent_by_quarter(db_config: dict, num: int, columns: str = "*") -> pd.DataFrame:
    """取最近 num 条设备数据；本季度表不够时从上季度表补齐。"""
    now = datetime.datetime.now()
    df = pd.DataFrame(db_fetch(
        f"select {columns} from {quarter_table(now)} order by time desc limit %s", db_config, (num,)))
    if len(df) < num:
        first_month = (now.month - 1) // 3 * 3 + 1
        prev = datetime.datetime(now.year, first_month, 1) - datetime.timedelta(days=1)
        df_prev = pd.DataFrame(db_fetch(
            f"select {columns} from {quarter_table(prev)} order by time desc limit %s", db_config, (num - len(df),)))
        df = pd.concat([df_prev, df])
    df = df.rename(columns={"time": TIME_COL})
    return df.sort_values(TIME_COL).reset_index(drop=True)

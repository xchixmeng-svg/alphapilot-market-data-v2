"""公開資料讀取工具（App、機會股頁共用；不含任何選股規則）。"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_prices(day, days=480):
    """最近約 480 天全市場：date, code, open, close, value（2025 以前用收盤×成交量）"""
    t = pd.Timestamp(day); t0 = t - pd.Timedelta(days=days)
    rows = []
    for y in range(t0.year, min(t.year, 2025) + 1):
        f = DATA / "history" / "2020-2025" / f"ohlcv_{y}.parquet"
        if f.exists():
            x = pd.read_parquet(f, columns=["date", "code", "open", "close", "volume"])
            x["date"] = pd.to_datetime(x.date.astype(str)); x["value"] = x.close * x.volume
            rows.append(x[["date", "code", "open", "close", "value"]])
    for f in sorted(glob.glob(str(DATA / "history" / "prices_2026" / "*.csv"))):
        x = pd.read_csv(f, dtype={"stock_id": str}).rename(columns={"trade_date": "date", "stock_id": "code", "trading_value": "value"})
        x["date"] = pd.to_datetime(x.date); x["open"] = np.nan
        rows.append(x[["date", "code", "open", "close", "value"]])
    names = {}
    for f in sorted(glob.glob(str(DATA / "20??-??-??" / "normalized" / "*_ohlcv.csv"))):
        x = pd.read_csv(f, dtype={"stock_id": str}, encoding="utf-8-sig").rename(
            columns={"trade_date": "date", "stock_id": "code", "trading_value": "value"})
        x["date"] = pd.to_datetime(x.date)
        rows.append(x[["date", "code", "open", "close", "value"]])
        names.update(dict(zip(x.code, x.name)))
    a = pd.concat(rows)
    a["code"] = a.code.astype(str)
    a = a[a.code.str.fullmatch(r"[1-9]\d{3}") & (a.close > 0) & (a.date <= t) & (a.date >= t0)]
    return a.drop_duplicates(["date", "code"], keep="last").sort_values(["code", "date"]).reset_index(drop=True), names


def revenue_yoy(day):
    f = DATA / "extra" / "revenue_history.csv"
    if not f.exists():
        return {}
    rv = pd.read_csv(f, dtype={"code": str, "available_date": str})
    rv["ad"] = pd.to_datetime(rv.available_date); rv["yoy"] = pd.to_numeric(rv.yoy_pct, errors="coerce")
    rv = rv[rv.ad < pd.Timestamp(day)].sort_values(["ad", "period"])     # V2.3-12：公布日（10 日）隔天才用
    return rv.groupby("code").yoy.last().to_dict()



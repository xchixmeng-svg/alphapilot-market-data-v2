#!/usr/bin/env python3
"""App「機會股」頁（2026-12-01，Chi）：把 V2.3-12 篩出來的股票單獨列出，附有回測依據的標記（含第三層董監動向），只幫忙挑股、不改買賣規則。

  多頭時：今天的 V2.2 候選股（創一年新高、量放大、營收年增 > 20%…，跟選股程式同一套條件）
  空手時：準備名單——營收年增 > 20%、成交額夠、離一年高點 10% 以內、還沒創新高的股票，三燈一亮先看這些
  標記（依據見 2026-12-01 研究）：
    🟡 族群：同產業近 5 天也有 ≥3 檔創一年新高（V2.2 賺 100% 以上的 22 筆，91% 是這樣）
    ⛔ 籌碼渙散：集保股東人數 12 週增加 > 5%，或 400 張以上大戶 4 週減少 > 0.5 個百分點（創新高股遇到這種，之後 20 天較差，兩段一致）
    ⛔ 大盤和產業都在跌：加權指數近 20 天跌、而且這個產業近 20 天中位數也跌（這時創新高，將近一半一買就跌）
  排序：沒有 ⛔ 的在前；同樣的，族群檔數多的在前；再依 60 日漲幅。
輸出：site_out/opportunity.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import apdata as PD  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "site_out"


def tdcc_table():
    """每檔最新一週：股東人數 12 週變化、400 張以上大戶 4 週變化（百分點）。"""
    rows = []
    h = DATA / "extra" / "tdcc_history_2025_2026.parquet"
    if h.exists():
        x = pd.read_parquet(h).rename(columns={"lvl": "level", "people": "holders"})
        rows.append(x[["date", "code", "level", "holders", "pct"]])
    for f in sorted(glob.glob(str(DATA / "extra" / "tdcc" / "*.csv.gz"))):
        x = pd.read_csv(f, dtype={"code": str})
        rows.append(x[["date", "code", "level", "holders", "pct"]])
    if not rows:
        return pd.DataFrame()
    t = pd.concat(rows)
    t["code"] = t.code.astype(str); t["date"] = t.date.astype(int)
    t = t.drop_duplicates(["date", "code", "level"], keep="last")
    tot = t[t.pct >= 99.9].sort_values("level").groupby(["code", "date"]).holders.last()
    big = t[t.level.between(12, 15)].groupby(["code", "date"]).pct.sum()
    W = pd.DataFrame({"holders": tot, "big400": big}).reset_index().sort_values(["code", "date"])
    g = W.groupby("code")
    W["h12"] = W.holders / g.holders.shift(12) - 1
    W["b4"] = W.big400 - g.big400.shift(4)
    W["wk"] = g.cumcount()
    last = W.groupby("code").tail(1).set_index("code")
    return last


def main():
    lj = json.loads((DATA / "extra" / "lights" / "latest.json").read_text())
    ymd = lj["date"]; day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    t = pd.Timestamp(day)
    a, names = PD.load_prices(day)
    if t not in set(a.date):
        print("今天沒有價格"); return
    g = a.groupby("code")
    r = g.close.pct_change(); k = g.cumcount()
    jump = (r.abs() > 0.105) & (k >= 5)
    a["acl"] = (1 + r.where(~jump, 0.0).fillna(0.0)).groupby(a.code).cumprod()
    g = a.groupby("code")
    a["h250"] = g.acl.transform(lambda s: s.rolling(250, min_periods=120).max())
    a["toh"] = a.acl / a.h250 - 1
    a["nh"] = (a.toh >= -0.001).astype(int)
    a["nh5"] = g.nh.transform(lambda s: s.rolling(5, min_periods=1).max())
    a["r20"] = a.acl / g.acl.shift(20) - 1
    a["ret60"] = a.acl / g.acl.shift(60) - 1
    a["val20"] = g.value.transform(lambda s: s.rolling(20, min_periods=15).mean())
    a["val5"] = g.value.transform(lambda s: s.rolling(5, min_periods=3).mean())
    a["n"] = g.cumcount() + 1
    a["vol20"] = (a.acl / g.acl.shift(1) - 1).groupby(a.code).transform(lambda s: s.rolling(20, min_periods=20).std())
    a["prev"] = g.close.shift(1)
    lu = (a.close / a.prev - 1 >= 0.094).astype(int)   # 2015-06 後漲停 10%
    a["lu_n"] = lu.groupby(a.code).transform(lambda s: s.rolling(4, min_periods=1).sum())
    T = a[a.date == t].set_index("code")
    ind = pd.read_csv(DATA / "extra" / "industry_map.csv", dtype=str).set_index("code").industry
    T["ind"] = T.index.map(ind)
    liq = T[(T.val20 >= 3e7) & (T.n >= 250) & T.ind.notna()]
    peers_nh = liq.groupby("ind").nh5.sum()
    ind_r20 = liq.groupby("ind").r20.median()
    T["peers"] = T.ind.map(peers_nh).fillna(0) - T.nh5
    T["ind_r20"] = T.ind.map(ind_r20)
    yoy = PD.revenue_yoy(day)
    T["yoy"] = T.index.map(lambda c: yoy.get(c, np.nan))
    tx = pd.read_csv(DATA / "extra" / "macro" / "TAIEX.csv", parse_dates=["date"]).set_index("date").close
    tx = tx[tx.index <= t]
    mk20 = float(tx.iloc[-1] / tx.iloc[-21] - 1) if len(tx) > 21 else np.nan
    C = tdcc_table()
    T = T.join(C[["h12", "b4", "date"]].rename(columns={"date": "tdcc_date"}), how="left")

    base = (T.val20 >= 3e7) & (T.n >= 250) & (T.yoy > 20) & T.ind.notna()
    cand = base & (T.toh >= -0.001) & (T.val5 > 2 * T.val20) & ~(T.lu_n >= 4) & (T.vol20 < 0.065)
    prep = base & (T.toh < -0.001) & (T.toh >= -0.10) & ~cand

    pk = DATA / "extra" / "picks" / "latest.json"
    INS = (json.loads(pk.read_text()).get("insider") or {}) if pk.exists() else {}

    def item(c, r):
        tags = []
        if r.peers >= 3:
            tags.append({"k": "good", "t": f"🟡 族群 {int(r.peers)} 檔一起創新高"})
        weak_chip = (r.h12 == r.h12 and r.h12 > 0.05) or (r.b4 == r.b4 and r.b4 < -0.5)
        if weak_chip:
            why = []
            if r.h12 == r.h12 and r.h12 > 0.05: why.append(f"股東 12 週 +{r.h12*100:.0f}%")
            if r.b4 == r.b4 and r.b4 < -0.5: why.append(f"大戶 4 週 {r.b4:+.1f} 點")
            tags.append({"k": "bad", "t": "⛔ 籌碼渙散（" + "、".join(why) + "）"})
        both = mk20 == mk20 and mk20 < 0 and r.ind_r20 == r.ind_r20 and r.ind_r20 < 0
        if both:
            tags.append({"k": "bad", "t": "⛔ 大盤和產業都在跌"})
        it = INS.get(c)                                      # 第三層董監動向（選股程式算好的，App 只顯示）
        if it:
            if it[0] == "買": tags.insert(0, {"k": "good", "t": f"🟡 董監 3 個月增持 {it[1]*100:+.1f}%（優先買）"})
            elif it[0] == "賣": tags.insert(0, {"k": "bad", "t": f"⛔ 董監 3 個月減持 {it[1]*100:.1f}%（第三層：不買）"})
            elif it[0] == "改選": tags.append({"k": "", "t": "董監改選（不算）"})
            elif it[0] == "外資": tags.insert(0, {"k": "bad", "t": f"⛔ 外資 20 日大賣 {abs(it[1])*100:.0f}% 成交值（第三層：不買）"})
        bad = weak_chip or both or bool(it and it[0] in ("賣", "外資"))
        return {"code": c, "name": names.get(c, ""), "ind": r.ind, "close": round(float(r.close), 2),
                "toh": round(float(r.toh), 4), "ret60": None if r.ret60 != r.ret60 else round(float(r.ret60), 4),
                "yoy": None if r.yoy != r.yoy else round(float(r.yoy), 1), "peers": int(r.peers),
                "h12": None if r.h12 != r.h12 else round(float(r.h12), 4), "b4": None if r.b4 != r.b4 else round(float(r.b4), 2),
                "tags": tags, "bad": bool(bad)}

    def lst(mask, key):
        x = T[mask].copy()
        items = [item(c, r) for c, r in x.iterrows()]
        items.sort(key=lambda d: (d["bad"], -d["peers"], -(d[key] if d[key] is not None else -9)))
        return items

    mode = ((lj.get("state") or {}).get("state")) or "cash"
    out = {"date": ymd, "mode": mode, "green": lj.get("green"), "lamps_on": lj.get("lamps_on"),
           "taiex_20d": None if mk20 != mk20 else round(mk20, 4),
           "tdcc_date": None if C.empty else str(int(C.date.max())),
           "candidates": lst(cand, "ret60"),
           "prepare": lst(prep, "toh")[:40],
           "note": "標記只幫你挑股和排順序，不改 V2.3-12 買賣規則；⛔ 董監減持、外資大賣的股票，選股程式不會買。"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "opportunity.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("機會股：候選", len(out["candidates"]), "準備名單", len(out["prepare"]))


if __name__ == "__main__":
    main()

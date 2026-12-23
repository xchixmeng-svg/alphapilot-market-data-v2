#!/usr/bin/env python3
"""一次性補抓 注意股、處置股 歷史公告（上市＋上櫃，2008-01 起逐月）。

來源：
  上市處置 https://www.twse.com.tw/rwd/zh/announcement/punish?querytype=1&startDate=YYYYMMDD&endDate=YYYYMMDD&response=json
  上市注意 https://www.twse.com.tw/rwd/zh/announcement/notice?querytype=1&startDate=...&endDate=...&response=json
  上櫃處置 https://www.tpex.org.tw/www/zh-tw/bulletin/disposal  (startDate=YYYY/MM/DD&endDate=...&response=json)
  上櫃注意 https://www.tpex.org.tw/www/zh-tw/bulletin/attention
上櫃會回傳實際查詢的日期區間，對不上就重試（避免抓到「今天」的資料）。
輸出 data/regulatory/：disposal.csv、attention.csv、months_done.json（可中斷續跑）
  disposal 欄位：market, pub_date, code, name, times, start, end, cond, measure, content
  attention 欄位：market, date, code, name, info
"""
import json, re, sys, time
from datetime import date
from pathlib import Path
import pandas as pd, requests, urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "regulatory"; OUT.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json,text/plain,*/*"}
S = requests.Session()

def roc2ad(s):
    m = re.search(r"(\d{2,3})[/.](\d{1,2})[/.](\d{1,2})", str(s or ""))
    return f"{int(m.group(1)) + 1911:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else ""

def period(s):
    p = re.split(r"[～~]", str(s or ""))
    return (roc2ad(p[0]), roc2ad(p[1]) if len(p) > 1 else "")

def clean_code(c):
    return str(c or "").strip()

def clean_name(n):
    return re.sub(r"\(.*?\)", "", str(n or "")).strip()

def twse(kind, a, b):
    url = f"https://www.twse.com.tw/rwd/zh/announcement/{kind}"
    p = {"querytype": "1", "startDate": a.strftime("%Y%m%d"), "endDate": b.strftime("%Y%m%d"), "response": "json"}
    for i in range(6):
        try:
            r = S.get(url, params=p, headers=H, timeout=(15, 90)); r.raise_for_status(); js = r.json()
            st = str(js.get("stat", ""))
            if st.upper() == "OK": return js.get("data") or []
            if "沒有符合" in st or "查詢無資料" in st or "很抱歉" in st: return []
            raise RuntimeError(st)
        except Exception as e:
            err = e; time.sleep(8 * (i + 1))
    raise RuntimeError(f"TWSE {kind} {a} 失敗：{err}")

def tpex(kind, a, b):
    url = f"https://www.tpex.org.tw/www/zh-tw/bulletin/{kind}"
    p = {"startDate": a.strftime("%Y/%m/%d"), "endDate": b.strftime("%Y/%m/%d"), "response": "json"}
    want = f"{a:%Y%m%d}~{b:%Y%m%d}"
    for i in range(8):
        for post in (False, True):
            try:
                kw = {"data": p} if post else {"params": p}
                r = (S.post if post else S.get)(url, **kw, headers=H, timeout=(15, 90), verify=False)
                r.raise_for_status(); js = r.json()
                if str(js.get("date", "")) != want: raise RuntimeError(f"日期不符 {js.get('date')}")
                t = (js.get("tables") or [{}])[0]
                return t.get("data") or []
            except Exception as e:
                err = e; time.sleep(4 * (i + 1))
    raise RuntimeError(f"TPEX {kind} {a} 失敗：{err}")

def months(y0, y1, m1):
    y, m = y0, 1
    while (y, m) <= (y1, m1):
        a = date(y, m, 1); b = date(y + (m == 12), m % 12 + 1, 1)
        yield a, date.fromordinal(b.toordinal() - 1)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

def main():
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2008
    today = date.today()
    donef = OUT / "months_done.json"
    done = set(json.loads(donef.read_text())) if donef.exists() else set()
    dis = pd.read_csv(OUT / "disposal.csv", dtype=str) if (OUT / "disposal.csv").exists() else pd.DataFrame()
    att = pd.read_csv(OUT / "attention.csv", dtype=str) if (OUT / "attention.csv").exists() else pd.DataFrame()
    D, A = [dis] if len(dis) else [], [att] if len(att) else []
    t0 = time.time()
    for a, b in months(y0, today.year, today.month):
        key = f"{a:%Y-%m}"
        if key in done and key != f"{today:%Y-%m}": continue
        if time.time() - t0 > 160 * 60: print("時間到，先存檔"); break
        b = min(b, today)
        try:
            d1 = twse("punish", a, b); time.sleep(3)
            n1 = twse("notice", a, b); time.sleep(3)
            d2 = tpex("disposal", a, b); time.sleep(2)
            n2 = tpex("attention", a, b); time.sleep(2)
        except Exception as e:
            print(key, "失敗，跳過：", e); continue
        dd = []
        for v in d1:
            s, e = period(v[6])
            dd.append(dict(market="TWSE", pub_date=roc2ad(v[1]), code=clean_code(v[2]), name=clean_name(v[3]), times=str(v[4]), start=s, end=e, cond=str(v[5]), measure=str(v[7]), content=str(v[8])[:600]))
        for v in d2:
            if not clean_code(v[2]): continue
            s, e = period(v[5])
            dd.append(dict(market="TPEX", pub_date=roc2ad(v[1]), code=clean_code(v[2]), name=clean_name(v[3]), times=str(v[4]), start=s, end=e, cond=str(v[6]), measure=str(v[7]), content=str(v[8])[:600]))
        aa = [dict(market="TWSE", date=roc2ad(v[5]), code=clean_code(v[1]), name=clean_name(v[2]), info=str(v[4])[:300]) for v in n1]
        aa += [dict(market="TPEX", date=roc2ad(v[5]), code=clean_code(v[1]), name=clean_name(v[2]), info=str(v[4])[:300]) for v in n2 if clean_code(v[1])]
        if dd: D.append(pd.DataFrame(dd))
        if aa: A.append(pd.DataFrame(aa))
        done.add(key)
        print(key, f"處置 上市{len(d1)} 上櫃{len([v for v in d2 if clean_code(v[2])])}  注意 上市{len(n1)} 上櫃{len([v for v in n2 if clean_code(v[1])])}", flush=True)
        if len(done) % 12 == 0: save(D, A, done, donef)
    save(D, A, done, donef)

def save(D, A, done, donef):
    if D: pd.concat(D).drop_duplicates().sort_values(["pub_date", "market", "code"]).to_csv(OUT / "disposal.csv", index=False)
    if A: pd.concat(A).drop_duplicates().sort_values(["date", "market", "code"]).to_csv(OUT / "attention.csv", index=False)
    donef.write_text(json.dumps(sorted(done)))

if __name__ == "__main__":
    main()

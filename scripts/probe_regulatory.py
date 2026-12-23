#!/usr/bin/env python3
"""一次性探測：證交所／櫃買中心 注意股、處置股 歷史查詢介面的格式與可查年份（只印出，不寫檔）。"""
import json, requests, urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json,text/plain,*/*"}

def show(tag, r):
    try:
        js = r.json()
    except Exception:
        print(tag, r.status_code, "非JSON", r.text[:200].replace("\n", " ")); return
    if isinstance(js, dict):
        info = {k: (v if not isinstance(v, (list, dict)) else type(v).__name__ + str(len(v))) for k, v in js.items()}
        print(tag, r.status_code, json.dumps(info, ensure_ascii=False)[:400])
        for k in ("fields", "data"):
            if k in js: print("   ", k, json.dumps(js[k][:2] if k == "data" else js[k], ensure_ascii=False)[:600])
        for t in (js.get("tables") or [])[:1]:
            print("    tables.fields", json.dumps(t.get("fields"), ensure_ascii=False)[:500])
            print("    tables.data n=", len(t.get("data") or []), json.dumps((t.get("data") or [])[:2], ensure_ascii=False)[:700])
    else:
        print(tag, r.status_code, "list", len(js), json.dumps(js[:2], ensure_ascii=False)[:600])

def go(tag, url, params, post=False):
    try:
        f = requests.post if post else requests.get
        r = f(url, **({"data": params} if post else {"params": params}), headers=H, timeout=60, verify=False)
        show(tag, r)
    except Exception as e:
        print(tag, "ERR", e)

roc = lambda s: f"{int(s[:4])-1911}/{s[4:6]}/{s[6:]}"
for (a, b) in [("20240301", "20240331"), ("20080301", "20080331"), ("20120301", "20120331")]:
    print("==== TWSE", a, b)
    for q in ("1", "3"):
        go(f"TWSE處置 q{q}", "https://www.twse.com.tw/rwd/zh/announcement/punish", {"querytype": q, "startDate": a, "endDate": b, "response": "json"})
    go("TWSE注意 q1", "https://www.twse.com.tw/rwd/zh/announcement/notice", {"querytype": "1", "startDate": a, "endDate": b, "response": "json"})
    ad = f"{a[:4]}/{a[4:6]}/{a[6:]}"; bd = f"{b[:4]}/{b[4:6]}/{b[6:]}"
    print("==== TPEX", a, b)
    for name, u in [("TPEX處置", "https://www.tpex.org.tw/www/zh-tw/bulletin/disposal"), ("TPEX注意", "https://www.tpex.org.tw/www/zh-tw/bulletin/attention")]:
        go(name + " AD post", u, {"startDate": ad, "endDate": bd, "response": "json"}, post=True)
        go(name + " ROC post", u, {"startDate": roc(a), "endDate": roc(b), "response": "json"}, post=True)
        go(name + " AD get", u, {"startDate": ad, "endDate": bd, "response": "json"})

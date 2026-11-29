"""選股核心（V2.2＝正式版，2026-11-29）：V2.1 加四條：
  1. 多頭候選：訊號日 20 日波動（還原收盤日報酬標準差）≥ 6.5% 不買（候選篩在 picks_daily，門檻 VOLMAX）
  2. 每天買進 ≤ 該股 20 日均成交額 × 3%（抄底）／5%（多頭）；量不夠沒買滿，之後 5 個交易日繼續補到每檔 9%
  3. 每天賣出 ≤ 該股 20 日均成交額 × 10%（整張），賣不完隔天繼續賣
  4. 三燈亮兩盞換多頭：剩下的抓底股分兩天賣
  成交量限制只在有傳入 liq（代號 → 訊號日 20 日均成交額，元）時生效；沒傳就和 V2.1 完全一樣。
V2.1（2026-11-23）：V2 加兩條：漲 100% 後從最高收盤回落 15% 賣（鎖利）、訊號日已連 4 根漲停不買（在 picks_daily 的候選篩）。
原 V2（2026-11-22 凍結）：線上 picks_daily.py 和歷史對帳共用這一份。

全部 N+1：第 N 天收盤後判斷（decide），第 N+1 天開盤成交（execute）。
  抓底：燈號抓底訊號 → 買離 250 日最高跌最深的 10 檔（20 日均成交額 ≥ 3,000 萬、上市 ≥ 120 天）
        收盤 ≥ 買價 ×1.5 停利；三燈亮兩盞或抓底股賣光 → 剩下的換多頭
        大盤收盤 < 抓底那天 ×0.8 → 抓底股全賣（災難停損），等三燈亮兩盞
  多頭：創 250 日新高、5 日均成交額 > 20 日均 ×2、20 日均成交額 ≥ 3,000 萬、上市 ≥ 250 天、
        最新已公布月營收年增 > 20%，依 60 日漲幅排序取前 40，有空位依序買
        收盤 < 買價 ×0.9 停損；收盤 < 60 日均線出場
        V2.1：收盤曾 ≥ 買價 ×2 之後，收盤 < 持有期最高收盤 ×0.85 → 鎖利賣出
        三燈 < 2 或熊市指標（大盤在季線下且季線 20 天前比較高）→ 不買新股
        帳戶從高點回落 20%：三燈 < 3 → 多頭股全賣、不買；三燈 = 3 → 高點重設
  共同：燈號出場訊號 → 全賣；每檔帳戶 9%，最多 10 檔，資金最多 90%；買賣各扣 0.3%
        開盤漲停（≥ 前收 ×1.092）買不到換下一檔；股數：夠 1 張只買整張，不到 1 張全用零股（不混買）；沒有開盤價就延後賣；連續 20 天沒價格用最後收盤價出清
"""
import math

SLOT, MAXN, TP, STOP, BRAKE, VOLR, DS = 0.09, 10, 0.50, -0.10, 0.20, 2.0, 0.20
ARM, TRAIL, LU = 1.0, 0.15, 4     # V2.1 鎖利：漲 100% 後回落 15%；連 LU 根漲停不買（設 None 就是原 V2）
VOLMAX = 0.065                    # V2.2 多頭候選：20 日波動 ≥ 6.5% 不買（設 None 就是 V2.1）
LIQ_BUY = {"抄底": 0.03, "多頭": 0.05}   # V2.2 每天買進上限（20 日均成交額的比例）
LIQ_SELL = 0.10                   # V2.2 每天賣出上限
TOPUP_DAYS = 5                    # V2.2 沒買滿時繼續補的交易日數
SPLIT_SWITCH = True               # V2.2 換多頭時抓底股分兩天賣
CIN, COUT = 0.003, 0.003
CASH0 = 1_000_000


def new_state():
    return {"cash": CASH0, "pos": {}, "mode": "bull", "peak": CASH0, "ix0": None, "carry": [],
            "pend": {"sells": [], "buys": [], "sellall": False}, "why": {}, "last_date": ""}


def nav(st, px):
    """帳戶價值：現金＋持股×價格（沒有價格用買價）。px: dict code→價格"""
    return st["cash"] + sum(p["sh"] * (px.get(c) if px.get(c) == px.get(c) and px.get(c) is not None else p["epx"]) for c, p in st["pos"].items())


def lot_shares(amt, px, cap=None):
    """每檔 9% 是「規劃金額」。買整張就整張、買零股就零股，不混：
    規劃金額換算成張數四捨五入（例：1 張 8 萬買 1 張、2 張 10 萬買 2 張）；現金不夠就少買一張；
    連 0.5 張都不到 → 全部用零股（整數股）。"""
    if not (px and px > 0):
        return 0
    one = px * (1 + CIN) * 1000
    lots = math.floor(amt / one + 0.5)
    if cap is not None:
        lots = min(lots, math.floor(cap / one))
    if lots >= 1:
        return lots * 1000
    odd = math.floor((amt if cap is None else min(amt, cap)) / (px * (1 + CIN)))
    return min(odd, 999) if odd > 0 else 0


def _ok(x):
    return x == x and bool(x)


def execute(st, day, opn, lim_open, lim_ref, lim, last_px, days_since_px, fractional=True, size=None, liq=None):
    """第 N+1 天開盤：先賣、再買、再補單。opn: code→今天開盤（成交價，還原後）；lim_open／lim_ref: 判斷開盤漲停用的原始開盤價和前收
    （線上用原始價格，除權息日用參考價，不用到當天收盤）；lim: 漲停門檻倍數；
    last_px: code→最後一筆收盤；days_since_px: code→距最後一筆價格幾個交易日；
    liq: code→訊號日 20 日均成交額（元），沒傳就用昨晚 decide 存的 pend["liq"]，兩者都沒有就不限量。回傳成交紀錄。"""
    done = []
    pend = st["pend"]
    if liq is None:
        liq = pend.get("liq")
    todo = list(st["pos"]) if pend.get("sellall") else list(dict.fromkeys(st["carry"] + pend.get("sells", [])))
    st["carry"] = []
    for c in todo:
        if c not in st["pos"]:
            continue
        x = opn.get(c)
        note = ""
        if not _ok(x):
            if days_since_px.get(c, 0) >= 20 and last_px.get(c):
                x = last_px[c]; note = "（停牌 20 天，用最後收盤價出清）"
            else:
                st["carry"].append(c); continue
        p = st["pos"][c]
        q = p["sh"]
        lv = liq.get(c) if liq else None
        if lv and note == "":
            xr = lim_open.get(c, x)
            xr = xr if _ok(xr) else x
            qr = max(math.floor(LIQ_SELL * lv / xr / 1000) * 1000, 1000)   # 今天最多賣幾股（原始股數，整張）
            if qr < p["sh"] * x / xr - 0.5:
                q = qr * xr / x; note = "（量不夠，分天賣）"
        if q >= p["sh"] - 1e-9:
            q = p["sh"]; st["pos"].pop(c)
        else:
            p["sh"] -= q; st["carry"].append(c)
        st["cash"] += q * x * (1 - COUT)
        why = "大盤出場訊號" if pend.get("sellall") and c not in st["why"] else st["why"].get(c, "大盤出場訊號")
        done.append(dict(date=day, side="賣", code=c, kind=p["kind"], sig=p.get("sig"), ent=p["ent"], epx=p["epx"], px=x, sh=q,
                         ret=x * (1 - COUT) / (p["epx"] * (1 + CIN)) - 1, why=why + note))
        if c not in st["pos"]:
            st["why"].pop(c, None)
            if pend.get("sellall"):
                pass
    if pend.get("buys") or pend.get("topup"):
        # 賣出後的帳戶價值＝現金＋剩下持股（訊號日價格），和回測一樣
        val = nav(st, pend.get("px", {}))
        reserve = val * (1 - MAXN * SLOT)
        for b in pend.get("buys", []):
            c = b["code"]
            if len(st["pos"]) >= MAXN or st["cash"] - reserve < val * 0.02:
                break
            if c in st["pos"]:
                continue
            x = opn.get(c); pc = lim_ref.get(c); xo = lim_open.get(c, x)
            if not _ok(x) or (_ok(pc) and _ok(xo) and xo >= pc * lim):
                continue
            cap = st["cash"] - reserve
            plan = val * SLOT
            amt = min(cap, plan)
            lv = liq.get(c) if liq else None
            limited = bool(lv) and LIQ_BUY.get(b["kind"], 1) * lv < amt * 0.95
            if lv:
                amt = min(amt, LIQ_BUY.get(b["kind"], 1) * lv)
            sh = size(c, amt, x, cap) if size else (amt / (x * (1 + CIN)) if fractional else lot_shares(amt, x, cap))
            if sh <= 0:
                continue
            st["pos"][c] = dict(sh=sh, kind=b["kind"], ent=day, epx=x, sig=pend.get("day"))
            if limited:
                st["pos"][c].update(tgt=plan, tday=0)
            st["cash"] -= sh * x * (1 + CIN)
            done.append(dict(date=day, side="買", code=c, kind=b["kind"], sig=pend.get("day"), ent=day, epx=x, px=x, sh=sh, ret=None, why=""))
        for u in pend.get("topup", []):      # V2.2 補單：昨天沒買滿的
            c = u["code"]; p = st["pos"].get(c)
            if p is None:
                continue
            x = opn.get(c); pc = lim_ref.get(c); xo = lim_open.get(c, x)
            if not _ok(x) or (_ok(pc) and _ok(xo) and xo >= pc * lim):
                continue
            cap = st["cash"] - reserve
            lv = liq.get(c) if liq else None
            amt = min(u["amt"], cap, LIQ_BUY.get(p["kind"], 1) * lv if lv else u["amt"])
            if amt <= 0:
                continue
            sh = size(c, amt, x, amt) if size else (amt / (x * (1 + CIN)) if fractional else lot_shares(amt, x, amt))
            if sh <= 0:
                continue
            p["epx"] = (p["sh"] * p["epx"] + sh * x) / (p["sh"] + sh); p["sh"] += sh
            st["cash"] -= sh * x * (1 + CIN)
            done.append(dict(date=day, side="買", code=c, kind=p["kind"], sig=pend.get("day"), ent=p["ent"], epx=x, px=x, sh=sh, ret=None, why="補單"))
    st["pend"] = {"sells": [], "buys": [], "sellall": False}
    return done


def decide(st, day, close, ma60, act, g, taiex, bear, candA, candM, liq=None):
    """第 N 天收盤：依燈號事件、三燈、熊市指標決定明天的單。close/ma60: code→值；candA/candM: 函式，回傳排序好的代號清單。
    act: 'exit'／'bottom'／'back'／''（燈號這天的動作）。liq: code→今天的 20 日均成交額（元），存給明天開盤用。
    回傳 (sells, buys, sellall, room, log)"""
    pos = st["pos"]; why = st["why"]
    val = nav(st, close)
    sells, buys, sellall, room = [], [], False, 0
    log = None
    topup = []

    def fin():
        st["pend"] = {"sells": sells, "buys": buys, "sellall": sellall, "day": day, "px": dict(close)}
        if topup:
            st["pend"]["topup"] = topup
        if liq is not None:
            keep = set(pos) | {b["code"] for b in buys}
            st["pend"]["liq"] = {c: float(liq[c]) for c in keep if c in liq and liq[c] == liq[c]}
        st["last_date"] = day; st["value"] = val
        return sells, buys, sellall, room, log

    if act == "exit":
        why.clear(); sellall = True; st["mode"] = "cash"; log = "出場"; st.pop("split", None)
        return fin()
    if st["mode"] == "cash":
        if act == "bottom":
            st["mode"] = "bottom"; st["ix0"] = taiex; log = "抓底買進"
            buys = [dict(code=c, kind="抄底") for c in candA()]; room = MAXN - len(pos)
        elif act == "back":
            st["mode"] = "bull"; st["peak"] = val; log = "回場"
        return fin()
    if st["mode"] == "cashds":
        if g >= 2:
            st["mode"] = "bull"; st["peak"] = val; log = "災難停損後回場"
        else:
            return fin()
    if st["mode"] == "bottom" and DS and st.get("ix0") and taiex is not None and taiex < st["ix0"] * (1 - DS):
        for c in pos: why[c] = "抓底災難停損"
        sells = list(pos); st["mode"] = "cashds"; log = "抓底災難停損"
        return fin()
    switched = False
    if st["mode"] == "bottom":
        for c, p in pos.items():
            x = close.get(c)
            if p["kind"] == "抄底" and TP and x == x and x is not None and x >= p["epx"] * (1 + TP):
                sells.append(c); why[c] = "抓底股漲50%停利"
        left = [c for c, p in pos.items() if p["kind"] == "抄底" and c not in sells]
        if g >= 2 or not left:
            h1 = left[:(len(left) + 1) // 2] if SPLIT_SWITCH else left
            sells += h1
            for c in h1: why[c] = "三燈兩盞，抓底股換多頭"
            if len(h1) < len(left):
                st["split"] = left[len(h1):]
            st["mode"] = "bull"; st["peak"] = val; log = "轉多頭"; switched = True
        else:
            for c, p in pos.items():       # 抓底期間的補單
                if p.get("tgt") and c not in sells:
                    _topup(c, p, topup)
            return fin()
    if not switched and st.get("split"):      # V2.2：換多頭第二天，賣掉剩下的抓底股
        sp = [c for c in st.pop("split") if c in pos and c not in sells]
        sells += sp
        for c in sp: why[c] = "三燈兩盞，抓底股換多頭（第二天）"
    for c, p in pos.items():
        x = close.get(c)
        if p["kind"] == "多頭" and x == x and x is not None:
            m = ma60.get(c)
            p["pk"] = max(p.get("pk") or p["epx"], x)
            if STOP and x < p["epx"] * (1 + STOP):
                sells.append(c); why[c] = f"收盤虧{int(-STOP * 100)}%停損"
            elif TRAIL and p["pk"] >= p["epx"] * (1 + ARM) and x < p["pk"] * (1 - TRAIL):
                sells.append(c); why[c] = f"鎖利：漲{int(ARM * 100)}%後從最高回落{int(TRAIL * 100)}%"
            elif m == m and m is not None and x < m:
                sells.append(c); why[c] = "跌破季線"
    room = MAXN - len([c for c in pos if c not in sells])
    if g < 2:
        room = 0
    if bear:
        room = 0
    st["peak"] = max(st["peak"], val)
    braked = False
    if BRAKE and val < st["peak"] * (1 - BRAKE):
        if g < 3:
            br = [c for c, p in pos.items() if p["kind"] == "多頭" and c not in sells]
            sells += br; room = 0; braked = True
            for c in br: why[c] = "帳戶回落20%煞車"
        else:
            st["peak"] = val
    if room > 0:
        buys = [dict(code=c, kind="多頭") for c in candM() if c not in pos][:room + 10]
    if g >= 2 and not bear and not braked:          # V2.2 多頭補單
        for c, p in pos.items():
            if p.get("tgt") and p["kind"] == "多頭" and c not in sells:
                _topup(c, p, topup)
    return fin()


def _topup(c, p, topup):
    """沒買滿的部位：還在 TOPUP_DAYS 天內、離目標還差 5% 以上，就排明天開盤補單。"""
    p["tday"] = p.get("tday", 0) + 1
    rem = p["tgt"] - p["sh"] * p["epx"]
    if p["tday"] > TOPUP_DAYS or rem <= p["tgt"] * 0.05:
        p["tgt"] = None
        return
    topup.append(dict(code=c, amt=rem))

"use strict";
/* AlphaPilot V2（2026-11-22 凍結版）：只讀 data/ 底下雲端每天產生的 JSON，不在手機上推導任何交易狀態。
   四頁：行情雷達（燈號＋大盤＋資金動態）／今日決策（明天的 V2.2 買賣單）／我的持股（V2 模擬帳戶＋正常範圍＋策略對照）／搜尋（個股＋法人）。
   燈號一律用 🟡 亮、⚪ 沒亮、⛔ 警戒，不靠紅綠色。 */
const D = "data/";
const $ = (s, e = document) => e.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const n2 = x => x == null || x !== x ? "—" : (+x).toLocaleString("zh-TW", { maximumFractionDigits: 2 });
const n0 = x => x == null || x !== x ? "—" : Math.round(+x).toLocaleString("zh-TW");
const sg = x => x == null || x !== x ? "—" : `${x >= 0 ? "+" : "−"}${Math.abs(x).toLocaleString("zh-TW", { maximumFractionDigits: 2 })}`;
const s0 = x => x == null || x !== x ? "—" : `${x >= 0 ? "+" : "−"}${Math.round(Math.abs(x)).toLocaleString("zh-TW")}`;
const pc = (x, d = 1) => x == null || x !== x ? "—" : `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(d)}%`;
const cls = x => x == null ? "" : x >= 0 ? "up" : "down";
const wan = x => x == null ? "—" : `${(x / 1e4).toLocaleString("zh-TW", { maximumFractionDigits: 1 })} 萬`;
const md = d => { d = String(d || "").replace(/-/g, ""); return d.length >= 8 ? `${d.slice(4, 6)}/${d.slice(6, 8)}` : "—"; };
const ZH = { DORMANT: "沉寂", EMERGING: "萌芽", CONFIRMING: "確認", ADVANCING: "主升", OVERHEATED: "過熱", FADING: "衰退",
  bull: "多頭選股中", bottom: "抓底持股中", cash: "空手", cashds: "空手（跌破防災線）", wait: "等底價", "多頭": "多頭股", "抓底": "抓底股", "抄底": "抓底股" };
const zh = s => ZH[s] || s || "—";
const tag = s => `<span class="tag ${esc(s || "NONE")}">${esc(zh(s))}</span>`;
const go = h => `data-go="${esc(h)}" tabindex="0" role="link"`;
const det = (id, title, body, open) => `<details class="card" data-k="${id}" ${open ? "open" : ""}><summary style="font-weight:650;cursor:pointer">${title}</summary><div style="margin-top:10px">${body}</div></details>`;
const lines = t => `<div style="white-space:pre-wrap;line-height:1.7;font-size:15px">${esc(t || "")}</div>`;

const cache = {};
async function get(p) {
  if (cache[p]) return cache[p];
  const r = await fetch(D + p, { cache: "no-cache" });
  if (!r.ok) throw new Error(r.status === 404 ? `NOT_FOUND:${p}` : `${p}：HTTP ${r.status}`);
  return (cache[p] = await r.json());
}
const tryget = p => get(p).catch(() => null);

function setState(text, kind) { const e = $("#dstate"); e.className = `dstate ${kind || ""}`; e.innerHTML = `<span class="dot"></span>${esc(text)}`; }
async function headerState() {
  const B = await tryget("build.json");
  if (!B) return setState("還沒有資料", "warn");
  const ok = B.inst_ok && B.market_status === "OK";
  setState(`${md(B.date)} 收盤資料・${ok ? "完成" : "法人未到"}`, ok ? "ok" : "warn");
}

/* ---------- 路由：#/<頁>/<參數> ---------- */
const PAGES = { radar, today, opp, mine, find, stock, ind: industryPage, sys, bt };
let lastHash = "";
async function route() {
  let [p, ...rest] = (location.hash.slice(2) || "").split("/");
  if (p === "m" || p === "s") { p = rest.shift(); }          // 舊網址相容
  if (!PAGES[p]) { location.replace("#/radar"); return; }
  const arg = decodeURIComponent(rest.join("/") || "");
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-current", b.dataset.r === p || (p === "stock" && b.dataset.r === "find") || (p === "ind" && b.dataset.r === "radar") || (p === "bt" && b.dataset.r === "mine") ? "page" : "false"));
  const v = $("#view"), nav = location.hash !== lastHash;
  lastHash = location.hash;
  if (nav) v.innerHTML = '<div class="sk"></div><div class="sk"></div><div class="sk"></div>';
  headerState();
  try { await PAGES[p](v, arg); restoreDetails(); }
  catch (e) { const nf = String(e.message).startsWith("NOT_FOUND"); v.innerHTML = `<div class="note ${nf ? "warn" : "err"}"><div style="font-weight:650">${nf ? "這裡還沒有資料" : "讀取失敗"}</div><div class="sub" style="margin:4px 0 12px">${nf ? "雲端今天還沒產生這一頁。" : esc(e.message)}</div><button class="btn" onclick="location.reload()">重試</button></div>`; }
  if (nav) window.scrollTo(0, 0);
}
function restoreDetails() {
  document.querySelectorAll("details[data-k]").forEach(d => {
    const k = "ap_d_" + d.dataset.k, s = sessionStorage.getItem(k);
    if (s != null) d.open = s === "1";
    d.ontoggle = () => sessionStorage.setItem(k, d.open ? "1" : "0");
  });
}
window.addEventListener("hashchange", route);
document.querySelectorAll("nav button").forEach(b => b.onclick = () => location.hash = `#/${b.dataset.r}`);
document.addEventListener("click", e => { const t = e.target.closest("[data-go]"); if (t) location.hash = t.dataset.go; });
document.addEventListener("keydown", e => { const t = e.target.closest("[data-go]"); if (t && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); location.hash = t.dataset.go; } });
$("#b-menu").onclick = () => location.hash = "#/sys";

/* =====================================================================================
   行情雷達：燈號 → 大盤 → 資金動態 → 產業資金
   ===================================================================================== */
function spark(y, h = 46) {
  y = (y || []).filter(v => v != null);
  if (y.length < 2) return "";
  const lo = Math.min(...y), hi = Math.max(...y), w = 300, k = (hi - lo) || 1;
  const pts = y.map((v, i) => `${(i / (y.length - 1) * w).toFixed(1)},${(h - 4 - (v - lo) / k * (h - 8)).toFixed(1)}`).join(" ");
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:${h}px;margin-top:8px" preserveAspectRatio="none"><polyline fill="none" stroke="var(--text)" stroke-width="2" points="${pts}"/></svg>`;
}
function lightsHead(L) {
  const t = (L.text || "").split("\n").filter(Boolean);
  return `<div style="font-size:20px;font-weight:700;line-height:1.5">${esc(t[1] || "")}</div><div style="font-size:18px;font-weight:650;margin-top:2px">${esc(t[2] || "")}</div>
    <div class="sub" style="margin-top:6px">${esc(t.slice(3, 5).join("　"))}</div>`;
}
const KL = [["foreign", "外資"], ["trust", "投信"], ["dealer", "自營商"], ["all3", "合計"]];
const stk = s => s == null ? "—" : s === 0 ? "—" : `${s > 0 ? "買" : "賣"} ${Math.abs(s)} 日`;
function instGrid(r, keys = KL) {
  return `<div class="wrap"><table class="tbl"><thead><tr><th>億元</th><th>今日</th><th>5 日</th><th>20 日</th><th>連續</th></tr></thead><tbody>
    ${keys.filter(([k]) => (r || {})[k]).map(([k, lab]) => { const x = r[k]; return `<tr><td>${lab}</td><td class="num ${cls(x.today)}">${s0(x.today)}</td><td class="num ${cls(x.d5)}">${s0(x.d5)}</td><td class="num ${cls(x.d20)}">${s0(x.d20)}</td><td class="num">${stk(x.streak)}</td></tr>`; }).join("")}</tbody></table></div>`;
}
async function radar(v) {
  const [V, X, F] = await Promise.all([tryget("v2.json"), tryget("market/index.json"), tryget("market/flows.json")]);
  const L = (V || {}).lights || {};
  const be = L.bottom_est || {}, lp = L.lamps || {}, on = x => x ? "🟡" : "⚪";
  const keyc = `<div class="card"><dl class="kv num"><dt>三燈（錢／人／價）</dt><dd>${on(lp.money)} ${on(lp.people)} ${on(lp.price)}　亮 ${L.green ?? "—"}／3</dd>
      <dt>抓底條件</dt><dd>${L.lamps_on ?? "—"}／6</dd><dt>事件類型</dt><dd>${esc(L.event_type || "—")}</dd>
      <dt>上次出場</dt><dd>${L.exit_date ? `${md(L.exit_date)}　${n0(L.exit_px)}` : "—"}</dd>
      <dt>估計底價區</dt><dd>${be.lo ? `${n0(be.lo)}～${n0(be.hi)}（中心 ${n0(be.est)}）` : "—"}</dd>
      <dt>美股 VIX</dt><dd>${n2(L.vix)}（≥ 25 算恐慌）</dd><dt>融資維持率</dt><dd>${L.maint_ratio ? n0(L.maint_ratio) + "%" : "—"}（歷史真底多在 120～131%）</dd></dl></div>`;
  const light = L.text ? `<div class="card">${lightsHead(L)}</div>${keyc}${det("lt", "燈號全文（每一盞的規則與現況）", lines(L.text), false)}`
    : `<div class="note warn">燈號還沒產生</div>`;
  const t = (X || {}).taiex || {}, b = (X || {}).breadth || {};
  const idx = X ? `<div class="card"><div class="sub">加權指數｜${md(X.date)} 收盤</div>
      <div class="row" style="align-items:baseline;gap:10px"><span class="big num">${n2(t.close)}</span><span class="num ${cls(t.change)}" style="font-size:18px;font-weight:650">${sg(t.change)}（${pc(t.change_pct, 2)}）</span></div>
      <div class="sub num" style="margin-top:4px">成交金額 ${X.turnover ? n0(X.turnover / 1e8) + " 億" : "—"}｜上漲 ${b.up ?? "—"}（漲停 ${b.up_limit ?? "—"}）・下跌 ${b.down ?? "—"}（跌停 ${b.down_limit ?? "—"}）・持平 ${b.flat ?? "—"}</div>
      ${spark((X.series || {}).close)}<div class="meta">近 60 個交易日</div></div>` : `<div class="note warn">大盤資料還沒產生</div>`;
  v.innerHTML = `<h1>行情雷達</h1><h2>大盤燈號（V2.2）</h2>${light}<h2>大盤</h2>${idx}` + flowBlock(F);
}
function flowBlock(F) {
  if (!F) return `<h2>資金動態</h2><div class="note warn">資金動態還沒產生</div>`;
  if (!F.inst_ok) return `<h2>資金動態</h2><div class="note warn">${esc((F.notes || []).join("；") || "今天的法人資料還沒進來")}</div>`;
  const off = F.official ? `<div class="sub" style="margin-bottom:6px">官方金額（${esc(F.official.scope)}，買進金額－賣出金額）</div>${instGrid(F.official, KL.slice(0, 3))}` : "";
  const rows = (F.industries || []).map(r => `<div class="card tap" ${go(`#/ind/${encodeURIComponent(r.industry)}`)}>
      <div class="row"><span style="font-size:18px;font-weight:650">${esc(r.industry)}</span>${tag(r.state)}<span class="sp"></span><span class="sub num">${r.n} 檔</span><span class="chev">›</span></div>
      <div class="sub num" style="margin-top:6px">法人合計（億）今日 ${s0(r.all3.today)}・5 日 ${s0(r.all3.d5)}・20 日 ${s0(r.all3.d20)}・連${stk(r.all3.streak)}</div>
      <div class="sub">法人 5 日買超佔產業成交 ${r.flow_r5 == null ? "—" : sg(+(r.flow_r5 * 100).toFixed(1)) + "%"}｜5 日主要由${esc(r.driver_5d)}推動｜成交占比 ${(r.share * 100).toFixed(1)}%（較 20 日平均 ${sg(+(r.share_chg * 100).toFixed(2))} 個百分點）</div></div>`).join("");
  return `<h2>資金動態</h2><div class="card">${off}<div class="sub" style="margin:10px 0 6px">全市場估算（上市＋上櫃個股，股數 × 收盤）</div>${instGrid(F.market)}</div>
    <h2>產業資金（估算）</h2><div class="sub">官方沒有產業別金額：這裡是「個股法人買賣超股數 × 收盤價」加總。依「法人 5 日買超佔產業成交額比例」排序（回測 2020～2025：比例前 20% 的產業，個股之後 20 天平均 +1.5%，後 20% 只有 +0.6%）；標籤是產業階段。點進產業看比較有機會的個股。</div>${rows}`;
}
const COND = ["新高", "量增", "營收", "波動", "漲停"];
function indStocks(L) {
  if (!L || !L.length) return `<div class="note empty">這個產業目前沒有接近突破的個股（要符合 V2.2 條件 4 項以上，而且離一年高點 10% 內）</div>`;
  return `<div class="list">${L.map(z => `<div class="li tap" ${go(`#/stock/${z.code}`)}><div class="main">
      <div class="nm">${esc(z.code)} ${esc(z.name)}${z.v2 ? `　<span class="sub">${esc(z.v2)}</span>` : ""}</div>
      <div class="why">${z.n === 6 ? "🟡 6／6 全符合" : `${z.n}／6`}　${z.met.map((m, i) => `${m ? "🟡" : "⚪"}${COND[i]}`).join(" ")}${z.hot ? "　⛔ 漲多" : ""}</div>
      <div class="meta">離一年高點 ${pc(z.vs_h250)}・60 日 ${pc(z.ret60)}・量 ${n2(z.vol_ratio)} 倍・營收年增 ${z.yoy == null ? "—" : sg(z.yoy) + "%"}・波動 ${(z.vol20 * 100).toFixed(1)}%・法人 5 日 ${sg(z.inst5)} 張・每天最多買 ${n0(z.day_max / 1e4)} 萬</div>
    </div><span class="chev">›</span></div>`).join("")}</div>`;
}
async function industryPage(v, name) {
  const F = await get("market/flows.json"), IS = await tryget("market/ind_stocks.json");
  const r = (F.industries || []).find(x => x.industry === name);
  if (!r) { v.innerHTML = `<div class="note err">找不到產業 ${esc(name)}</div>`; return; }
  v.innerHTML = `<h1>${esc(name)}</h1><div class="sub"><a ${go("#/radar")}>‹ 行情雷達</a></div><div class="row" style="margin-top:8px">${tag(r.state)}<span class="sub">${r.n} 檔｜前一天：${esc(zh(r.prev_state))}</span></div>
    <div class="card"><div class="sub" style="margin-bottom:6px">${esc(Object.values(r.phrases).join("；"))}</div>${instGrid(r)}</div>
    <div class="card"><div class="sub">階段理由</div><div>${esc(r.reason)}</div><ul class="plain">${(r.why_now || []).map(x => `<li>${esc(x)}</li>`).join("")}</ul>
    ${(r.risks || []).length ? `<div class="sub" style="margin-top:8px">風險</div><ul class="plain">${r.risks.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>
    <h2>比較有機會的個股</h2><div class="sub">依 V2.2 多頭買進條件打勾（🟡 符合、⚪ 不符合；成交額 ≥ 3,000 萬是必要條件），符合越多越前面、同分依 60 日漲幅。6／6 全符合的就是選股程式會買的；自己買請照「每天最多買」分天進場，停損一樣用收盤跌破買價 10% 或跌破季線。</div>
    ${indStocks(((IS || {}).industries || {})[name])}`;
}

/* =====================================================================================
   今日決策：明天開盤的 V2 買賣單
   ===================================================================================== */
async function today(v) {
  const V = await get("v2.json"), P = V.picks || {}, L = V.lights || {};
  const mode = P.mode || (V.account || {}).mode || L.state;
  const sells = P.sells || [], buys = P.picks || [];
  const head = `<div class="card"><div class="sub">${md(P.date || V.date)} 收盤後產生・明天開盤執行</div>
      <div style="font-size:20px;font-weight:700;margin-top:4px">系統狀態：${esc(zh(mode))}</div>
      ${P.sellall ? `<div class="note warn" style="margin-top:8px">⛔ 明天開盤全部多頭股賣出（煞車）</div>` : ""}
      ${(P.alarms || []).map(a => `<div class="note warn" style="margin-top:8px">⛔ ${esc(a)}</div>`).join("")}</div>`;
  const sl = sells.length ? `<div class="list">${sells.map(s => `<div class="li tap" ${go(`#/stock/${s.code}`)}><div class="main"><div class="nm">${esc(s.code)} ${esc(s.name || "")}</div><div class="why">${esc(s.why)}</div></div><div class="rt"><b>開盤賣</b></div><span class="chev">›</span></div>`).join("")}</div>` : `<div class="note empty">明天沒有要賣的</div>`;
  const bl = buys.length ? `<div class="list">${buys.map(b => `<div class="li tap" ${go(`#/stock/${b.code}`)}><div class="main"><div class="nm">${esc(b.code)} ${esc(b.name)}</div><div class="why">${esc(zh(b.kind))}・開盤價高於 ${n2(b.buy_max)}（漲停鎖住）就不買</div></div><div class="rt"><b>開盤買</b><div class="meta">每檔 9%</div></div><span class="chev">›</span></div>`).join("")}</div>` : `<div class="note empty">明天沒有要買的</div>`;
  v.innerHTML = `<h1>今日決策</h1>${head}<h2>明天要賣</h2>${sl}<h2>明天要買</h2>${bl}
    ${P.text ? det("pt", "推播全文", lines(P.text), false) : `<div class="note warn" style="margin-top:12px">選股程式還沒產生今天的結果（每個交易日晚上執行）。</div>`}
    ${det("rule", "V2.2 規則（2026-11-29 起）", lines(RULES), false)}`;
}
/* =====================================================================================
   機會股（2026-12-01）：V2.2 篩出來的股票單獨列出＋三個有回測依據的標記；只幫忙挑股，不改買賣規則
   ===================================================================================== */
async function opp(v) {
  const O = await get("opportunity.json");
  const tagH = t => `<span style="display:inline-block;margin:4px 6px 0 0;padding:2px 8px;border-radius:10px;font-size:13px;border:1px solid var(--line);${t.k === "bad" ? "color:var(--mute)" : ""}">${esc(t.t)}</span>`;
  const row = x => `<div class="li tap" ${go(`#/stock/${x.code}`)}><div class="main"><div class="nm">${esc(x.code)} ${esc(x.name)}<span class="sub" style="margin-left:6px">${esc(x.ind || "")}</span></div>
      <div class="why">離一年高點 ${pc(x.toh)}・營收年增 ${x.yoy == null ? "—" : sg(x.yoy) + "%"}・60 日 ${pc(x.ret60)}</div>
      <div>${x.tags.length ? x.tags.map(tagH).join("") : `<span class="sub">沒有特別標記</span>`}</div></div>
      <div class="rt"><b class="num">${n2(x.close)}</b></div><span class="chev">›</span></div>`;
  const list = (a, empty) => a.length ? `<div class="list">${a.map(row).join("")}</div>` : `<div class="note empty">${empty}</div>`;
  const bull = O.mode === "in" || O.mode === "bull";
  const head = `<div class="card"><div class="sub">${md(O.date)} 收盤・集保資料 ${md(O.tdcc_date)}</div>
     <div style="font-size:18px;font-weight:700;margin-top:4px">${bull ? "多頭選股中：下面是今天的 V2.2 候選股" : "系統空手：先看準備名單，三燈一亮就從這裡挑"}</div>
     <div class="sub" style="margin-top:6px">回場三燈 ${O.green ?? "—"}／3・大盤近 20 天 ${pc(O.taiex_20d)}</div>
     <div class="sub" style="margin-top:6px">${esc(O.note)}</div></div>`;
  v.innerHTML = `<h1>機會股</h1>${head}
    <h2>V2.2 候選股（今天符合買進條件）</h2>${list(O.candidates || [], bull ? "今天沒有候選股" : "系統空手，今天沒有候選股")}
    <h2>準備名單（營收年增 > 20%、離一年高點 10% 以內）</h2>${list(O.prepare || [], "目前沒有")}
    ${det("oppwhy", "標記怎麼來的", lines(OPP_WHY), false)}`;
}
const OPP_WHY = `🟡 族群 N 檔一起創新高：同產業近 5 天也有 3 檔以上創一年新高。V2.2 賺超過 100% 的 22 筆裡，91% 進場時是這樣。
⛔ 籌碼渙散：集保股東人數 12 週增加超過 5%，或 400 張以上大戶 4 週減少超過 0.5 個百分點。創新高的股票遇到這種，之後 20 天比較差（2026 年 1～5 月、6～10 月兩段一致）。
⛔ 大盤和產業都在跌：加權指數近 20 天下跌，而且這檔的產業近 20 天中位數也下跌。2008～2025 年這種時候創新高的股票，將近一半一買就跌。
排序：沒有 ⛔ 的排前面；同樣的，族群檔數多的排前面；再依 60 日漲幅（候選股）或離高點遠近（準備名單）。
這些標記只幫你挑股和排順序，不改 V2.2 的買賣規則。`;

const RULES = `【燈號】大盤 3 燈（錢、人、價）；出場燈亮就全部出場。
【抓底】6 盞全亮才進場：台幣守住、恐慌過、VIX ≥25、融資或法人燈、切割線、底價區。急跌型（一年高點後 35 天內跌超過 12%）不用等底價區。
【抓底買法】離 250 日高點最深的 10 檔（20 日均成交值 ≥ 3,000 萬、上市 ≥ 120 天），漲 50% 停利；大盤跌破抓底日 × 0.8 全部停損。
【多頭買法】3 燈亮 2 盞以上、熊市指標沒亮才買：創 250 日新高、5 日均量 > 20 日均量 2 倍、20 日均成交值 ≥ 3,000 萬、上市 ≥ 250 天、最新月營收年增 > 20%，依 60 日漲幅排前段；訊號日已連 4 根漲停的不買；近 20 日波動 ≥ 6.5% 的不買。
【多頭賣法】收盤跌破買價 × 0.9，或跌破自己的季線；收盤曾漲到買價 2 倍以上，之後從持有期最高收盤回落 15% 就賣（鎖利）。
【換多頭】三燈亮兩盞時，抓底股分兩天賣完。
【煞車】帳戶比高點少 20% 而且燈號不到 3 盞，多頭股全部賣出；3 盞全亮時重設高點。
【部位】每檔 9%、最多 10 檔；手續費＋稅每邊 0.3%。今天收盤決定，明天開盤成交；開盤漲停（≥ 前收 × 1.092）不買。
【成交量限制】每天買進不超過該股 20 日均成交額 3%（抄底）／5%（多頭），沒買滿的之後 5 天內補；每天賣出不超過 10%，賣不完隔天繼續賣（都是整張）。`;

/* =====================================================================================
   我的持股：V2 模擬帳戶＋正常範圍＋策略對照
   ===================================================================================== */
function eqChart(eq) {
  const e = Object.entries(eq || {}).sort();
  if (e.length < 2) return `<div class="meta">累積兩天以上才有走勢圖</div>`;
  return spark(e.map(x => x[1]), 70) + `<div class="meta">${md(e[0][0])}～${md(e.at(-1)[0])}</div>`;
}
async function mine(v) {
  const V = await get("v2.json"), A = V.account || {}, P = V.picks || {};
  const val = A.value ?? P.value;
  const pos = A.pos || [];
  const hold = pos.length ? `<div class="list">${pos.map(p => `<div class="li tap" ${go(`#/stock/${p.code}`)}><div class="main"><div class="nm">${esc(p.code)} ${esc((P.holdings || []).find(h => h.code === p.code)?.name || "")}</div>
      <div class="why">${esc(zh(p.kind))}・${md(p.ent)} 買 ${n2(p.epx)}・${n0(p.sh)} 股・市值 ${wan(p.mv)}</div>
      <div class="why">${p.kind === "多頭" ? `出場線：收盤 < ${n2(p.stop)}（買價 −10%）或 < 季線 ${n2(p.ma60)}` : `停利 ${n2(p.tp)}（+50%）；燈號轉多頭或大盤跌破防災線也會賣`}</div></div>
      <div class="rt"><b class="num">${n2(p.close)}</b><div class="num">${pc(p.ret)}</div></div><span class="chev">›</span></div>`).join("")}</div>` : `<div class="note empty">目前空手</div>`;
  const checks = (P.checks || []).length ? `<div class="card">${P.checks.map(c => `<div style="margin:6px 0">${esc(c)}</div>`).join("")}<div class="meta" style="margin-top:8px">🟡 在歷史正常範圍內・⛔ 超過警戒線（策略可能壞了，要停下來檢查）</div></div>`
    : `<div class="note empty">帳戶開始跑之後才會有</div>`;
  const tr = (V.trades || []).slice().reverse().slice(0, 30);
  const trades = tr.length ? `<div class="wrap"><table class="tbl"><thead><tr><th>日期</th><th>動作</th><th>股票</th><th>價格</th><th>報酬</th></tr></thead><tbody>
      ${tr.map(t => `<tr><td class="num">${md(t.date)}</td><td>${esc(t.side)}・${esc(zh(t.kind))}</td><td>${esc(t.code)} ${esc(t.name || "")}</td><td class="num">${n2(t.px)}</td><td class="num">${t.ret == null || t.ret !== t.ret ? "—" : pc(t.ret)}</td></tr>`).join("")}</tbody></table></div>` : `<div class="note empty">還沒有成交</div>`;
  const cmp = (V.compare || []).length ? `<div class="wrap"><table class="tbl"><thead><tr><th>策略</th><th>市值</th><th>報酬</th><th>離高點</th></tr></thead><tbody>
      ${V.compare.map(c => `<tr><td>${esc(c.name)}</td><td class="num">${wan(c.value)}</td><td class="num">${pc(c.ret)}</td><td class="num">${pc(c.dd)}</td></tr>`).join("")}</tbody></table></div>
      <div class="meta">同樣從 ${md(V.compare[0].since)} 開始、100 萬。以後的新策略會以影子帳戶加在這裡一起比。</div>` : `<div class="note empty">帳戶開始跑之後才會有</div>`;
  const ks = A.stats || {};
  const stat = Object.keys(ks).length ? `<div class="wrap"><table class="tbl"><thead><tr><th></th><th>筆數</th><th>勝率</th><th>贏的平均</th><th>輸的平均</th><th>最大虧</th></tr></thead><tbody>
      ${Object.entries(ks).map(([k, x]) => `<tr><td>${esc(zh(k))}</td><td class="num">${x.n}</td><td class="num">${(x.win * 100).toFixed(0)}%</td><td class="num">${pc(x.avg_win)}</td><td class="num">${pc(x.avg_loss)}</td><td class="num">${pc(x.max_loss)}</td></tr>`).join("")}</tbody></table></div><div class="meta">報酬是那一檔 9% 部位自己的漲跌（含手續費），不是占總資金的比例。</div>` : `<div class="note empty">還沒有賣出的成交</div>`;
  v.innerHTML = `<h1>我的持股</h1><div class="sub">V2.2 模擬帳戶（100 萬起，照規則自動買賣，不是真實下單）</div>
    <div class="card"><div class="sub">帳戶市值</div><div class="big num">${wan(val)}</div><div class="sub num">${val ? pc(val / 1e6 - 1) : "—"}｜現金 ${wan(A.cash)}｜高點 ${wan(A.peak)}（離高點 ${A.peak ? pc(val / A.peak - 1) : "—"}）｜${esc(zh(A.mode || P.mode))}</div>${eqChart(A.eq)}</div>
    <h2>持股</h2>${hold}<h2>正常範圍檢查</h2>${checks}<h2>實際成交統計</h2>${stat}<h2>策略對照</h2>${cmp}<h2>最近成交</h2>${trades}
    <h2>V2.2 回測（2008～2025）</h2><div class="list"><div class="li tap" ${go("#/bt")}><div class="main"><div class="nm">逐年績效・逐次事件・753 筆交易明細</div><div class="why">100 萬 → 1 億 6,719 萬，最大回撤 −27.9%</div></div><span class="chev">›</span></div></div>`;
}

/* =====================================================================================
   搜尋＋個股
   ===================================================================================== */
let IDX = null;
async function find(v) {
  v.innerHTML = `<h1>搜尋</h1><input id="q" class="search" placeholder="股票代號或公司名稱" autocomplete="off" inputmode="search" enterkeyhint="search" aria-label="搜尋股票">
    <div id="hits"></div>`;
  const q = $("#q");
  q.value = sessionStorage.getItem("ap_q") || "";
  IDX = IDX || (await tryget("search/index.json")) || [];
  const hint = `<div class="sub" style="margin:12px 2px">輸入代號（例：2330）或名稱（例：台積）。搜尋範圍是全台股。</div>`;
  const run = () => {
    const s = q.value.trim();
    sessionStorage.setItem("ap_q", s);
    if (!s) { $("#hits").innerHTML = hint; return; }
    const h = IDX.filter(r => r[0].startsWith(s) || (r[1] || "").includes(s)).slice(0, 30);
    $("#hits").innerHTML = h.length ? `<div class="list">${h.map(r => `<div class="li tap" ${go(`#/stock/${r[0]}`)}><div class="main"><div class="nm">${esc(r[0])} ${esc(r[1])}</div><div class="why">${esc(r[2] || "")}</div></div><span class="chev">›</span></div>`).join("")}</div>`
      : `<div class="note empty">找不到「${esc(s)}」</div>`;
  };
  q.oninput = run; run();
  if (!q.value) q.focus();
}
// 點 K 線：顯示當天 日期／開／高／低／收／漲跌（手指按住左右滑也可以）
const KDATA = {}; let KID = 0;
function kPick(e) {
  const sv = e.target.closest && e.target.closest("svg.chart[data-k]"); if (!sv) return;
  const K = KDATA[sv.dataset.k]; if (!K) return;
  const r = sv.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * K.W;
  const i = Math.max(0, Math.min(K.N - 1, Math.floor(px / K.cw))), { o, h, l, c, t } = K.b;
  const fd = d => { d = String(d || "").replace(/-/g, ""); return d.length >= 8 ? `${d.slice(0, 4)}/${d.slice(4, 6)}/${d.slice(6, 8)}` : "—"; };
  const prev = i > 0 ? c[i - 1] : null, ch = prev ? c[i] / prev - 1 : null, x = i * K.cw + K.cw / 2;
  const ln = sv.querySelector(".kx"); if (ln) { ln.setAttribute("x1", x); ln.setAttribute("x2", x); }
  const box = document.getElementById(sv.dataset.k + "i");
  if (box) box.innerHTML = `<b>${fd(t[i])}</b>　開 ${n2(o[i])}　高 ${n2(h[i])}　低 ${n2(l[i])}　收 <b>${n2(c[i])}</b>　${ch == null ? "" : `<span class="${cls(ch)}">${pc(ch, 2)}</span>`}`;
}
document.addEventListener("pointerdown", kPick);
// 不讓手機兩指放大／連點放大
for (const ev of ["gesturestart", "gesturechange"]) document.addEventListener(ev, e => e.preventDefault(), { passive: false });
document.addEventListener("contextmenu", e => { if (e.target.closest && e.target.closest("svg.chart")) e.preventDefault(); });
document.addEventListener("pointermove", e => { if (e.buttons || e.pointerType === "touch") kPick(e); });
function chartBars(b) {
  if (!b || !b.c || b.c.length < 2) return `<div class="empty">沒有走勢資料</div>`;
  const N = b.c.length, { o, h, l, c, t, ma20, ma60 } = b;
  const all = h.concat(l).filter(x => x != null), hi = Math.max(...all), lo = Math.min(...all);
  const W = 640, H = 300, P = 70, cw = (W - P) / N, y = x => 10 + (hi - x) / (hi - lo || 1) * (H - 40);
  let g = "";
  for (let i = 0; i < N; i++) {   // 色盲友善：漲＝空心、跌＝實心
    const x = i * cw + cw / 2, up = c[i] >= o[i], top = y(Math.max(o[i], c[i])), hh = Math.max(1.5, Math.abs(y(o[i]) - y(c[i])));
    g += `<line x1="${x}" x2="${x}" y1="${y(h[i])}" y2="${y(l[i])}" stroke="var(--mute)" stroke-width="1.2"/><rect x="${x - cw * .34}" y="${top}" width="${cw * .68}" height="${hh}" fill="${up ? "var(--bg)" : "var(--mute)"}" stroke="var(--text)" stroke-width="1"/>`;
  }
  const poly = (arr, col, dash) => { const p = (arr || []).map((v, i) => v == null ? null : `${i * cw + cw / 2},${y(v)}`).filter(Boolean); return p.length > 1 ? `<polyline points="${p.join(" ")}" fill="none" stroke="${col}" stroke-width="2" ${dash ? 'stroke-dasharray="6 4"' : ""}/>` : ""; };
  const id = "k" + (++KID); KDATA[id] = { b, N, cw, W, P, H, y };
  return `<div class="kinfo" id="${id}i">點 K 線看當天開高低收</div><svg class="chart" data-k="${id}" viewBox="0 0 ${W} ${H}" role="img" aria-label="日 K 線" style="touch-action:pan-y">${g}${poly(ma20, "#C9A86A")}${poly(ma60, "#8BB8FF", 1)}
    <text x="${W - P + 6}" y="26">${n2(hi)}</text><text x="${W - P + 6}" y="${H - 22}">${n2(lo)}</text><line class="kx" x1="-9" x2="-9" y1="0" y2="${H - 30}" stroke="var(--text)" stroke-width="1" stroke-dasharray="3 3"/></svg>
    <div class="meta">${md(t[0])}～${md(t[N - 1])} 日線　空心＝收漲、實心＝收跌　<span style="color:#C9A86A">— 月線</span>　<span style="color:#8BB8FF">- - 季線</span></div>`;
}
// ===== 個股 K 線（照籌碼K線：日/週/月、MA5/10/20/60、最高最低標、量／法人／大戶／資券副圖；點＝十字線，拖＝往回看，兩指＝縮放） =====
const KC = { up: "#F2474B", dn: "#2DBE60", flat: "#C8CDD3", sig: "#F5C518", ma: [[5, "#5B8DEF"], [10, "#4FD1B5"], [20, "#F5A623"], [60, "#C07CF0"]] };
const KSUB = [["vol", "成交量"], ["inst", "法人"], ["big", "大戶"], ["mrg", "資券"]];
let KS = null;
const kWeek = t => { const d = new Date(+t.slice(0, 4), +t.slice(4, 6) - 1, +t.slice(6, 8)); d.setDate(d.getDate() - ((d.getDay() + 6) % 7)); return d.getFullYear() * 10000 + (d.getMonth() + 1) * 100 + d.getDate(); };
function kAgg(k, mode) {
  const N = k.t.length, sig = new Set(k.sig || []);
  const A = { t: [], o: [], h: [], l: [], c: [], v: [], fi: [], it: [], dl: [], mb: [], sb: [], sig: [] };
  const key = i => mode === "d" ? i : mode === "w" ? kWeek(k.t[i]) : k.t[i].slice(0, 6);
  const add = (a, b) => a == null ? b : b == null ? a : a + b;
  let last = null;
  for (let i = 0; i < N; i++) {
    const kk = key(i), j = A.t.length - 1;
    if (kk !== last || j < 0) {
      A.t.push(k.t[i]); A.o.push(k.o[i]); A.h.push(k.h[i]); A.l.push(k.l[i]); A.c.push(k.c[i]); A.v.push(k.v ? k.v[i] : null);
      for (const f of ["fi", "it", "dl", "mb", "sb"]) A[f].push(k[f] ? k[f][i] : null);
      A.sig.push(sig.has(i)); last = kk;
    } else {
      A.t[j] = k.t[i]; A.h[j] = Math.max(A.h[j], k.h[i]); A.l[j] = Math.min(A.l[j], k.l[i]); A.c[j] = k.c[i];
      A.v[j] = add(A.v[j], k.v ? k.v[i] : null);
      for (const f of ["fi", "it", "dl"]) A[f][j] = add(A[f][j], k[f] ? k[f][i] : null);
      for (const f of ["mb", "sb"]) if (k[f] && k[f][i] != null) A[f][j] = k[f][i];
      A.sig[j] = A.sig[j] || sig.has(i);
    }
  }
  A.ma = KC.ma.map(([p]) => A.c.map((_, i) => { if (i < p - 1) return null; let s = 0; for (let q = i - p + 1; q <= i; q++) s += A.c[q]; return s / p; }));
  A.big = k.big || [];
  return A;
}
function kNice(lo, hi, n) {
  const span = hi - lo || 1, raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  const st = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(+v.toFixed(6));
  return out;
}
const kCol = (A, i) => A.c[i] > A.o[i] ? KC.up : A.c[i] < A.o[i] ? KC.dn : KC.flat;
const kChgCol = x => x > 0 ? KC.up : x < 0 ? KC.dn : "var(--text)";
const kLot = x => x == null ? "—" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toLocaleString("zh-TW")}`;
function kChart(S) {
  const k = S.k;
  if (!k || !k.t || k.t.length < 2) return chartBars(S.bars);
  KS = { k, mode: "d", sub: KS && KS.sub || "vol", A: null, n: 70, end: 0, sel: null, otc: !k.mb };
  kMode("d", true);
  return `<div class="kw">
    <div class="ktop"><div class="kseg">${[["d", "日"], ["w", "週"], ["m", "月"]].map(([m, l]) => `<button data-km="${m}" aria-pressed="${m === "d"}">${l}</button>`).join("")}</div>
      <span class="khint">點看當天・拖動・兩指縮放</span></div>
    <div class="kinfo2" id="kInfo"></div><div class="kma" id="kMa"></div>
    <div class="kpad" id="kPad"><svg id="kMain" class="ksvg"></svg><div class="ksub" id="kSubH"></div><svg id="kSub" class="ksvg"></svg></div>
    <div class="ktabs">${KSUB.map(([s, l]) => `<button data-ks="${s}" aria-pressed="${s === KS.sub}">${l}</button>`).join("")}</div></div>`;
}
function kMode(m, quiet) {
  KS.mode = m; KS.A = kAgg(KS.k, m); const L = KS.A.t.length;
  KS.n = Math.min(L, m === "d" ? 70 : m === "w" ? 52 : 24); KS.end = L; KS.sel = null;
  if (!quiet) { document.querySelectorAll("[data-km]").forEach(b => b.setAttribute("aria-pressed", b.dataset.km === m)); kDraw(); }
}
function kDraw() {
  const pad = document.getElementById("kPad"); if (!pad || !KS) return;
  const A = KS.A, W = Math.max(280, pad.clientWidth), RW = 46, PW = W - RW, MH = 270, SH = 96;
  const e = KS.end, s = Math.max(0, e - KS.n), n = e - s, cw = PW / n;
  KS.geo = { s, e, cw, PW };
  const X = i => (i - s) * cw + cw / 2;
  // 主圖範圍：K 棒＋均線
  let hi = -Infinity, lo = Infinity, hiI = s, loI = s;
  for (let i = s; i < e; i++) { if (A.h[i] > hi) { hi = A.h[i]; hiI = i; } if (A.l[i] < lo) { lo = A.l[i]; loI = i; } }
  let yh = hi, yl = lo;
  for (const m of A.ma) for (let i = s; i < e; i++) if (m[i] != null) { yh = Math.max(yh, m[i]); yl = Math.min(yl, m[i]); }
  const padv = (yh - yl) * 0.08 || yh * 0.02; yh += padv; yl -= padv * 1.6;
  const top = 14, bot = MH - 22, Y = v => top + (yh - v) / (yh - yl) * (bot - top);
  let g = "";
  for (const v of kNice(yl, yh, 4)) { const y = Y(v); if (y < top - 2 || y > bot) continue; g += `<line x1="0" x2="${PW}" y1="${y}" y2="${y}" class="kgrid"/><text x="${PW + 4}" y="${y + 4}" class="kax">${n2(v)}</text>`; }
  // 月份／年份分隔
  let lastLab = -99;
  for (let i = s + 1; i < e; i++) {
    const a = A.t[i - 1], b = A.t[i], chg = KS.mode === "m" ? a.slice(0, 4) !== b.slice(0, 4) : a.slice(4, 6) !== b.slice(4, 6);
    if (!chg) continue;
    const x = X(i) - cw / 2; g += `<line x1="${x}" x2="${x}" y1="${top}" y2="${bot}" class="kgrid"/>`;
    if (x - lastLab > 34) { g += `<text x="${x}" y="${MH - 6}" class="kax" text-anchor="middle">${KS.mode === "m" ? b.slice(0, 4) : +b.slice(4, 6)}</text>`; lastLab = x; }
  }
  // K 棒
  const bw = Math.max(1, cw * 0.68);
  for (let i = s; i < e; i++) {
    const x = X(i), col = kCol(A, i), yo = Y(A.o[i]), yc = Y(A.c[i]);
    g += `<line x1="${x}" x2="${x}" y1="${Y(A.h[i])}" y2="${Y(A.l[i])}" stroke="${col}" stroke-width="1"/>`;
    g += A.o[i] === A.c[i] ? `<line x1="${x - bw / 2}" x2="${x + bw / 2}" y1="${yc}" y2="${yc}" stroke="${col}" stroke-width="1.2"/>`
      : `<rect x="${x - bw / 2}" y="${Math.min(yo, yc)}" width="${bw}" height="${Math.max(1, Math.abs(yo - yc))}" fill="${col}"/>`;
    if (A.sig[i]) g += `<path d="M${x} ${bot - 9}l5 8h-10z" fill="${KC.sig}"/>`;
  }
  A.ma.forEach((m, j) => { const p = []; for (let i = s; i < e; i++) if (m[i] != null) p.push(`${X(i).toFixed(1)},${Y(m[i]).toFixed(1)}`); if (p.length > 1) g += `<polyline points="${p.join(" ")}" fill="none" stroke="${KC.ma[j][1]}" stroke-width="1.3"/>`; });
  // 最高／最低
  const lab = (i, v, col, yy) => { const left = X(i) < PW / 2; return `<text x="${left ? X(i) + 4 : X(i) - 4}" y="${yy}" fill="${col}" class="khl" text-anchor="${left ? "start" : "end"}">${left ? "←" : ""}${n2(v)}${left ? "" : "→"}</text>`; };
  g += lab(hiI, hi, KC.up, Y(hi) + 4) + lab(loI, lo, KC.dn, Y(lo) + 12);
  // 十字線
  const sel = KS.sel;
  if (sel != null && sel >= s && sel < e) {
    const x = X(sel), y = Y(A.c[sel]);
    g += `<line x1="${x}" x2="${x}" y1="${top}" y2="${bot}" class="kx2"/><line x1="0" x2="${PW}" y1="${y}" y2="${y}" class="kx2"/>
      <rect x="${PW + 1}" y="${y - 10}" width="${RW - 2}" height="20" rx="3" fill="var(--text)"/><text x="${PW + 4}" y="${y + 4}" class="kax" fill="var(--bg)" style="fill:var(--bg)">${n2(A.c[sel])}</text>`;
  }
  const main = document.getElementById("kMain"); main.setAttribute("viewBox", `0 0 ${W} ${MH}`); main.setAttribute("height", MH); main.innerHTML = g;
  // 資訊列
  const i = sel != null ? sel : e - 1, pv = i > 0 ? A.c[i - 1] : null, ch = pv ? A.c[i] - pv : null;
  const fd = t => `${t.slice(0, 4)}/${t.slice(4, 6)}/${t.slice(6, 8)}`;
  const cc = kChgCol(ch);
  document.getElementById("kInfo").innerHTML = `<span class="kd">${fd(A.t[i])}</span> 開 ${n2(A.o[i])} 高 ${n2(A.h[i])} 低 ${n2(A.l[i])} 收 <b style="color:${cc}">${n2(A.c[i])}</b> <span style="color:${cc}">${ch == null ? "" : `${ch > 0 ? "▲" : ch < 0 ? "▼" : ""}${n2(Math.abs(ch))} (${pc(ch / pv, 2)})`}</span>`;
  document.getElementById("kMa").innerHTML = KC.ma.map(([p, col], j) => `<span style="color:${col}">MA${p} ${n2(A.ma[j][i] == null ? null : +A.ma[j][i].toFixed(2))}</span>`).join("");
  kDrawSub(W, PW, RW, SH, s, e, cw, X, i);
}
function kBigAt(A, t) { let v = null; for (const [d, p] of A.big) { if (d <= t) v = p; else break; } return v; }
function kDrawSub(W, PW, RW, SH, s, e, cw, X, i) {
  const A = KS.A, sub = KS.sub, top = 6, bot = SH - 4; let g = "", head = "";
  const bw = Math.max(1, cw * 0.68);
  const bars = (vals, colf) => {
    let mx = 0, mn = 0; for (let q = s; q < e; q++) if (vals[q] != null) { mx = Math.max(mx, vals[q]); mn = Math.min(mn, vals[q]); }
    const span = mx - mn || 1, Y = v => top + (mx - v) / span * (bot - top), y0 = Y(0);
    for (let q = s; q < e; q++) { const v = vals[q]; if (v == null) continue; const y = Y(v); g += `<rect x="${X(q) - bw / 2}" y="${Math.min(y, y0)}" width="${bw}" height="${Math.max(1, Math.abs(y - y0))}" fill="${colf(q, v)}"/>`; }
    if (mn < 0) g += `<line x1="0" x2="${PW}" y1="${y0}" y2="${y0}" class="kgrid"/>`;
    g += `<text x="${PW + 4}" y="${top + 10}" class="kax">${kShort(mx)}</text>` + (mn < 0 ? `<text x="${PW + 4}" y="${bot}" class="kax">${kShort(mn)}</text>` : "");
  };
  if (sub === "vol") {
    bars(A.v, q => kCol(A, q)); head = `成交量 <b>${n0(A.v[i])}</b> 張`;
  } else if (sub === "inst") {
    const tot = A.t.map((_, q) => A.fi[q] == null && A.it[q] == null && A.dl[q] == null ? null : (A.fi[q] || 0) + (A.it[q] || 0) + (A.dl[q] || 0));
    bars(tot, (q, v) => v >= 0 ? KC.up : KC.dn);
    const sp = (l, x) => `${l} <b style="color:${kChgCol(x)}">${kLot(x)}</b>`;
    head = `${sp("外資", A.fi[i])}　${sp("投信", A.it[i])}　${sp("自營", A.dl[i])}　${sp("合計", tot[i])} 張`;
  } else if (sub === "big") {
    const vals = A.t.map(t => kBigAt(A, t)); let mx = -Infinity, mn = Infinity;
    for (let q = s; q < e; q++) if (vals[q] != null) { mx = Math.max(mx, vals[q]); mn = Math.min(mn, vals[q]); }
    if (mx > -Infinity) {
      const pd = (mx - mn) * 0.15 || 0.5, Y = v => top + (mx + pd - v) / (mx - mn + 2 * pd) * (bot - top), p = [];
      for (let q = s; q < e; q++) if (vals[q] != null) p.push(`${X(q).toFixed(1)},${Y(vals[q]).toFixed(1)}`);
      g += `<polyline points="${p.join(" ")}" fill="none" stroke="#5B8DEF" stroke-width="1.6"/><text x="${PW + 4}" y="${top + 10}" class="kax">${mx.toFixed(1)}%</text><text x="${PW + 4}" y="${bot}" class="kax">${mn.toFixed(1)}%</text>`;
    }
    const v = vals[i], j = A.t.indexOf(A.t[i]); let w4 = null;
    { const t = A.t[i], arr = A.big.filter(([d]) => d <= t); if (arr.length > 4) w4 = arr.at(-1)[1] - arr.at(-5)[1]; }
    head = v == null ? "400 張以上大戶：沒有資料（集保只有近一年）" : `400 張以上大戶 <b>${v.toFixed(2)}%</b>　4 週 <b style="color:${kChgCol(w4)}">${w4 == null ? "—" : (w4 >= 0 ? "+" : "−") + Math.abs(w4).toFixed(2)}</b> 個百分點`;
  } else {
    if (KS.otc) { head = "資券：目前只有上市股票的資料"; }
    else {
      bars(A.mb, () => "#F5A623");
      let mx = 0; for (let q = s; q < e; q++) if (A.sb[q] != null) mx = Math.max(mx, A.sb[q]);
      const p = []; for (let q = s; q < e; q++) if (A.sb[q] != null) p.push(`${X(q).toFixed(1)},${(top + (1 - A.sb[q] / (mx || 1)) * (bot - top)).toFixed(1)}`);
      if (p.length > 1) g += `<polyline points="${p.join(" ")}" fill="none" stroke="#5B8DEF" stroke-width="1.4"/>`;
      head = `<span style="color:#F5A623">融資餘額 <b>${n0(A.mb[i])}</b></span>　<span style="color:#5B8DEF">融券餘額 <b>${n0(A.sb[i])}</b></span> 張`;
    }
  }
  if (KS.sel != null && KS.sel >= s && KS.sel < e) g += `<line x1="${X(KS.sel)}" x2="${X(KS.sel)}" y1="0" y2="${SH}" class="kx2"/>`;
  const el = document.getElementById("kSub"); el.setAttribute("viewBox", `0 0 ${W} ${SH}`); el.setAttribute("height", SH); el.innerHTML = g;
  document.getElementById("kSubH").innerHTML = head;
}
const kShort = x => { const a = Math.abs(x); return a >= 1e4 ? (x / 1e4).toFixed(1) + "萬" : a >= 1e3 ? (x / 1e3).toFixed(1) + "K" : Math.round(x) + ""; };
// 觸控：點＝十字線（再點一次收起）、單指拖＝往回看（十字線開著時是移動十字線）、兩指＝縮放
(() => {
  const P = new Map(); let st = null;
  const idx = x => { const r = document.getElementById("kPad").getBoundingClientRect(), G = KS.geo; return Math.max(G.s, Math.min(G.e - 1, G.s + Math.floor((x - r.left) / G.cw))); };
  document.addEventListener("pointerdown", e => {
    const pad = e.target.closest && e.target.closest("#kPad"); if (!pad || !KS) return;
    P.set(e.pointerId, e.clientX); try { pad.setPointerCapture(e.pointerId); } catch (_) {}
    if (P.size === 1) st = { x0: e.clientX, y0: e.clientY, end0: KS.end, moved: false };
    if (P.size === 2) { const xs = [...P.values()]; st = { pinch: Math.abs(xs[0] - xs[1]) || 1, n0: KS.n, moved: true }; }
  });
  document.addEventListener("pointermove", e => {
    if (!st || !P.has(e.pointerId) || !KS) return;
    P.set(e.pointerId, e.clientX);
    const L = KS.A.t.length;
    if (st.pinch && P.size >= 2) {
      const xs = [...P.values()], d = Math.abs(xs[0] - xs[1]) || 1;
      KS.n = Math.max(15, Math.min(L, Math.round(st.n0 * st.pinch / d))); KS.end = Math.max(KS.n, KS.end); kDraw(); return;
    }
    const dx = e.clientX - st.x0;
    if (!st.moved && Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(e.clientY - st.y0)) st.moved = true;
    if (!st.moved) return;
    if (KS.sel != null) KS.sel = idx(e.clientX);
    else KS.end = Math.max(KS.n, Math.min(L, st.end0 - Math.round(dx / KS.geo.cw)));
    kDraw();
  });
  const up = e => {
    if (!P.has(e.pointerId)) return; P.delete(e.pointerId);
    if (st && !st.moved && !st.pinch && e.type === "pointerup" && KS) { const i = idx(e.clientX); KS.sel = KS.sel == null ? i : (KS.sel === i ? null : i); kDraw(); }
    if (!P.size) st = null;
  };
  document.addEventListener("pointerup", up); document.addEventListener("pointercancel", up);
  document.addEventListener("click", e => {
    const m = e.target.closest && e.target.closest("[data-km]"); if (m && KS) { kMode(m.dataset.km); return; }
    const t = e.target.closest && e.target.closest("[data-ks]");
    if (t && KS) { KS.sub = t.dataset.ks; document.querySelectorAll("[data-ks]").forEach(b => b.setAttribute("aria-pressed", b.dataset.ks === KS.sub)); kDraw(); }
  });
  window.addEventListener("resize", () => KS && document.getElementById("kPad") && kDraw());
})();
const lots = x => x == null ? "—" : `<span class="${cls(x)}">${sg(Math.round(x / 1000))}</span> 張`;
function instTable(b) {
  if (!b) return `<div class="sub">沒有法人資料</div>`;
  return `<div class="wrap"><table class="tbl"><thead><tr><th></th><th>今日</th><th>5 日</th><th>20 日</th></tr></thead><tbody>
    <tr><td>外資</td><td class="num">${lots(b.f_today)}</td><td class="num">${lots(b.f_5)}</td><td class="num">${lots(b.f_20)}</td></tr>
    <tr><td>投信</td><td class="num">${lots(b.t_today)}</td><td class="num">${lots(b.t_5)}</td><td class="num">${lots(b.t_20)}</td></tr>
    <tr><td>自營</td><td class="num">${lots(b.d_today)}</td><td class="num">${lots(b.d_5)}</td><td class="num">${lots(b.d_20)}</td></tr></tbody></table></div>
    <div class="meta">外資連續 ${stk(b.f_streak)}・投信連續 ${stk(b.t_streak)}</div>`;
}
function chk(S) {
  const k = S.chk || {}, ok = x => x == null ? "—" : x ? "🟡" : "⚪";
  const rows = [["創 250 日新高（差 0.1% 內）", k.vs_h250 == null ? null : k.vs_h250 >= -0.001, `離高點 ${pc(k.vs_h250)}`],
    ["5 日均量 > 20 日均量 2 倍", k.vol_ratio == null ? null : k.vol_ratio > 2, `${n2(k.vol_ratio)} 倍`],
    ["20 日均成交值 ≥ 3,000 萬", k.val20 == null ? null : k.val20 >= 3e7, k.val20 >= 1e8 ? `${n2(k.val20 / 1e8)} 億` : `${n0((k.val20 || 0) / 1e4)} 萬`],
    ["最新月營收年增 > 20%", S.rev_yoy == null ? null : S.rev_yoy > 20, S.rev_yoy == null ? "沒有資料" : `${sg(S.rev_yoy)}%`],
    ["20 日波動 < 6.5%", k.vol20 == null ? null : k.vol20 < 0.065, k.vol20 == null ? "沒有資料" : `${(k.vol20 * 100).toFixed(1)}%`],
    ["沒有連 4 根漲停", k.lu4 == null ? null : k.lu4 < 4, k.lu4 == null ? "沒有資料" : `近 4 天漲停 ${k.lu4} 根`]];
  return rows.map(r => `<div style="margin:6px 0">${ok(r[1])} ${esc(r[0])}<span class="sub">　${esc(r[2])}</span></div>`).join("") +
    `<div class="meta">近 60 日漲幅 ${pc(k.ret60)}（候選依這個排名）。另需上市滿 250 天、大盤燈號 ≥ 2 盞且熊市指標沒亮。</div>`;
}
function bin(bins, x) { for (let i = 0; i < bins.length - 1; i++) if (x > bins.at(i) && x <= bins.at(i + 1)) return i; return -1; }
function health(S, H, V) {
  const h = S.hc || {}, I = S.inst, g = ((V || {}).lights || {}).green, items = [];
  const add = (bad, name, txt) => items.push({ bad, name, txt });
  if (h.r20 != null) add(h.r20 > 0.5 || h.dev60 > 0.4, "追高", `近 20 天 ${pc(h.r20)}、離月線 ${pc(h.dev20)}、離季線 ${pc(h.dev60)}` + (h.r20 > 0.5 || h.dev60 > 0.4 ? "：已經漲很多，追進去容易買在高點" : ""));
  if (h.vol1 != null) add(h.vol1 > 3 && h.black, "成交量", `今天量是 20 日均量 ${n2(h.vol1)} 倍、${h.black ? "收黑" : "收紅"}` + (h.vol1 > 3 && h.black ? "：爆量收黑，可能有人在出貨" : ""));
  if (S.rev_yoy == null) add(null, "業績", "沒有月營收資料");
  else { const slow = h.yoy_prev3 != null && S.rev_yoy - h.yoy_prev3 < -20; add(S.rev_yoy < 0 || slow, "業績", `最新月營收年增 ${sg(S.rev_yoy)}%（前 3 個月平均 ${h.yoy_prev3 == null ? "—" : sg(h.yoy_prev3) + "%"}）` + (S.rev_yoy < 0 ? "：營收衰退" : slow ? "：成長在變慢，V2 的輸家常見這個狀況" : "")); }
  if (!I) add(null, "法人", "沒有法人資料");
  else { const s5 = (I.f_5 || 0) + (I.t_5 || 0), s20 = (I.f_20 || 0) + (I.t_20 || 0); add(s5 < 0 && s20 < 0, "法人", `外資＋投信 5 日 ${sg(Math.round(s5 / 1000))} 張、20 日 ${sg(Math.round(s20 / 1000))} 張` + (s5 < 0 && s20 < 0 ? "：一直在賣" : "")); }
  if (g != null) add(g < 2, "大盤", `燈號亮 ${g}／3` + (g < 2 ? "：大盤不好時，個股突破大多失敗" : ""));
  let cell = null;
  if (H && h.r20 != null && h.dev60 != null) cell = H.cells[`${bin(H.r_bins, h.r20)}_${bin(H.d_bins, h.dev60)}`];
  const nbad = items.filter(x => x.bad).length, hot = items.find(x => x.name === "追高")?.bad || (cell && cell.bad20 > 0.3);
  const verdict = hot ? "⛔ 過熱：現在追進去風險高" : nbad >= 2 ? `⛔ 風險偏高：${nbad} 項要注意` : nbad === 1 ? "🟡 大致正常，有 1 項要注意" : "🟡 沒有明顯風險";
  const B = (H || {}).base || {};
  const hist = cell ? `<div class="sub" style="margin-top:10px">過去 18 年同樣狀態（20 天 ${pc(h.r20, 0)}、離季線 ${pc(h.dev60, 0)}）的股票，隔天買進後：</div>
    <div class="wrap"><table class="tbl"><thead><tr><th></th><th>這種狀態</th><th>所有股票</th></tr></thead><tbody>
    <tr><td>20 天後上漲機率</td><td class="num">${(cell.win20 * 100).toFixed(0)}%</td><td class="num">${(B.win20 * 100).toFixed(0)}%</td></tr>
    <tr><td>20 天平均報酬</td><td class="num">${pc(cell.f20)}</td><td class="num">${pc(B.f20)}</td></tr>
    <tr><td>60 天後上漲機率</td><td class="num">${(cell.win60 * 100).toFixed(0)}%</td><td class="num">${(B.win60 * 100).toFixed(0)}%</td></tr>
    <tr><td>20 天內中途最深（中位數）</td><td class="num">${pc(cell.dd20)}</td><td class="num">${pc(B.dd20)}</td></tr>
    <tr><td>20 天內曾跌超過 15%</td><td class="num">${(cell.bad20 * 100).toFixed(0)}%</td><td class="num">—</td></tr></tbody></table></div>
    <div class="meta">樣本 ${n0(cell.n)} 次，含手續費。這是過去的機率，不是預測。</div>` : `<div class="meta" style="margin-top:8px">這種狀態歷史樣本太少，沒有對照。</div>`;
  return `<div style="font-size:18px;font-weight:700">${esc(verdict)}</div>
    ${items.map(x => `<div style="margin:8px 0">${x.bad == null ? "⚪" : x.bad ? "⛔" : "🟡"} <b>${esc(x.name)}</b>　<span class="sub">${esc(x.txt)}</span></div>`).join("")}
    <div class="sub">位置：離一年高點 ${pc((S.chk || {}).vs_h250)}、離一年低點 ${pc(h.vs_l250)}</div>${hist}`;
}
async function stock(v, code) {
  const [S, H, V] = await Promise.all([get(`stocks/${code}.json`), tryget("health.json"), tryget("v2.json")]);
  const b = S.bars || {}, c = (b.c || []).at(-1), p = (b.c || []).at(-2);
  v.innerHTML = `<h1>${esc(S.code)} ${esc(S.name)}</h1><div class="sub"><a ${go("#/find")}>‹ 搜尋</a>　${esc(S.industry || "")}</div>
    ${S.v2 ? `<div class="note" style="margin-top:8px">🟡 ${esc(S.v2)}</div>` : ""}
    <div class="card"><div class="row" style="align-items:baseline;gap:10px"><span class="big num">${n2(c)}</span><span class="num ${cls(c - p)}" style="font-size:18px">${p ? pc(c / p - 1, 2) : ""}</span></div>
    <dl class="kv num" style="margin-top:8px"><dt>月線／季線</dt><dd>${n2((b.ma20 || []).at(-1))}／${n2((b.ma60 || []).at(-1))}</dd><dt>最新月營收年增</dt><dd>${S.rev_yoy == null ? "—" : sg(S.rev_yoy) + "%"}</dd></dl></div>
    <h2>個股健檢</h2><div class="card">${health(S, H, V)}</div>
    <h2>V2.2 多頭買進條件（以今天收盤看）</h2><div class="card">${chk(S)}</div>
    <div class="card kcard">${kChart(S)}</div><h2>法人買賣超</h2><div class="card">${instTable(S.inst)}</div>`;
  if (S.k) requestAnimationFrame(kDraw);
}

async function bt(v) {
  const B = await get("backtest.json"), C = B.trade_cols, ix = k => C.indexOf(k);
  const yr = `<div class="wrap"><table class="tbl"><thead><tr><th>年</th><th>年底市值</th><th>報酬</th><th>大盤</th><th>年內最深</th><th>筆數</th></tr></thead><tbody>
    ${B.years.map(y => `<tr><td class="num">${y.year}</td><td class="num">${wan(y.end)}</td><td class="num">${pc(y.ret, 0)}</td><td class="num">${pc(y.taiex, 0)}</td><td class="num">${pc(y.dd, 0)}</td><td class="num">${y.trades}</td></tr>`).join("")}</tbody></table></div>`;
  const st = `<div class="wrap"><table class="tbl"><thead><tr><th></th><th>筆數</th><th>勝率</th><th>贏的平均</th><th>輸的平均</th><th>最大賺</th><th>最大虧</th><th>持有天數中位</th></tr></thead><tbody>
    ${Object.entries(B.stats).map(([k, x]) => `<tr><td>${esc(zh(k))}</td><td class="num">${x.n}</td><td class="num">${(x.win * 100).toFixed(0)}%</td><td class="num">${pc(x.avg_win)}</td><td class="num">${pc(x.avg_loss)}</td><td class="num">${pc(x.max_win, 0)}</td><td class="num">${pc(x.max_loss)}</td><td class="num">${x.med_days}</td></tr>`).join("")}</tbody></table></div><div class="meta">每筆報酬是那 9% 部位自己的漲跌，含手續費。</div>`;
  const ev = `<div class="wrap"><table class="tbl"><thead><tr><th>出場日</th><th>出場點</th><th>之後最低</th><th>結果</th><th>回場點</th><th>比出場價</th><th>離底</th></tr></thead><tbody>
    ${B.events.slice().reverse().map(e => `<tr><td class="num">${e.exit.slice(0, 4)}/${md(e.exit)}</td><td class="num">${n0(e.exit_px)}</td><td class="num">${e.low ? `${n0(e.low)}（${pc(e.low_pct, 0)}）` : "—"}</td><td>${esc(e.next)}${e.next_date ? " " + md(e.next_date) : ""}</td><td class="num">${n0(e.next_px)}</td><td class="num">${pc(e.vs_exit, 0)}</td><td class="num">${pc(e.above_low, 0)}</td></tr>`).join("")}</tbody></table></div>
    <div class="meta">「比出場價」：回場時大盤比出場時高或低多少（負數＝出場有躲掉跌幅）。「離底」：回場點比這段最低點高多少。</div>`;
  const rows = B.trades.slice().reverse();
  const tl = q => rows.filter(r => !q || String(r[ix("code")]).startsWith(q) || String(r[ix("ent")]).startsWith(q)).slice(0, 200).map(r => `<tr><td class="num">${r[ix("code")]}</td><td>${esc(zh(r[ix("kind")]))}</td><td class="num">${r[ix("ent")].slice(0, 4)}/${md(r[ix("ent")])} ${n2(r[ix("epx")])}</td><td class="num">${md(r[ix("out")])} ${n2(r[ix("opx")])}</td><td class="num">${pc(r[ix("ret")])}</td><td>${esc(r[ix("why")])}</td></tr>`).join("");
  v.innerHTML = `<h1>V2.2 回測</h1><div class="sub"><a ${go("#/mine")}>‹ 我的持股</a>　${esc(B.period)}，100 萬起，今天決定、明天開盤成交，含手續費與稅，不含配息</div>
    <div class="card"><dl class="kv num"><dt>期末</dt><dd>${wan(B.end)}</dd><dt>年化</dt><dd>${pc(B.cagr)}</dd><dt>最大回撤</dt><dd>${pc(B.max_dd)}</dd></dl></div>
    <h2>逐年</h2>${yr}<h2>多頭股 vs 抓底股</h2>${st}<h2>每一次出場事件</h2>${ev}
    <h2>交易明細</h2><input id="tq" class="search" placeholder="輸入代號或年份（例：2330、2020）" inputmode="search"><div class="wrap"><table class="tbl"><thead><tr><th>代號</th><th>類型</th><th>買</th><th>賣</th><th>報酬</th><th>原因</th></tr></thead><tbody id="tb">${tl("")}</tbody></table></div><div class="meta">最多顯示 200 筆，用搜尋找其他的。</div>`;
  $("#tq").oninput = e => $("#tb").innerHTML = tl(e.target.value.trim());
}
const WAKE = "https://alphapilot-brief.xchixmeng.workers.dev";
async function sys(v) {
  const B = await tryget("build.json");
  v.innerHTML = `<h1>系統</h1><div class="card"><dl class="kv num"><dt>資料日</dt><dd>${md((B || {}).date)}</dd><dt>產生時間</dt><dd>${esc((B || {}).built_at || "—")}</dd>
    <dt>個股</dt><dd>${n0((B || {}).stocks)} 檔</dd><dt>法人資料</dt><dd>${(B || {}).inst_ok ? "已到" : "未到"}</dd><dt>策略</dt><dd>V2.2（2026-11-29 起）</dd></dl></div>
    <div class="card"><div style="font-weight:700">資料沒更新？</div><div class="sub" id="wkst">檢查中…</div>
    <button id="wkbtn" class="btn" style="margin-top:8px;width:100%;padding:12px;font-size:16px">立即抓資料</button><div class="sub" id="wkmsg"></div></div>
    <div class="card sub">全部資料在雲端產生，家裡電腦不用開。Cloudflare 每天準時叫 GitHub 跑：06:30 早上燈號、13:10 下午燈號、17:35 抓收盤資料（接著算燈號和選股）、21:45 融資公布後再算一次；18:30～22:30 每小時檢查，資料沒進來會自動再叫。這個按鈕是手動後手。</div>`;
  const st = $("#wkst"), btn = $("#wkbtn"), msg = $("#wkmsg");
  const show = j => {
    const last = j.last ? `；上次叫醒 ${new Date(j.last.at).toLocaleTimeString("zh-TW", { hour: "2-digit", minute: "2-digit", hour12: false })}（${({ auto: "自動補抓", clock: "定時", app: "按鈕" })[j.last.by] || j.last.by}）` : "";
    st.textContent = (j.holiday ? `今天 ${md(j.today)} 休市` : j.data_ready ? `🟡 今天 ${md(j.today)} 的資料已經進來` : `⛔ 今天 ${md(j.today)} 的資料還沒進來`) + last;
  };
  try { show(await (await fetch(WAKE + "/api/refresh-status", { cache: "no-store" })).json()); } catch (e) { st.textContent = "連不到雲端 Worker"; }
  btn.onclick = async () => {
    btn.disabled = true; msg.textContent = "叫醒中…";
    try { const j = await (await fetch(WAKE + "/api/refresh", { method: "POST" })).json(); show(j); msg.textContent = (j.ok ? "🟡 " : "⛔ ") + j.msg; }
    catch (e) { msg.textContent = "⛔ 連不到雲端 Worker：" + e.message; }
    setTimeout(() => { btn.disabled = false; }, 10000);
  };
}

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
route();

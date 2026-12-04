// ตัวแปรและฟังก์ชันที่ทุกหน้าใช้ร่วมกัน: สี, รูปแบบตัวเลข, tooltip, กราฟเส้น

const C = { crit: "var(--crit)", critZone: "var(--crit-zone)", critInk: "var(--crit-ink)", watch: "var(--watch)", good: "var(--good)", goodInk: "var(--good-ink)", ink: "var(--ink)", ink3: "var(--ink-3)", muted: "var(--muted-dot)", track: "var(--track)", slate: "var(--line-chart)", surface: "var(--surface)" };
const LEVEL_COLOR = { ok: C.good, watch: C.watch, alert: C.crit };
const WATCH_RATIO = 0.9;
const levelOf = (p, thr) => (p >= thr ? "alert" : p >= thr * WATCH_RATIO ? "watch" : "ok");
// ระดับความเร่งด่วน: P1 มาจากโมเดล, P2 เป็นกฎเสริมนอกโมเดลเมื่อเครื่องมือสึกถึงขีดจำกัด
const PRIORITY = {
  1: { code: "P1", cls: "alert", action: "ตรวจทันที" },
  2: { code: "P2", cls: "watch", action: "วางแผนเปลี่ยนเครื่องมือ" },
  3: { code: "P3", cls: "ok", action: "เดินเครื่องต่อ" },
};
const priorityOf = (p, wear, thr) => (p >= thr ? 1 : wear >= S.info.wear_rule.limit ? 2 : 3);
const LIMIT_NAME = { heat: "ระบายความร้อนไม่ทัน", power: "กำลังเครื่องผิดปกติ", strain: "แรงกระทำเกินพิกัด", wear: "เครื่องมือสึกมาก" };
const ICON = {
  alert: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M10 2 1 18h18L10 2Zm-.9 6h1.8v5H9.1V8Zm0 6.5h1.8v1.8H9.1v-1.8Z"/></svg>',
  ok: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M10 1.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17Zm-1.2 12.1L5 9.8l1.3-1.3 2.5 2.5 4.9-4.9L15 7.4l-6.2 6.2Z"/></svg>',
  arrow: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 10h11M11 6l4 4-4 4"/></svg>',
};
const FIELD_META = {
  air_temp: { name: "อุณหภูมิอากาศ", short: "อุณหภูมิอากาศ", unit: "K", step: 0.1, dec: 1 },
  process_temp: { name: "อุณหภูมิกระบวนการผลิต", short: "อุณหภูมิกระบวนการ", unit: "K", step: 0.1, dec: 1 },
  rpm: { name: "รอบหมุน", short: "รอบหมุน", unit: "rpm", step: 1, dec: 0 },
  torque: { name: "แรงบิด", short: "แรงบิด", unit: "Nm", step: 0.1, dec: 1 },
  tool_wear: { name: "การสึกของเครื่องมือ", short: "การสึก", unit: "นาที", step: 1, dec: 0 },
};
const WHATIF_ORDER = ["tool_wear", "torque", "rpm", "process_temp", "air_temp"];
const S = { info: null, request: 0, whatifRequest: 0, type: "L", preset: null, machine: null, explainRequest: 0, timer: null, gaugeP: 0, whatVar: "tool_wear", lastCause: null, rows: [], hasLabel: false, thr: 0.5, level: 0, curve: null };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 0) => Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (p) => { const v = p * 100; return v > 0 && v < 1 ? "<1" : v > 99 && v < 100 ? ">99" : v.toFixed(v < 10 ? 1 : 0); };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const ease = (t) => 1 - Math.pow(1 - t, 3);

// เรียก API แล้วคืน { data } หรือ { errors } เสมอ หน้าเว็บจึงไม่ค้างแม้เซิร์ฟเวอร์ปิดอยู่
async function api(url, options) {
  try {
    const res = await fetch(url, options);
    const data = await res.json();
    return res.ok ? { data } : { errors: data.errors };
  } catch (e) {
    return { errors: ["เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ตรวจว่าโปรแกรมเว็บยังเปิดอยู่ แล้วลองใหม่"] };
  }
}
const postJSON = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function showErrors(id, errors = []) {
  $(id).innerHTML = errors.length ? `<div class="errors" role="alert">${errors.map(esc).join("<br>")}</div>` : "";
}

const tip = {
  el: null,
  show(x, y, html) {
    this.el = this.el || $("tip");
    this.el.innerHTML = html;
    this.el.classList.add("show");
    const r = this.el.getBoundingClientRect();
    let left = x + 14, top = y - r.height - 10;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
    if (top < 8) top = y + 16;
    this.el.style.left = left + "px";
    this.el.style.top = top + "px";
  },
  hide() { (this.el || $("tip")).classList.remove("show"); },
};

function nearestIdx(xs, x) { let bi = 0, bd = Infinity; xs.forEach((v, i) => { const dd = Math.abs(v - x); if (dd < bd) { bd = dd; bi = i; } }); return bi; }
function niceTicks(a, b, n = 5) {
  const span = b - a, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => span / s <= n) || 10 * mag;
  const out = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function lineChart(el, o) {
  const W = Math.max(el.clientWidth, 280), H = o.height || 240;
  const M = { l: 46, r: 14, t: 12, b: 40 };
  const xmin = o.xmin ?? o.xs[0], xmax = o.xmax ?? o.xs[o.xs.length - 1];
  const ymin = o.ymin ?? 0, ymax = o.ymax ?? Math.max(...o.ys) * 1.08;
  const X = (v) => M.l + ((v - xmin) / (xmax - xmin)) * (W - M.l - M.r);
  const Y = (v) => H - M.b - ((v - ymin) / (ymax - ymin)) * (H - M.t - M.b);
  const path = o.ys.map((y, i) => `${i ? "L" : "M"}${X(o.xs[i]).toFixed(1)} ${Y(y).toFixed(1)}`).join("");
  const area = `${path}L${X(o.xs[o.xs.length - 1]).toFixed(1)} ${Y(ymin)}L${X(o.xs[0]).toFixed(1)} ${Y(ymin)}Z`;
  const yt = o.yTicks || niceTicks(ymin, ymax, 4), xt = o.xTicks || niceTicks(xmin, xmax, Math.max(3, Math.floor(W / 110)));
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  if (o.threshold != null && o.safeBelow) s += `<rect x="${M.l}" y="${Y(o.threshold)}" width="${W - M.l - M.r}" height="${Y(ymin) - Y(o.threshold)}" fill="${C.good}" fill-opacity="0.1"/><text x="${W - M.r - 8}" y="${Y(ymin) - 7}" text-anchor="end" font-size="11" font-weight="600" fill="${C.goodInk}">โซนปลอดภัย</text>`;
  if (o.outside) {
    const [lo, hi] = o.outside, ob = (x0, x1, anchor, tx) => `<rect x="${x0}" y="${M.t}" width="${x1 - x0}" height="${H - M.t - M.b}" fill="${C.muted}" fill-opacity="0.18"/><text x="${tx}" y="${M.t + 12}" text-anchor="${anchor}" font-size="10.5" fill="${C.ink3}">นอกช่วงข้อมูลเทรน</text>`;
    if (lo > xmin) s += ob(M.l, X(lo), "start", M.l + 4);
    if (hi < xmax) s += ob(X(hi), W - M.r, "end", W - M.r - 4);
  }
  s += `<g class="axis">` + yt.map((v) => `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end">${o.yFmt(v)}</text>`).join("");
  s += xt.map((v) => `<text x="${X(v)}" y="${H - M.b + 18}" text-anchor="middle">${o.xFmt(v)}</text>`).join("") + `</g>`;
  s += `<text class="axis-title" x="${(M.l + W - M.r) / 2}" y="${H - 4}" text-anchor="middle">${esc(o.xLabel)}</text>`;
  if (!o.noArea) s += `<path d="${area}" fill="${o.color}" fill-opacity="0.1"/>`;
  if (o.threshold != null && o.thresholdLine !== false) s += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(o.threshold)}" y2="${Y(o.threshold)}" stroke="${C.ink}" stroke-width="1.5" stroke-dasharray="5 4"/>`;
  s += `<path d="${path}" fill="none" stroke="${o.color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
  if (o.vline != null) s += `<line x1="${X(o.vline)}" x2="${X(o.vline)}" y1="${M.t}" y2="${H - M.b}" stroke="${C.ink}" stroke-width="1.5"/>`;
  if (o.best) s += `<circle cx="${X(o.best.x)}" cy="${Y(o.best.y)}" r="5" fill="${C.good}" stroke="${C.surface}" stroke-width="2"/><text x="${X(o.best.x) + 12}" y="${Y(o.best.y) + (Y(ymin) - Y(o.best.y) > 26 ? 18 : -12)}" text-anchor="start" font-size="11" fill="${C.goodInk}" font-weight="600">${esc(o.best.label)}</text>`;
  if (o.marker) s += `<circle cx="${X(o.marker.x)}" cy="${Y(o.marker.y)}" r="6" fill="${C.ink}" stroke="${C.surface}" stroke-width="2.5"/>`;
  s += `<g class="hover" style="display:none"><line class="hx" y1="${M.t}" y2="${H - M.b}" stroke="${C.ink3}" stroke-width="1" stroke-dasharray="3 3"/><circle class="hc" r="5" fill="${o.color}" stroke="${C.surface}" stroke-width="2"/></g>`;
  s += `<rect class="hit" x="${M.l}" y="${M.t}" width="${W - M.l - M.r}" height="${H - M.t - M.b}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  const svg = el.querySelector("svg"), hov = svg.querySelector(".hover"), hx = svg.querySelector(".hx"), hc = svg.querySelector(".hc");
  const hit = svg.querySelector(".hit");
  const move = (e) => {
    const r = svg.getBoundingClientRect();
    const px = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
    const xv = xmin + ((px - M.l) / (W - M.l - M.r)) * (xmax - xmin);
    const i = nearestIdx(o.xs, xv);
    hov.style.display = "";
    hx.setAttribute("x1", X(o.xs[i])); hx.setAttribute("x2", X(o.xs[i]));
    hc.setAttribute("cx", X(o.xs[i])); hc.setAttribute("cy", Y(o.ys[i]));
    tip.show(r.left + X(o.xs[i]), r.top + Y(o.ys[i]), o.tipFmt(i));
  };
  hit.addEventListener("mousemove", move);
  hit.addEventListener("touchstart", move, { passive: true });
  hit.addEventListener("mouseleave", () => { hov.style.display = "none"; tip.hide(); });
}

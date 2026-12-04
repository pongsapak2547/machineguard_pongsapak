// หน้า "ตรวจเครื่องเดียว": ฟอร์มเซนเซอร์, มาตรวัดความเสี่ยง, ตัวชี้วัดต้นเหตุ, กราฟ What-if

function buildForm() {
  const presetCode = (p) => (p.code === "normal" ? "ok" : "");
  $("presets").innerHTML = S.info.presets.map((p, i) =>
    `<button class="preset" data-i="${i}" aria-pressed="false"><i class="${presetCode(p)}"></i>${esc(p.name)}</button>`).join("");
  document.querySelectorAll(".preset").forEach((b) => b.addEventListener("click", () => applyPreset(+b.dataset.i)));

  $("fields").innerHTML = Object.keys(FIELD_META).map((k) => { const f = S.info.fields[k];
    const m = FIELD_META[k];
    const lo = ((f.normal[0] - f.min) / (f.max - f.min)) * 100, hi = ((f.normal[1] - f.min) / (f.max - f.min)) * 100;
    return `<div class="field">
      <div class="field-top"><label for="n-${k}">${m.name}</label>
        <span class="num-input"><input type="number" id="n-${k}" min="${f.min}" max="${f.max}" step="${m.step}"><span>${m.unit}</span></span></div>
      <div class="slider"><div class="track"><div class="band" style="left:${lo}%;width:${hi - lo}%"></div></div>
        <input type="range" id="r-${k}" min="${f.min}" max="${f.max}" step="${m.step}" aria-label="${m.name}"></div>
      <div class="range-note">ช่วงที่พบบ่อย ${fmt(f.normal[0], m.dec)}–${fmt(f.normal[1], m.dec)} ${m.unit}</div>
      <div class="ood" id="ood-${k}" hidden>${ICON.alert}<span>ค่านี้อยู่นอกช่วงที่โมเดลเคยเห็น ผลทำนายอาจไม่น่าเชื่อถือ<small>ข้อมูลเทรนอยู่ในช่วง ${fmt(f.train[0], m.dec)}–${fmt(f.train[1], m.dec)} ${m.unit}</small></span></div>
    </div>`;
  }).join("");
  for (const k of Object.keys(FIELD_META)) {
    $(`r-${k}`).addEventListener("input", (e) => { $(`n-${k}`).value = e.target.value; changed(); });
    $(`n-${k}`).addEventListener("input", (e) => { $(`r-${k}`).value = e.target.value; changed(); });
  }
  document.querySelectorAll("#type-seg button").forEach((b) => b.addEventListener("click", () => { setType(b.dataset.v); changed(); }));
  $("gauge").innerHTML = gaugeSVG();
}

function setType(v) {
  S.type = v;
  document.querySelectorAll("#type-seg button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === v));
}

function applyPreset(i) { applyMachine(S.info.presets[i], i); }

function applyMachine(p, preset = null) {
  S.machine = p;
  S.preset = preset;
  setType(p.type);
  for (const k of Object.keys(FIELD_META)) { $(`r-${k}`).value = p[k]; $(`n-${k}`).value = p[k]; }
  document.querySelectorAll(".preset").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.i === preset));
  predict();
}

function changed() {
  S.preset = S.machine = null;
  document.querySelectorAll(".preset").forEach((b) => b.setAttribute("aria-pressed", "false"));
  clearTimeout(S.timer);
  S.timer = setTimeout(predict, 110);
}

function formBody() {
  const body = { type: S.type };
  for (const k of Object.keys(FIELD_META)) body[k] = $(`n-${k}`).value;
  return body;
}

function checkOOD() {
  for (const k of Object.keys(FIELD_META)) {
    const v = parseFloat($(`n-${k}`).value), [lo, hi] = S.info.fields[k].train;
    $(`ood-${k}`).hidden = !(Number.isFinite(v) && (v < lo || v > hi));
  }
}

async function predict() {
  checkOOD();
  const request = ++S.request;
  const { data, errors } = await api("/api/predict", postJSON(formBody()));
  if (request !== S.request) return; // มีค่าใหม่กว่าส่งไปแล้ว
  showErrors("form-errors", errors);
  if (errors) return;
  const level = levelOf(data.probability, data.threshold);
  animateGauge(data.probability, level);
  renderVerdict(data, level);
  renderIndicators(data.indicators, level);
  autoWhatif(data.indicators);
  loadWhatif();
  loadExplain();
}

const G = { cx: 150, cy: 150, r: 112, w: 22 };
function gpt(p, r = G.r) { const a = Math.PI * (1 - p); return [G.cx + r * Math.cos(a), G.cy - r * Math.sin(a)]; }
function garc(p0, p1, r = G.r) {
  p1 = Math.max(p1, p0 + 0.0005);
  const [x0, y0] = gpt(p0, r), [x1, y1] = gpt(p1, r);
  return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}
function gaugeSVG() {
  const t = S.thr;
  const [tx0, ty0] = gpt(t, G.r - G.w / 2 - 4), [tx1, ty1] = gpt(t, G.r + G.w / 2 + 4), [lx, ly] = gpt(t, G.r + G.w / 2 + 16);
  return `<svg class="gauge" viewBox="-36 0 372 190" role="img" aria-label="มาตรวัดความน่าจะเป็นที่เครื่องจะเสีย">
    <path d="${garc(0, 1)}" stroke="${C.track}" stroke-width="${G.w}" fill="none"/>
    <path d="${garc(t, 1)}" stroke="${C.critZone}" stroke-width="${G.w}" fill="none"/>
    <path id="g-val" d="${garc(0, 0)}" stroke="${C.good}" stroke-width="${G.w}" fill="none"/>
    <circle id="g-knob" r="9" fill="${C.surface}" stroke="${C.good}" stroke-width="3" cx="${gpt(0)[0]}" cy="${gpt(0)[1]}"/>
    <line x1="${tx0}" y1="${ty0}" x2="${tx1}" y2="${ty1}" stroke="${C.ink}" stroke-width="2.5"/>
    <text class="g-tick" x="${lx}" y="${ly}" text-anchor="${t < 0.45 ? "end" : t > 0.55 ? "start" : "middle"}">เกณฑ์ ${Math.round(t * 100)}%</text>
    <text id="g-num" class="g-num" x="${G.cx}" y="${G.cy - 18}" text-anchor="middle">–</text>
    <text class="g-cap" x="${G.cx}" y="${G.cy + 6}" text-anchor="middle">ความน่าจะเป็นที่จะเสีย</text>
    <text class="g-cap" x="${G.cx - G.r}" y="${G.cy + 30}" text-anchor="middle">0%</text>
    <text class="g-cap" x="${G.cx + G.r}" y="${G.cy + 30}" text-anchor="middle">100%</text>
  </svg>`;
}
function setGauge(p, level) {
  const col = LEVEL_COLOR[level];
  const v = $("g-val"), k = $("g-knob");
  v.setAttribute("d", garc(0, clamp(p, 0, 1)));
  v.setAttribute("stroke", col);
  const [x, y] = gpt(clamp(p, 0, 1));
  k.setAttribute("cx", x); k.setAttribute("cy", y); k.setAttribute("stroke", col);
  $("g-num").textContent = pct(p) + "%";
}
function animateGauge(to, level) {
  const from = S.gaugeP, t0 = performance.now(), dur = 520;
  S.gaugeP = to;
  cancelAnimationFrame(S.raf);
  const step = (now) => {
    const t = clamp((now - t0) / dur, 0, 1);
    setGauge(from + (to - from) * ease(t), level);
    if (t < 1) S.raf = requestAnimationFrame(step); else setGauge(to, level);
  };
  S.raf = requestAnimationFrame(step);
}

function renderVerdict(d, level) {
  const risks = d.indicators.filter((i) => i.status === "risk").map((i) => i.short);
  const thr = Math.round(d.threshold * 100);
  const n = priorityOf(d.probability, d.indicators.find((i) => i.key === "wear").value, d.threshold), plan = n === 2;
  $("status").className = `status ${PRIORITY[n].cls}`;
  $("status").innerHTML = `<b>${PRIORITY[n].code}</b>${PRIORITY[n].action}`;
  $("verdict-title").textContent = level === "alert" ? "ควรส่งช่างเข้าตรวจเครื่องนี้" : plan ? "เดินเครื่องต่อได้ แต่ควรวางแผนเปลี่ยนเครื่องมือ" : level === "watch" ? "ใกล้เกณฑ์แจ้งเตือน ควรเฝ้าระวัง" : "เดินเครื่องต่อได้ตามปกติ";
  let text;
  if (level === "alert") text = `ความน่าจะเป็น ${pct(d.probability)}% สูงกว่าเกณฑ์แจ้งเตือน ${thr}%` + (risks.length ? ` ต้นเหตุ: ${risks.join(", ")}` : " ไม่มีตัวชี้วัดใดเกินเกณฑ์ชัดเจน แต่โมเดลเห็นรูปแบบที่คล้ายเครื่องที่เคยเสีย");
  else if (level === "watch") text = `ความน่าจะเป็น ${pct(d.probability)}% ยังต่ำกว่าเกณฑ์ ${thr}% แต่ห่างไม่ถึง 10%`;
  else text = `ความน่าจะเป็น ${pct(d.probability)}% ต่ำกว่าเกณฑ์แจ้งเตือน ${thr}%`;
  const others = d.indicators.filter((i) => i.status !== "ok" && !(plan && i.key === "wear")).map((i) => i.short);
  if (level !== "alert" && others.length) text += ` · ควรจับตา: ${others.join(", ")}`;
  if (plan) text += ` · เครื่องมือสึกตั้งแต่ ${S.info.wear_rule.limit} นาที อาจแตกหักแบบสุ่มซึ่งโมเดลทำนายได้ยาก ควรเปลี่ยนตอนหยุดเครื่องตามแผน`;
  $("verdict-text").textContent = text;
  const facts = [];
  if (S.machine) {
    const p = S.machine;
    const right = (p.actual === 1) === d.alert;
    facts.push(`<span class="fact">เครื่อง <b>${esc(p.id)}</b>` + (p.actual === null ? "" : ` · ผลจริง <b>${p.actual ? "เสีย" : "ไม่เสีย"}</b> · โมเดล<b>${right ? "ทายถูก" : "ทายพลาด"}</b>`) + "</span>");
  } else facts.push(`<span class="fact">ค่าที่ปรับเอง</span>`);
  facts.push(`<span class="fact">ทำนายใน <b>${d.latency_ms} ms</b></span>`);
  $("facts").innerHTML = facts.join("");
}

function renderIndicators(list, level) {
  const LABEL = { ok: ICON.ok + "ปกติ", watch: ICON.alert + "เฝ้าระวัง", risk: ICON.alert + "เสี่ยง" };
  $("indicators").innerHTML = list.map((d) => {
    const [a, b] = d.scale, span = b - a;
    const pos = (v) => clamp(((v - a) / span) * 100, 0, 100);
    const s0 = pos(d.safe[0]), s1 = pos(d.safe[1]);
    const zones = (d.watch_band || []).map(([z0, z1]) => `<div class="wz" style="left:${pos(z0)}%;width:${pos(z1) - pos(z0)}%"></div>`).join("");
    const isMain = d.main && (d.status === "risk" || level !== "ok");
    const mainTag = isMain ? `<span class="pill main ${d.status === "watch" ? "watch-main" : ""}">ต้นเหตุหลัก</span>` : "";
    return `<div class="ind ${d.status} ${isMain ? "main" : ""}">
      <div class="ind-head"><span class="ind-name">${esc(d.name)}</span>
        <span class="ind-tags">${isMain ? mainTag : `<span class="pill ${d.status}">${LABEL[d.status]}</span>`}</span></div>
      <div class="ind-val">${esc(d.display)}</div>
      <div class="ind-bar"><div class="safe" style="left:${s0}%;width:${s1 - s0}%"></div>${zones}<div class="mark" style="left:${pos(d.value)}%"></div></div>
      <div class="ind-note">${esc(d.note)}</div>
    </div>`;
  }).join("");
}

const FACTOR = {
  "Air temperature [K]": ["อุณหภูมิอากาศ", "K", 1], "Process temperature [K]": ["อุณหภูมิกระบวนการ", "K", 1],
  "Rotational speed [rpm]": ["รอบหมุน", "rpm", 0], "Torque [Nm]": ["แรงบิด", "Nm", 1], "Tool wear [min]": ["การสึกของเครื่องมือ", "นาที", 0],
  "Temp diff [K]": ["ผลต่างอุณหภูมิ", "K", 1], "Power [W]": ["กำลังเครื่อง", "W", 0], "Strain [min*Nm]": ["แรงกระทำต่อเครื่องมือ", "min·Nm", 0],
  strain_ratio: ["แรงกระทำเทียบเพดานเกรด", "เท่า", 2], power_out: ["กำลังนอกช่วงปลอดภัย"], heat_risk: ["เข้าเงื่อนไขร้อนสะสม"], wear_200: ["สึกตั้งแต่ 200 นาที"],
};
const factorName = (f) => (f.feature === "Type" ? "เกรดสินค้า" : FACTOR[f.feature][0]);

async function loadExplain() {
  const request = ++S.explainRequest;
  const { data, errors } = await api("/api/explain", postJSON(formBody()));
  if (!errors && request === S.explainRequest) renderExplain(data);
}

function renderExplain(d) {
  const top = Math.max(...d.factors.map((f) => Math.abs(f.shap)));
  const up = d.factors.find((f) => f.shap > 0), down = d.factors.find((f) => f.shap < 0);
  const say = (f, what) => `<b>${factorName(f)}</b> ${what}มากที่สุด (${f.shap > 0 ? "+" : "−"}${fmt(Math.abs(f.shap), 2)})`;
  $("shap-text").innerHTML = [up && say(up, "ดันความเสี่ยงขึ้น"), down && say(down, "ช่วยลดความเสี่ยง")].filter(Boolean).join(" · ");
  $("shap").innerHTML = d.factors.map((f) => {
    const [, unit, dec] = FACTOR[f.feature] || [], w = Math.abs(f.shap) / top * 50, rise = f.shap > 0;
    const value = f.feature === "Type" ? esc(f.value) : unit ? `${fmt(f.value, dec)} ${unit}` : f.value ? "ใช่" : "ไม่ใช่";
    return `<li><span class="name">${factorName(f)}<small>${value}</small></span>
      <span class="bar"><i class="${rise ? "up" : "down"}" style="width:${w}%;${rise ? "left" : "right"}:50%"></i></span>
      <span class="val">${rise ? "+" : "−"}${fmt(Math.abs(f.shap), 2)}</span></li>`;
  }).join("");
}

function setWhatVar(v) {
  S.whatVar = v;
  document.querySelectorAll("#whatif-seg button").forEach((x) => x.setAttribute("aria-pressed", x.dataset.v === v));
}

function autoWhatif(list) {
  const main = list.find((i) => i.main);
  const cause = main ? main.key : null;
  if (cause && cause !== S.lastCause) {
    setWhatVar(main.whatif);
    $("whatif-auto").textContent = `เลือกให้อัตโนมัติตามต้นเหตุ: ${main.short} → ${FIELD_META[main.whatif].short}`;
  }
  if (!cause) $("whatif-auto").textContent = "";
  S.lastCause = cause;
}

function buildWhatifSeg() {
  $("whatif-seg").innerHTML = WHATIF_ORDER.map((k) => `<button type="button" data-v="${k}" aria-pressed="${k === S.whatVar}">${FIELD_META[k].short}</button>`).join("");
  document.querySelectorAll("#whatif-seg button").forEach((b) => b.addEventListener("click", () => {
    setWhatVar(b.dataset.v);
    $("whatif-auto").textContent = "";
    loadWhatif();
  }));
}

async function loadWhatif() {
  const request = ++S.whatifRequest;
  const { data, errors } = await api("/api/whatif", postJSON({ ...formBody(), variable: S.whatVar }));
  if (errors || request !== S.whatifRequest) return;
  S.whatif = data;
  drawWhatif();
}

function drawWhatif() {
  const d = S.whatif;
  if (!d || $("panel-single").hidden) return;
  const m = FIELD_META[d.variable];
  const pts = d.x.map((x, i) => [x, d.p[i]]).filter(([x]) => x !== d.current);
  pts.push([d.current, S.gaugeP]);
  pts.sort((a, b) => a[0] - b[0]);
  const xs = pts.map((q) => q[0]), ps = pts.map((q) => q[1]);
  lineChart($("whatif"), {
    xs, ys: ps, ymin: 0, ymax: 1, height: 250,
    color: C.crit, threshold: d.threshold, noArea: true, safeBelow: true, outside: S.info.fields[d.variable].train,
    marker: { x: d.current, y: S.gaugeP },
    xFmt: (v) => fmt(v, 0), yFmt: (v) => Math.round(v * 100) + "%",
    xLabel: `${m.name} (${m.unit})`,
    tipFmt: (i) => `<b>${m.name} ${fmt(xs[i], m.dec)} ${m.unit}</b><br>ความน่าจะเป็นที่จะเสีย ${pct(ps[i])}%<br><span class="m">${ps[i] >= d.threshold ? "เกินเกณฑ์ → แจ้งเตือน" : "ต่ำกว่าเกณฑ์"}</span>`,
  });
}

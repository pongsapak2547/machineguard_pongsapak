// หน้า "ตรวจทั้งไลน์การผลิต": โหลดหรืออัปโหลด CSV, เกณฑ์แจ้งเตือน, กราฟต้นทุน, แผนที่ความเสี่ยง, ตาราง

function setupBatch() {
  $("thr").value = S.thr;
  $("thr-val").textContent = S.thr.toFixed(2);
  $("thr").addEventListener("input", (e) => { S.thr = +e.target.value; $("thr-val").textContent = S.thr.toFixed(2); renderBatch(); });
  $("thr-reset").addEventListener("click", () => { S.thr = S.info.threshold; $("thr").value = S.thr; $("thr-val").textContent = S.thr.toFixed(2); renderBatch(); });
  $("level-seg").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setLevel(+b.dataset.v); });
  $("levels").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setLevel(+b.dataset.v === S.level ? 0 : +b.dataset.v); });
  $("tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-i]"); if (tr) { openTab("single"); applyMachine(S.rows[+tr.dataset.i]); } });
  $("search").addEventListener("input", renderTable);
  $("load-sample").addEventListener("click", loadSample);
  $("upload").addEventListener("change", upload);
  $("download").addEventListener("click", download);
}

async function loadSample() {
  $("load-sample").disabled = true;
  const { data, errors } = await api("/api/sample");
  $("load-sample").disabled = false;
  showErrors("batch-errors", errors);
  if (data) setBatch(data);
}

async function upload(e) {
  const f = e.target.files[0];
  if (!f) return;
  const limit = S.info.max_upload_mb;
  if (f.size > limit * 1024 * 1024) {
    e.target.value = "";
    showErrors("batch-errors", [`ไฟล์ใหญ่เกิน ${limit} MB กรุณาแบ่งไฟล์ให้เล็กลง`]);
    return;
  }
  const fd = new FormData();
  fd.append("file", f);
  const { data, errors } = await api("/api/batch", { method: "POST", body: fd });
  e.target.value = "";
  showErrors("batch-errors", errors);
  if (data) setBatch(data);
}

function setBatch(data) {
  S.rows = data.rows.slice().sort((a, b) => b.probability - a.probability);
  S.hasLabel = S.rows.length > 0 && S.rows[0].actual !== null;
  $("source").innerHTML = `ข้อมูล: <b>${esc(data.source)}</b> · ${fmt(S.rows.length)} เครื่อง` + (S.hasLabel ? ` · เสียจริง ${fmt(S.rows.filter((r) => r.actual === 1).length)} เครื่อง` : "") + (data.skipped ? ` · ข้ามแถวที่ข้อมูลไม่ครบหรือค่าผิดช่วง ${fmt(data.skipped)} แถว` : "");
  $("download").disabled = false;
  const ts = []; for (let t = 0.01; t <= 0.9901; t += 0.01) ts.push(+t.toFixed(2));
  const pos = S.rows.filter((r) => r.actual === 1).length;
  S.curve = ts.map((t) => {
    const al = S.rows.filter((r) => r.probability >= t);
    const tp = S.hasLabel ? al.filter((r) => r.actual === 1).length : 0;
    return { t, alerts: al.length, tp, fp: al.length - tp, fn: pos - tp, cost: (pos - tp) * S.info.cost.missed_failure + (al.length - tp) * S.info.cost.false_alarm };
  });
  renderBatch();
}

const rowLevel = (r) => priorityOf(r.probability, r.tool_wear, S.thr);

// P1 เรียงตามความน่าจะเป็น, P2 เรียงตามการสึก, P3 เรียงตามความน่าจะเป็น
function rankRows() {
  S.rows.forEach((r) => { r.level = rowLevel(r); });
  S.rows.sort((a, b) => a.level - b.level || (a.level === 2 ? b.tool_wear - a.tool_wear : 0) || b.probability - a.probability);
}

function reasonOf(r) {
  const thr = Math.round(S.thr * 100), over = r.over_limit.map((k) => LIMIT_NAME[k]);
  if (r.level === 1) return `ถึงเกณฑ์ ${thr}%` + (over.length ? ` · ${over.join(", ")}` : "");
  if (r.level === 2) return `สึกถึง ${S.info.wear_rule.limit} นาที แต่เสี่ยงไม่ถึง ${thr}%`;
  return levelOf(r.probability, S.thr) === "watch" ? `ใกล้เกณฑ์ ${thr}% ควรจับตา` : "ไม่เข้าเกณฑ์ P1 และ P2";
}

function setLevel(v) {
  S.level = v;
  document.querySelectorAll("#level-seg button, #levels button").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.v === v));
  renderTable();
}

function renderLevels() {
  const thr = Math.round(S.thr * 100), w = S.info.wear_rule;
  const rule = { 1: `ความน่าจะเป็นตั้งแต่ ${thr}%`, 2: `ไม่ถึง ${thr}% แต่สึกตั้งแต่ ${w.limit} นาที`, 3: "ไม่เข้าเกณฑ์ทั้งสองข้อ" };
  $("levels").innerHTML = [1, 2, 3].map((n) => {
    const list = S.rows.filter((r) => r.level === n), failed = list.filter((r) => r.actual === 1).length, p = PRIORITY[n];
    return `<button type="button" class="level ${p.cls}" data-v="${n}" aria-pressed="${S.level === n}"><span class="code">${p.code}</span>
      <span><b>${p.action}</b><small>${rule[n]}</small></span>
      <span class="n">${fmt(list.length)}<small>${S.hasLabel ? `เสียจริง ${fmt(failed)}` : "เครื่อง"}</small></span></button>`;
  }).join("");
  $("level-why").innerHTML = `<b>เกณฑ์มาจากไหน:</b> ${Math.round(S.info.threshold * 100)}% คือเกณฑ์ที่ต้นทุนรวม ${S.info.cost.missed_failure}:${S.info.cost.false_alarm} ต่ำสุดจาก out-of-fold ของ train + Validation`
    + ` · ${w.limit} นาที เพราะเครื่องที่เสียจากเครื่องมือสึกในชุดเทรนและ Validation อยู่ในช่วงนี้ ${w.wear_failures_covered} จาก ${w.wear_failures} เครื่อง`
    + ` แต่คิดเป็นแค่ ${(w.wear_failures_covered / w.machines * 100).toFixed(1)}% ของเครื่องที่สึกเท่านี้ จึงให้วางแผนเปลี่ยนแทนการหยุดเครื่องทันที · P2 เป็นกฎเสริมนอกโมเดล ไม่นับในการแจ้งเตือนและต้นทุนด้านบน`;
}

function batchCounts(t) {
  const alerts = S.rows.filter((r) => r.probability >= t);
  const pos = S.rows.filter((r) => r.actual === 1).length;
  const tp = alerts.filter((r) => r.actual === 1).length;
  return { alerts: alerts.length, pos, tp, fp: alerts.length - tp, fn: pos - tp };
}

function renderBatch() {
  if (!S.rows.length) return;
  const c = batchCounts(S.thr), cost = S.info.cost;
  const stats = [
    { k: "เครื่องทั้งหมด", v: fmt(S.rows.length), d: "ในชุดข้อมูลนี้" },
    { k: "แจ้งเตือน (ส่งช่างตรวจ)", v: fmt(c.alerts), d: `${(c.alerts / S.rows.length * 100).toFixed(1)}% ของเครื่องทั้งหมด`, cls: "crit", dot: C.crit },
  ];
  if (S.hasLabel) {
    const total = c.fn * cost.missed_failure + c.fp * cost.false_alarm, noSys = c.pos * cost.missed_failure;
    stats.push(
      { k: "จับเครื่องเสียได้", v: `${c.tp}/${c.pos}`, d: c.pos ? `Recall ${(c.tp / c.pos * 100).toFixed(0)}%` : "", cls: "good", dot: C.good },
      { k: "แจ้งเตือนผิด", v: fmt(c.fp), d: c.alerts ? `Precision ${(c.tp / c.alerts * 100).toFixed(0)}%` : "ไม่มีการแจ้งเตือน" },
      { k: "พลาดเครื่องเสีย", v: fmt(c.fn), d: "เครื่องพังโดยไม่มีการเตือน" },
      { k: "ต้นทุนรวม", v: fmt(total), d: noSys ? `ไม่มีระบบ ${fmt(noSys)} · ลด ${((1 - total / noSys) * 100).toFixed(0)}%` : "", cls: "accent" },
    );
  }
  $("stats").innerHTML = stats.map((s) => `<div class="stat ${s.cls || ""}"><div class="k">${s.dot ? `<i style="background:${s.dot}"></i>` : ""}${s.k}</div><div class="v">${s.v}</div><div class="d">${s.d || "&nbsp;"}</div></div>`).join("");
  rankRows();
  renderLevels();
  drawCurve();
  drawScatter();
  renderTable();
}

function drawCurve() {
  if (!S.curve || $("panel-batch").hidden) return;
  const ys = S.curve.map((r) => (S.hasLabel ? r.cost : r.alerts)), xs = S.curve.map((r) => r.t);
  const iCur = nearestIdx(xs, S.thr);
  let best = null;
  if (S.hasLabel) {
    const mn = Math.min(...ys);
    let bi = 0; ys.forEach((v, i) => { if (v === mn) bi = i; });
    best = { x: xs[bi], y: ys[bi], label: `ต่ำสุด ${fmt(mn)} @ ${xs[bi].toFixed(2)}` };
  }
  $("curve-title").textContent = S.hasLabel ? "ต้นทุนรวมเทียบเกณฑ์แจ้งเตือน" : "จำนวนเครื่องที่ต้องส่งช่างเทียบเกณฑ์";
  $("curve-hint").textContent = S.hasLabel ? `ต้นทุน = ${S.info.cost.missed_failure} × พลาดเครื่องเสีย + ${S.info.cost.false_alarm} × แจ้งเตือนผิด · เลื่อนเกณฑ์ด้านบนเพื่อดูผล` : "ไฟล์นี้ไม่มีผลจริง จึงแสดงจำนวนการแจ้งเตือนแทน";
  lineChart($("curve"), {
    xs, ys, xmin: 0, xmax: 1, ymin: 0, height: 260, xTicks: [0, 0.2, 0.4, 0.6, 0.8, 1], color: C.slate,
    vline: S.thr, marker: { x: xs[iCur], y: ys[iCur] }, best,
    xFmt: (v) => v.toFixed(1), yFmt: (v) => fmt(v), xLabel: "เกณฑ์แจ้งเตือน (threshold)",
    tipFmt: (i) => { const r = S.curve[i]; return `<b>เกณฑ์ ${r.t.toFixed(2)}</b><br>แจ้งเตือน ${fmt(r.alerts)} เครื่อง` + (S.hasLabel ? `<br>จับได้ ${r.tp} · พลาด ${r.fn} · แจ้งผิด ${r.fp}<br><b>ต้นทุน ${fmt(r.cost)}</b>` : ""); },
  });
  $("curve-legend").innerHTML = `<span><i class="line" style="border-color:${C.slate}"></i>${S.hasLabel ? "ต้นทุนรวม" : "จำนวนแจ้งเตือน"}</span><span><i style="background:${C.ink}"></i>เกณฑ์ปัจจุบัน</span>` + (S.hasLabel ? `<span><i style="background:${C.good}"></i>ต้นทุนต่ำสุด</span>` : "");
}

function drawScatter() {
  const el = $("scatter");
  if (!S.rows.length || $("panel-batch").hidden) return;
  const W = Math.max(el.clientWidth, 280), H = 260, M = { l: 46, r: 14, t: 12, b: 40 };
  const xmin = 1100, xmax = 2900, ymin = 0, ymax = 80;
  const X = (v) => M.l + ((clamp(v, xmin, xmax) - xmin) / (xmax - xmin)) * (W - M.l - M.r);
  const Y = (v) => H - M.b - ((clamp(v, ymin, ymax) - ymin) / (ymax - ymin)) * (H - M.t - M.b);
  const powerCurve = (P) => { const pts = []; for (let rpm = xmin; rpm <= xmax; rpm += 20) { const tq = P * 60 / (2 * Math.PI * rpm); if (tq <= ymax) pts.push(`${pts.length ? "L" : "M"}${X(rpm).toFixed(1)} ${Y(tq).toFixed(1)}`); } return pts.join(""); };
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><g class="axis">`;
  s += niceTicks(ymin, ymax, 4).map((v) => `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("");
  s += niceTicks(xmin, xmax, Math.max(3, Math.floor(W / 110))).map((v) => `<text x="${X(v)}" y="${H - M.b + 18}" text-anchor="middle">${fmt(v)}</text>`).join("") + "</g>";
  s += `<text class="axis-title" x="${(M.l + W - M.r) / 2}" y="${H - 4}" text-anchor="middle">รอบหมุน (rpm)</text>`;
  s += `<text class="axis-title" transform="translate(12 ${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle">แรงบิด (Nm)</text>`;
  for (const P of [3500, 9000]) s += `<path d="${powerCurve(P)}" fill="none" stroke="${C.ink3}" stroke-width="1.2" stroke-dasharray="4 4"/>`;
  s += `<text x="${X(2850)}" y="${Y(3500 * 60 / (2 * Math.PI * 2850)) - 6}" text-anchor="end" font-size="10.5" fill="${C.ink3}">3,500 W</text>`;
  s += `<text x="${X(2300)}" y="${Y(9000 * 60 / (2 * Math.PI * 2300)) - 6}" text-anchor="middle" font-size="10.5" fill="${C.ink3}">9,000 W</text>`;
  const normal = S.rows.filter((r) => levelOf(r.probability, S.thr) === "ok"), watch = S.rows.filter((r) => levelOf(r.probability, S.thr) === "watch"), alerts = S.rows.filter((r) => r.probability >= S.thr);
  s += normal.map((r) => `<circle cx="${X(r.rpm).toFixed(1)}" cy="${Y(r.torque).toFixed(1)}" r="2.4" fill="${C.muted}" opacity=".5"/>`).join("");
  s += watch.map((r) => `<circle cx="${X(r.rpm).toFixed(1)}" cy="${Y(r.torque).toFixed(1)}" r="3.6" fill="${C.watch}" stroke="${C.surface}" stroke-width="1"/>`).join("");
  s += alerts.map((r) => `<circle cx="${X(r.rpm).toFixed(1)}" cy="${Y(r.torque).toFixed(1)}" r="4" fill="${C.crit}" stroke="${C.surface}" stroke-width="1.2"/>`).join("");
  if (S.hasLabel) s += S.rows.filter((r) => r.actual === 1).map((r) => `<circle cx="${X(r.rpm).toFixed(1)}" cy="${Y(r.torque).toFixed(1)}" r="6.5" fill="none" stroke="${C.ink}" stroke-width="1.4"/>`).join("");
  s += `<circle class="hl" r="8" fill="none" stroke="${C.ink}" stroke-width="2.5" style="display:none"/><rect class="hit" x="${M.l}" y="${M.t}" width="${W - M.l - M.r}" height="${H - M.t - M.b}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  const svg = el.querySelector("svg"), hl = svg.querySelector(".hl"), hit = svg.querySelector(".hit");
  const pts = S.rows.map((r) => [X(r.rpm), Y(r.torque), r]);
  hit.addEventListener("mousemove", (e) => {
    const b = svg.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    let best = null, bd = 144;
    for (const p of pts) { const d = (p[0] - mx) ** 2 + (p[1] - my) ** 2; if (d < bd || (d === bd && best && p[2].probability > best[2].probability)) { bd = d; best = p; } }
    if (!best) { hl.style.display = "none"; tip.hide(); return; }
    const r = best[2];
    hl.style.display = ""; hl.setAttribute("cx", best[0]); hl.setAttribute("cy", best[1]);
    tip.show(b.left + best[0], b.top + best[1], `<b>${esc(r.id)}</b> · เกรด ${r.type}<br>${fmt(r.rpm)} rpm · ${fmt(r.torque, 1)} Nm · สึก ${fmt(r.tool_wear)} นาที<br>ความน่าจะเป็น <b>${pct(r.probability)}%</b>` + (r.actual !== null ? `<br><span class="m">ผลจริง: ${r.actual ? "เสีย" : "ไม่เสีย"}</span>` : ""));
  });
  hit.addEventListener("mouseleave", () => { hl.style.display = "none"; tip.hide(); });
  $("scatter-legend").innerHTML = `<span><i style="background:${C.crit}"></i>เสี่ยง (แจ้งเตือน)</span><span><i style="background:${C.watch}"></i>เฝ้าระวัง</span><span><i style="background:${C.muted}"></i>ปกติ</span>` + (S.hasLabel ? `<span><i class="ring"></i>เสียจริง</span>` : "");
}

function renderTable() {
  if (!S.rows.length) return;
  const q = $("search").value.trim().toLowerCase();
  let list = S.level ? S.rows.filter((r) => r.level === S.level) : S.rows;
  if (q) list = list.filter((r) => r.id.toLowerCase().includes(q));
  const shown = list.slice(0, 200);
  document.querySelectorAll(".col-actual").forEach((e) => (e.hidden = !S.hasLabel));
  $("tbody").innerHTML = shown.length ? shown.map((r) => {
    const lv = levelOf(r.probability, S.thr), a = lv === "alert", i = S.rows.indexOf(r), p = PRIORITY[r.level];
    let truth = "";
    if (S.hasLabel) truth = r.actual ? (a ? `<span class="truth fail">เสีย</span>` : `<span class="truth miss">เสีย (พลาด)</span>`) : `<span class="truth">ไม่เสีย</span>`;
    return `<tr data-i="${i}"><td>${i + 1}</td><td class="id"><button type="button" class="link" title="ดูว่าทำไมเครื่องนี้ถึงเสี่ยง">${esc(r.id)}</button></td><td>${esc(r.type)}</td>
      <td>${fmt(r.rpm)}</td><td>${fmt(r.torque, 1)}</td><td>${fmt(r.tool_wear)}</td>
      <td><span class="pbar">${pct(r.probability)}%<i><b class="${lv}" style="width:${Math.max(r.probability * 100, 1)}%"></b></i></span></td>
      <td><span class="tag ${p.cls}"><b>${p.code}</b>${p.action}</span></td>
      <td class="reason">${reasonOf(r)}</td>
      ${S.hasLabel ? `<td>${truth}</td>` : ""}</tr>`;
  }).join("") : `<tr><td colspan="10" class="empty">ไม่พบเครื่องตามเงื่อนไข</td></tr>`;
  $("table-note").textContent = `แสดง ${fmt(shown.length)} จาก ${fmt(list.length)} แถว เรียงตามความเร่งด่วน P1 → P3 · คลิกแถวเพื่อดูเหตุผลจากโมเดล (SHAP)`;
}

function download() {
  const head = ["id", "type", "air_temp_K", "process_temp_K", "rpm", "torque_Nm", "tool_wear_min", "failure_probability", "alert", "priority", "actual"];
  const lines = S.rows.map((r) => [r.id, r.type, r.air_temp, r.process_temp, r.rpm, r.torque, r.tool_wear, r.probability, r.probability >= S.thr ? 1 : 0, PRIORITY[r.level].code, r.actual ?? ""].join(","));
  const blob = new Blob(["﻿" + [head.join(","), ...lines].join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "xenu_predictions.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

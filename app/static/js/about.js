// หน้า "เกี่ยวกับโมเดล": ผลการจูน, ชุดผสม, learning curve, confusion matrix, error analysis

function renderAbout() {
  const c = S.info.config, info = S.info, sum = info.summary;
  const nIn = info.features.length;
  const layers = [`<div class="layer in"><b>Input · ${nIn}</b><span>เซนเซอร์ 5 + Type 3${c.engineered ? " + Engineered 3" : ""}${c.rules ? " + กลไกการเสีย 4" : ""}</span></div>`];
  c.hidden.forEach((h) => layers.push(`<div class="layer hid"><b>Dense ${h}</b><span>ReLU${c.batch_norm ? " · BatchNorm" : ""}${c.dropout ? ` · Dropout ${c.dropout}` : ""}</span></div>`));
  layers.push(`<div class="layer out"><b>Dense 1</b><span>Sigmoid → P(เสีย)</span></div>`);
  layers.push(`<div class="layer dec"><b>≥ ${Math.round(info.threshold * 100)}%</b><span>แจ้งเตือน ส่งช่างตรวจ</span></div>`);
  $("arch").innerHTML = layers.join(`<div class="arrow">${ICON.arrow}</div>`);
  $("arch-params").textContent = "PyTorch";
  const OPT = { adam: "Adam", sgd: "SGD", sgd_momentum: "SGD+Momentum", rmsprop: "RMSprop" };
  $("spec-chips").innerHTML = [
    `MLP ${c.hidden.join("-")}`, `${info.params.toLocaleString()} parameters`,
    `${OPT[c.optimizer] || c.optimizer} lr ${c.lr}`, `Batch ${c.batch_size}`,
    c.early_stopping ? "Early Stopping" : "", `${info.features.length} features`,
  ].filter(Boolean).map((x) => `<span>${esc(x)}</span>`).join("");
  const hp = [
    ["Optimizer", OPT[c.optimizer] || c.optimizer], ["Learning rate", c.lr + (c.scheduler !== "none" ? ` (${c.scheduler})` : " (คงที่)")],
    ["Batch size", c.batch_size], ["Epochs สูงสุด", c.epochs],
    ["Early Stopping", c.early_stopping ? `patience ${c.early_stopping}` : "ไม่ใช้"], ["Loss", "Binary Cross-Entropy"],
    ["Regularization", [c.dropout ? `Dropout ${c.dropout}` : "", c.weight_decay ? `L2 ${c.weight_decay}` : "", c.batch_norm ? "BatchNorm" : ""].filter(Boolean).join(", ") || "ไม่ใช้ Dropout / L2"],
    ["Threshold", `${info.threshold} (จาก out-of-fold ของ train + validation)`],
  ];
  $("hp").innerHTML = hp.map(([k, v]) => `<div><span>${k}</span><b>${esc(v)}</b></div>`).join("");

  if (!sum) { ["journey-card", "tuning-card"].forEach((id) => ($(id).hidden = true)); }
  else {
    $("journey").innerHTML = sum.journey.map((j, i) => `<div class="jrow ${i === sum.journey.length - 1 ? "final" : ""}"><span class="jl">${esc(j.label)}</span><div class="jbar"><b data-w="${j.pr_auc * 100}" style="width:0"></b></div><span class="jv">${j.pr_auc.toFixed(3)}</span></div>`).join("");
    $("tuning-base").textContent = `Baseline PR-AUC ${sum.baseline_pr_auc.toFixed(3)}`;
    $("tuning").innerHTML = sum.tuning.map((t) => `<tr class="${t.best_pr_auc > sum.baseline_pr_auc + 0.02 ? "best" : ""}"><td>${esc(t.topic)}</td><td style="color:var(--ink-2)">${t.tried.map(esc).join(" · ")}</td><td>${esc(t.best)}</td><td class="r">${t.best_pr_auc.toFixed(3)} <span style="color:${t.best_pr_auc >= sum.baseline_pr_auc ? C.goodInk : C.critInk};font-weight:600">${t.best_pr_auc >= sum.baseline_pr_auc ? "+" : ""}${(t.best_pr_auc - sum.baseline_pr_auc).toFixed(3)}</span></td></tr>`).join("");
  }
  const t = info.test_metrics, cost = info.cost;
  const rows = sum?.test ? [["ไม่ใช้ระบบ (ไม่แจ้งเตือนเลย)", sum.test.never], ["Baseline (ตั้งค่าตาม Week 12, เทรนใหม่)", sum.test.baseline], ["MLP ตัวแรก (64-32, 11 features)", sum.test.mlp11], ["โมเดลสุดท้าย (เกณฑ์ 0.5)", sum.test.final_default], ["โมเดลสุดท้าย (เกณฑ์จากต้นทุน)", sum.test.final]] : [["Final model", t]];
  const pos = t.tp + t.fn;
  $("test-hint").textContent = `${fmt(info.data.test)} เครื่อง เสียจริง ${pos} เครื่อง · ต้นทุน = ${cost.missed_failure} × พลาด + ${cost.false_alarm} × แจ้งผิด`;
  $("test-table").innerHTML = rows.map(([name, m], i) => {
    const cst = m.cost ?? (m.fn * cost.missed_failure + m.fp * cost.false_alarm);
    return `<tr class="${i === rows.length - 1 ? "best" : ""}"><td>${name}</td><td class="r">${i === 0 && rows.length > 1 ? "–" : m.threshold}</td><td class="r">${m.tp}/${m.tp + m.fn}</td><td class="r">${m.recall.toFixed(3)}</td><td class="r">${m.tp + m.fp ? m.precision.toFixed(3) : "–"}</td><td class="r">${m.f1.toFixed(3)}</td><td class="r">${m.pr_auc.toFixed(3)}</td><td class="r">${m.fp}</td><td class="r">${fmt(cst)}</td></tr>`;
  }).join("");
}

function renderEnsemble() {
  const E = S.info.summary && S.info.summary.ensemble;
  if (!E) return;
  $("ens-card").hidden = false;
  const cv = E.cross_validation, t = E.test, d = (v) => fmt(v, Number.isInteger(v) ? 0 : 1);
  const many = `${E.members} ตัวเฉลี่ยกัน`;
  const row = (where, name, m, cls = "") => `<tr class="${cls}"><td>${where}</td><td>${name}</td><td class="r">${m.pr_auc.toFixed(3)}</td><td class="r">${d(m.fn)}</td><td class="r">${d(m.fp)}</td><td class="r">${d(m.cost)}</td></tr>`;
  $("ens-hint").textContent = `ทดลองกับ MLP ตัวแรก (64-32, 11 features) ตั้งค่าเหมือนกันทุกอย่าง ต่างกันที่ seed · เฉลี่ยความน่าจะเป็นก่อนตัดสินด้วยเกณฑ์เดียว`;
  const cvName = `5-Fold ซ้ำ ${cv.passes} รอบ (${fmt(cv.machines)} เครื่อง)`, testName = `ชุดทดสอบ (${fmt(S.info.data.test)} เครื่อง)`;
  $("ens-table").innerHTML = row(cvName, "ตัวเดียว", cv.single) + row(cvName, many, cv.ensemble)
    + row(testName, "ตัวเดียว", t.single) + row(testName, many, t.ensemble);
  $("ens-summary").innerHTML = `การตรวจสอบไขว้ได้ต้นทุนลดลงจาก ${d(cv.single.cost)} เหลือ ${d(cv.ensemble.cost)} แต่บนชุดทดสอบต้นทุนเป็น ${d(t.ensemble.cost)} เทียบกับ ${d(t.single.cost)} ของตัวเดียว เพราะแจ้งเตือนผิด ${t.ensemble.fp} ครั้งเทียบกับ ${t.single.fp} ครั้ง แม้จับเครื่องเสียได้ ${t.ensemble.tp} เทียบกับ ${t.single.tp} เครื่อง <b>กลุ่มจึงใช้ MLP ตัวเดียวต่อ แล้วหันไปเพิ่ม feature แทน</b> · การตัดสินใจนี้ทำหลังเห็นผลชุดทดสอบของทั้งสองแบบ และชุดทดสอบมีเครื่องเสียเพียง ${t.single.tp + t.single.fn} เครื่อง จึงยังสรุปไม่ได้ว่าแบบไหนดีกว่าในระยะยาว`;
}

function renderFeatures() {
  const F = S.info.analysis && S.info.analysis.features;
  if (!F) return;
  $("feat-card").hidden = false;
  const f1 = (v) => fmt(v, 1), n = F.steps.length;
  $("feat-hint").textContent = `Stratified 5-Fold ซ้ำ ${F.passes} รอบ บน train + validation ${fmt(F.machines)} เครื่อง (เสียจริง ${F.failures}) · ค่าเฉลี่ยต่อรอบของโมเดลเดี่ยว 5 seeds · ไม่ใช้ชุดทดสอบ`;
  $("feat-table").innerHTML = F.steps.map((r, i) => `<tr class="${i === n - 1 ? "best" : ""}"><td>${esc(r.label)}</td><td class="r">${r.pr_auc.toFixed(3)}</td><td class="r">${f1(r.fn)}</td><td class="r">${f1(r.fp)}</td><td class="r">${f1(r.cost)}</td></tr>`).join("");
  const c = F.confirm;
  $("feat-summary").innerHTML = `<b>strain_ratio</b> = Strain ÷ เพดานของเกรด · <b>power_out</b> = กำลังนอกช่วง 3,500–9,000 W · <b>heat_risk</b> = อุณหภูมิต่างกันไม่ถึง 8.6 K และรอบหมุนต่ำกว่า 1,380 rpm · <b>wear_200</b> = สึกตั้งแต่ 200 นาที · ค่าทั้งหมดคำนวณจากเซนเซอร์และขีดจำกัดในเอกสารของชุดข้อมูล ซึ่งเป็นกฎที่ใช้สร้างข้อมูลจำลองนี้ คะแนนที่เพิ่มจึงมาจากความรู้เรื่องกลไกการเสีย ไม่ใช่เพราะโมเดลเรียนจากเซนเซอร์ได้เก่งขึ้นเอง · จากนั้นสุ่มจูนใหม่ ${F.tuned_settings} การตั้งค่า แล้วยืนยันตัวที่เลือกด้วยการแบ่งข้อมูลและ seed ชุดใหม่อีก ${F.passes} รอบ: ต้นทุนลดจาก ${f1(c.before.cost)} เหลือ ${f1(c.after.cost)} และต่ำกว่า ${c.wins} ใน ${F.passes} รอบ`;
}

function mlpParams(nIn, hidden, bn) {
  let prev = nIn, n = 0;
  for (const h of hidden) { n += prev * h + h + (bn ? 2 * h : 0); prev = h; }
  return n + prev + 1;
}

function renderAnalysis() {
  const A = S.info.analysis, sum = S.info.summary;
  if (!A) return;
  const f3 = (v) => v.toFixed(3);
  const nIn = 11; // the combinations were trained before the 4 rule inputs were added

  const rows = A.combos, by = Object.fromEntries(rows.map((r) => [r.key, r]));
  const best = rows.reduce((a, b) => (b.pr_auc_mean > a.pr_auc_mean ? b : a));
  $("combo-card").hidden = false;
  $("combo-intro").innerHTML = sum
    ? `ตาราง “สิ่งที่ทดลอง” เปลี่ยน<b>ทีละปัจจัย</b>จาก Baseline (Adam lr 0.001, batch 64, ${sum.baseline_epochs} epochs) ซึ่งยังเรียนไม่อิ่ม: validation loss ของ Baseline ต่ำสุดที่ epoch เฉลี่ย ${sum.baseline_best_epoch} จาก ${sum.baseline_epochs} ค่าที่ชนะหลายแถว (lr สูงขึ้น, batch เล็กลง, BatchNorm, โมเดลใหญ่ขึ้น) จึงช่วยด้วยเหตุผลเดียวกัน คือทำให้โมเดลเรียนเร็วขึ้น พอนำมารวมกัน ผลไม่ได้บวกกันตรงๆ กลุ่มจึงเทรนชุดผสมจริงเพื่อเทียบ:`
    : "ตาราง “สิ่งที่ทดลอง” เปลี่ยนทีละปัจจัยจาก Baseline พอนำค่าที่ดีที่สุดมารวมกัน ผลไม่ได้บวกกันตรงๆ จึงเทรนชุดผสมจริงเพื่อเทียบ:";
  $("combo-table").innerHTML = rows.map((r) => `<tr class="${r.key === "b" ? "final" : ""}"><td>${esc(r.label)}</td><td class="r">${f3(r.pr_auc_mean)} ± ${f3(r.pr_auc_std)}</td><td class="r">${f3(r.f1_mean)}</td><td class="r">${Math.round(r.epochs_run_mean)}</td></tr>`).join("");
  const b = by.b, aRows = rows.filter((r) => r.key.startsWith("a"));
  if (best.key === "b") {
    const aMax = aRows.reduce((x, y) => (y.pr_auc_mean > x.pr_auc_mean ? y : x));
    const noisiest = rows.reduce((x, y) => (y.pr_auc_std > x.pr_auc_std ? y : x));
    let t = `<b>เลือก (b) เพราะได้ Validation PR-AUC เฉลี่ยสูงสุด ${f3(b.pr_auc_mean)} ± ${f3(b.pr_auc_std)}</b> · ชุด (a) ที่รวมค่าดีที่สุดทุกแถวได้สูงสุดเพียง ${f3(aMax.pr_auc_mean)} (ต่ำกว่า ${f3(b.pr_auc_mean - aMax.pr_auc_mean)})`;
    if (noisiest.key.startsWith("a")) t += ` และ ${esc(noisiest.label.split(":")[1] || noisiest.label).trim()} แกว่งตาม seed มากที่สุด (SD ${f3(noisiest.pr_auc_std)})`;
    if (by.c) t += ` · เพิ่ม BatchNorm (c) ทำให้ลดลงเหลือ ${f3(by.c.pr_auc_mean)}`;
    if (by.d) {
      const pb = mlpParams(nIn, b.config.hidden, false), pd = mlpParams(nIn, by.d.config.hidden, false);
      t += ` · ขยายเป็น 128-64 (d) ได้ ${f3(by.d.pr_auc_mean)} ใกล้เคียงแต่ยังต่ำกว่า และใช้พารามิเตอร์ ${fmt(pd)} ตัว มากกว่า (b) ที่ใช้ ${fmt(pb)} ตัวราว ${(pd / pb).toFixed(1)} เท่า F1 ที่ 0.5 ก็ต่ำกว่า (${f3(by.d.f1_mean)} เทียบกับ ${f3(b.f1_mean)})`;
    }
    $("combo-summary").innerHTML = t;
  } else {
    $("combo-summary").innerHTML = `<b>หมายเหตุ:</b> ${esc(best.label)} ได้ PR-AUC สูงกว่า (b) ในการรันครั้งนี้ กลุ่มยังใช้ (b) เป็นจุดเริ่มของขั้นถัดไป`;
  }

  $("lc-card").hidden = false;
  const lc = A.learning_curve;
  $("lc-hint").textContent = `Early Stopping (patience ${lc.patience}) หยุดที่ epoch ${lc.stopped_epoch} จากสูงสุด ${lc.max_epochs} และคืนน้ำหนักของ epoch ${lc.best_epoch} ที่ validation loss ต่ำสุด`;

  const cm = A.confusion;
  $("cm-row").hidden = false;
  $("cm-hint").textContent = `${fmt(cm.n)} เครื่อง · เกณฑ์ ${cm.threshold} · Recall ${(cm.recall * 100).toFixed(1)}% · Precision ${(cm.precision * 100).toFixed(1)}%`;
  const pos = cm.tp + cm.fn, neg = cm.fp + cm.tn;
  const cell = (cls, n, label, of) => `<div class="cell ${cls}"><b>${fmt(n)}</b><span>${label}</span><small>${(n / of * 100).toFixed(1)}% ของคอลัมน์</small></div>`;
  $("cm").innerHTML = `<div></div><div class="h">เสียจริง (${pos})</div><div class="h">ไม่เสีย (${fmt(neg)})</div>
    <div class="h rh">ทำนายเสีย</div>${cell("good", cm.tp, "จับได้ถูกต้อง", pos)}${cell("watch", cm.fp, "แจ้งเตือนผิด", neg)}
    <div class="h rh">ทำนายปกติ</div>${cell("crit", cm.fn, "พลาดเครื่องเสีย", pos)}${cell("good", cm.tn, "ปกติถูกต้อง", neg)}`;

  const bf = A.by_failure;
  $("bf-hint").textContent = `ชุดทดสอบ · เกณฑ์ ${bf.threshold} · จับได้รวม ${bf.total_caught}/${bf.total_failures}`;
  $("bf-table").innerHTML = bf.rows.map((r) => {
    const col = r.recall == null ? C.muted : r.recall >= 0.9 ? C.good : r.recall >= 0.6 ? C.watch : C.crit;
    const rec = r.recall == null ? "–" : `<span class="rbar">${(r.recall * 100).toFixed(0)}%<i><b style="width:${r.recall * 100}%;background:${col}"></b></i></span>`;
    const link = r.type === "TWF" ? ` · <a href="#limit-twf" style="color:var(--ink)">ดูข้อจำกัด</a>` : "";
    return `<tr><td><b>${r.type}</b> <span class="hint">${esc(r.name)}</span>${link}</td><td class="r">${r.cases}</td><td class="r">${r.caught}</td><td class="r">${rec}</td></tr>`;
  }).join("");
  const rnf = bf.rows.find((r) => r.type === "RNF");
  const notes = ["คอลัมน์ TWF–RNF ใช้เฉพาะตอนประเมินผล ไม่ได้เป็น input ของโมเดล"];
  if (bf.multi_cause_failures) notes.push(`มี ${bf.multi_cause_failures} เครื่องที่เสียจากมากกว่า 1 สาเหตุ ผลรวมของคอลัมน์ “เคส” จึงมากกว่า ${bf.total_failures}`);
  if (rnf && rnf.cases === 0) notes.push(`RNF: ชุดทดสอบไม่มีเครื่องที่ label ว่าเสียจากสาเหตุนี้${rnf.flag_without_failure_label ? ` (มี ${rnf.flag_without_failure_label} แถวที่ติด RNF แต่ label ว่าไม่เสีย)` : ""}`);
  $("bf-note").textContent = notes.join(" · ");
  const twf = bf.rows.find((r) => r.type === "TWF");
  if (twf && twf.cases) $("limit-twf-num").textContent = ` (ชุดทดสอบจับได้ ${twf.caught}/${twf.cases} เคส)`;

  const bl = A.baselines.rows, of = Object.fromEntries(bl.map((r) => [r.key, r]));
  const { lr, rf, rules, final: mlp } = of;
  $("base-card").hidden = false;
  $("base-hint").textContent = `ชุดทดสอบเดียวกัน · เกณฑ์ของโมเดลที่ใช้ 15 features เลือกจาก out-of-fold ด้วยต้นทุน ${A.cost.missed_failure}:${A.cost.false_alarm} · ต้นทุน CV คือค่าเฉลี่ยต่อรอบบน ${fmt(A.features.machines)} เครื่อง (train + validation)`;
  $("base-table").innerHTML = bl.map((r) => `<tr class="${r === mlp ? "final" : ""}"><td>${esc(r.model)} <span class="hint">${esc(r.note)}</span></td><td class="r">${r === rules ? "–" : r.threshold.toFixed(2)}</td><td class="r">${f3(r.pr_auc)}</td><td class="r">${r.tp}/${r.tp + r.fn}</td><td class="r">${f3(r.recall)}</td><td class="r">${f3(r.precision)}</td><td class="r">${r.fp}</td><td class="r">${fmt(r.cost)}</td><td class="r">${fmt(r.cv_cost, 1)}</td></tr>`).join("");
  const parts = [
    `<b>บนชุดทดสอบ ต้นทุนของ MLP, Random Forest และกฎ 3 ข้อใกล้เคียงกัน</b> (${fmt(mlp.cost)}, ${fmt(rf.cost)} และ ${fmt(rules.cost)}) MLP จับเครื่องเสียได้ ${mlp.tp} เครื่อง เทียบกับ ${rf.tp} และ ${rules.tp} แต่แจ้งเตือนผิด ${mlp.fp} ครั้ง เทียบกับ ${rf.fp} และ ${rules.fp}`,
    `ในการตรวจสอบไขว้ Random Forest (${fmt(rf.cv_cost, 1)}) และกฎ (${fmt(rules.cv_cost)}) มีต้นทุนต่ำกว่า MLP (${fmt(mlp.cv_cost, 1)}) จึงไม่ได้สรุปว่า MLP ดีกว่า`,
    `กฎแม่นมากเพราะ AI4I เป็นข้อมูลจำลองที่สร้างจากกฎชุดนี้ แต่กฎไม่ให้ความน่าจะเป็นสำหรับจัดลำดับเครื่อง และใช้ได้เฉพาะเมื่อรู้ขีดจำกัดของเครื่องครบ`,
    `Logistic Regression ได้ต้นทุน ${fmt(lr.cost)} แม้ใช้ 15 features เท่ากัน`,
    `กลุ่มเลือก MLP เพราะโจทย์ CS461 กำหนดให้เทรนโมเดล Deep Learning เองเป็นแกนหลัก ถ้าใช้งานจริงกับข้อมูลตารางแบบนี้ Random Forest เป็นตัวเลือกที่ควรพิจารณา`,
  ];
  $("base-summary").innerHTML = parts.join(" · ");
}

function renderErrors() {
  const E = S.info.analysis && S.info.analysis.errors;
  if (!E) return;
  $("err-card").hidden = false;
  const f3 = (v) => v.toFixed(3);
  const FLAG = { heat: "ระบายความร้อน", power: "Power", strain: "Strain", wear: "การสึก" };
  const flags = (r) => r.flags.length ? r.flags.map((f) => `<span class="pill ${f.status}" style="margin:1px 4px 1px 0">${FLAG[f.key]} ${f.status === "risk" ? "เกินเกณฑ์" : "ใกล้เกณฑ์"}</span>`).join("") : `<span class="hint">ไม่มี</span>`;
  const cells = (r) => `<td class="id">${esc(r.id)}</td><td>${esc(r.type)}</td><td class="r">${fmt(r.air_temp, 1)}</td><td class="r">${fmt(r.process_temp, 1)}</td><td class="r">${fmt(r.rpm)}</td><td class="r">${fmt(r.torque, 1)}</td><td class="r">${fmt(r.tool_wear)}</td><td class="r">${f3(r.probability)}</td>`;
  $("err-hint").textContent = `ชุดทดสอบ · เกณฑ์ ${E.threshold} · พลาด ${E.misses.length} จาก ${E.n_failures} เครื่องที่เสีย · แจ้งเตือนผิด ${E.n_false_alarms} ครั้ง`;
  $("err-miss").innerHTML = E.misses.map((r) => `<tr>${cells(r)}<td>${r.failure_types.map(esc).join(", ") || "–"}</td><td>${flags(r)}</td></tr>`).join("");
  $("err-fp").innerHTML = E.top_false_alarms.map((r) => `<tr>${cells(r)}<td>${flags(r)}</td></tr>`).join("");

  const pats = [];
  const types = Object.entries(E.miss_types).sort((a, b) => b[1] - a[1]);
  const [topType, topN] = types[0];
  if (topN > 0) {
    let t = `<b>พลาด ${topType} บ่อยที่สุด:</b> ${topN} จาก ${E.misses.length} เครื่องที่พลาดเป็น ${topType} (พลาด ${topN}/${E.type_totals[topType]} เคสของ ${topType} ในชุดทดสอบ)`;
    if (E.miss_wear_min != null) t += ` ทุกเครื่องที่พลาดมีการสึกของเครื่องมือตั้งแต่ ${fmt(E.miss_wear_min)} นาทีขึ้นไป`;
    if (E.miss_only_wear_flag) t += ` และ ${E.miss_only_wear_flag} เครื่องไม่มีตัวชี้วัดอื่นผิดปกตินอกจากการสึก`;
    if (topType === "TWF" && E.twf_miss_prob_max != null) t += ` โมเดลจึงให้ความน่าจะเป็นต่ำ (สูงสุด ${f3(E.twf_miss_prob_max)}) สอดคล้องกับ<a href="#limit-twf" style="color:var(--ink)">ข้อจำกัด</a>ที่ TWF เกิดแบบสุ่มเมื่อสึก 200–240 นาที`;
    pats.push(t);
  }
  for (const n of E.near_threshold_misses || []) {
    const r = E.misses.find((m) => m.id === n.id);
    let t = `<b>พลาดแบบเฉียดเกณฑ์:</b> เครื่อง ${esc(n.id)} (${n.failure_types.map(esc).join(", ")}) ได้ความน่าจะเป็น ${f3(n.probability)} ต่ำกว่าเกณฑ์ ${E.threshold} เพียง ${f3(E.threshold - n.probability)}`;
    if (r && r.strain > r.strain_limit) t += ` ทั้งที่ Strain ${fmt(r.strain)} min·Nm เกินเกณฑ์ของเกรด ${r.type} (${fmt(r.strain_limit)})`;
    pats.push(t);
  }
  if (E.n_false_alarms) {
    const fc = E.false_alarm_flag_counts || {};
    const parts = [];
    if (E.false_alarm_wear_ge_200) parts.push(`${E.false_alarm_wear_ge_200} เครื่องมีการสึกตั้งแต่ 200 นาที`);
    if (fc["heat:watch"] || fc["heat:risk"]) parts.push(`${(fc["heat:watch"] || 0) + (fc["heat:risk"] || 0)} เครื่องการระบายความร้อนใกล้หรือเกินเกณฑ์`);
    if (fc["strain:watch"] || fc["strain:risk"]) parts.push(`${(fc["strain:watch"] || 0) + (fc["strain:risk"] || 0)} เครื่อง Strain ใกล้หรือเกินเกณฑ์`);
    if (fc["power:watch"] || fc["power:risk"]) parts.push(`${(fc["power:watch"] || 0) + (fc["power:risk"] || 0)} เครื่อง Power ใกล้หรือเกินเกณฑ์`);
    pats.push(`<b>แจ้งเตือนผิดเมื่อค่าอยู่ใกล้ขอบเขตความเสียหาย:</b> ${E.false_alarms_with_any_flag} จาก ${E.n_false_alarms} ครั้งที่แจ้งเตือนผิดมีตัวชี้วัดอย่างน้อย 1 ตัวใกล้หรือเกินเกณฑ์ ได้แก่ ${parts.join(", ")} (นับซ้ำได้ เพราะเครื่องหนึ่งมีได้หลายตัวชี้วัด)` + (E.false_alarm_tool_wear ? ` ค่ามัธยฐานของการสึกในกลุ่มนี้คือ ${fmt(E.false_alarm_tool_wear.median)} นาที` : ""));
  }
  $("err-patterns").innerHTML = pats.map((p) => `<li>${p}</li>`).join("");
  $("err-note").textContent = "คำนวณจากโมเดลที่ใช้งานจริงบนชุดทดสอบ (experiments/error_analysis.py) · คอลัมน์ TWF–RNF ใช้เฉพาะตอนวิเคราะห์ ไม่ได้เป็น input ของโมเดล · “ใกล้เกณฑ์” = ห่างจากเกณฑ์ของตัวชี้วัดไม่เกิน 10%";
}

function drawLC() {
  const A = S.info.analysis, el = $("lc-chart");
  if (!A || $("panel-about").hidden) return;
  const lc = A.learning_curve, n = lc.val_loss.length;
  const W = Math.max(el.clientWidth, 280), H = 260, M = { l: 52, r: 16, t: 14, b: 40 };
  const ymax = Math.min(0.2, Math.max(...lc.train_loss, ...lc.val_loss) * 1.05), ymin = 0;
  const X = (e) => M.l + ((e - 1) / Math.max(n - 1, 1)) * (W - M.l - M.r);
  const Y = (v) => H - M.b - ((Math.min(v, ymax) - ymin) / (ymax - ymin)) * (H - M.t - M.b);
  const path = (arr) => arr.map((v, i) => `${i ? "L" : "M"}${X(i + 1).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const TR = C.muted, VA = C.ink;
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><g class="axis">`;
  s += niceTicks(ymin, ymax, 4).map((v) => `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`).join("");
  s += niceTicks(1, n, Math.max(3, Math.floor(W / 90))).map((v) => `<text x="${X(v)}" y="${H - M.b + 18}" text-anchor="middle">${v}</text>`).join("") + "</g>";
  s += `<text class="axis-title" x="${(M.l + W - M.r) / 2}" y="${H - 4}" text-anchor="middle">Epoch</text>`;
  s += `<text class="axis-title" transform="translate(12 ${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle">BCE loss</text>`;
  const vl = (e, col, dash, label, anchor) => `<line x1="${X(e)}" x2="${X(e)}" y1="${M.t}" y2="${H - M.b}" stroke="${col}" stroke-width="1.5" ${dash ? 'stroke-dasharray="5 4"' : ""}/><text x="${X(e) + (anchor === "end" ? -6 : 6)}" y="${M.t + 12}" text-anchor="${anchor}" font-size="11" font-weight="600" fill="${col === C.good ? C.goodInk : col}">${label}</text>`;
  s += vl(lc.best_epoch, C.good, false, `ดีที่สุด epoch ${lc.best_epoch}`, "end");
  s += vl(lc.stopped_epoch, C.ink3, true, `หยุด epoch ${lc.stopped_epoch}`, "end");
  s += `<path d="${path(lc.train_loss)}" fill="none" stroke="${TR}" stroke-width="2.2"/>`;
  s += `<path d="${path(lc.val_loss)}" fill="none" stroke="${VA}" stroke-width="2.2"/>`;
  s += `<circle cx="${X(lc.best_epoch)}" cy="${Y(lc.val_loss[lc.best_epoch - 1])}" r="5" fill="${C.good}" stroke="${C.surface}" stroke-width="2"/>`;
  s += `<g class="hover" style="display:none"><line class="hx" y1="${M.t}" y2="${H - M.b}" stroke="${C.ink3}" stroke-dasharray="3 3"/><circle class="h1" r="4" fill="${TR}" stroke="${C.surface}" stroke-width="2"/><circle class="h2" r="4" fill="${VA}" stroke="${C.surface}" stroke-width="2"/></g>`;
  s += `<rect class="hit" x="${M.l}" y="${M.t}" width="${W - M.l - M.r}" height="${H - M.t - M.b}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  const svg = el.querySelector("svg"), hov = svg.querySelector(".hover");
  svg.querySelector(".hit").addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect();
    const ep = clamp(Math.round(1 + ((e.clientX - r.left - M.l) / (W - M.l - M.r)) * (n - 1)), 1, n);
    hov.style.display = "";
    svg.querySelector(".hx").setAttribute("x1", X(ep)); svg.querySelector(".hx").setAttribute("x2", X(ep));
    svg.querySelector(".h1").setAttribute("cx", X(ep)); svg.querySelector(".h1").setAttribute("cy", Y(lc.train_loss[ep - 1]));
    svg.querySelector(".h2").setAttribute("cx", X(ep)); svg.querySelector(".h2").setAttribute("cy", Y(lc.val_loss[ep - 1]));
    tip.show(r.left + X(ep), r.top + Y(lc.val_loss[ep - 1]), `<b>Epoch ${ep}</b><br>Train loss ${lc.train_loss[ep - 1].toFixed(4)}<br>Validation loss ${lc.val_loss[ep - 1].toFixed(4)}`);
  });
  svg.querySelector(".hit").addEventListener("mouseleave", () => { hov.style.display = "none"; tip.hide(); });
  $("lc-legend").innerHTML = `<span><i class="line" style="border-color:${TR}"></i>Train loss</span><span><i class="line" style="border-color:${VA}"></i>Validation loss</span><span><i class="line" style="border-color:${C.good}"></i>Epoch ที่ดีที่สุด (โมเดลที่ใช้)</span><span><i class="dash" style="border-color:${C.ink3}"></i>Early Stopping หยุด</span>`;
}

function animateJourney() {
  requestAnimationFrame(() => document.querySelectorAll(".jbar b").forEach((b) => (b.style.width = b.dataset.w + "%")));
}

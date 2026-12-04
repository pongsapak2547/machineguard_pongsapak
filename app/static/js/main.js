// เริ่มทำงาน: โหลดข้อมูลโมเดล, สลับหน้า, โหมดมืด, หน้าแรก

async function init() {
  setPanel(routeName());
  S.info = await (await fetch("/api/info")).json();
  S.thr = S.info.threshold;
  renderHero();
  buildForm();
  buildWhatifSeg();
  setupBatch();
  renderAbout();
  renderAnalysis();
  renderErrors();
  renderFeatures();
  renderEnsemble();
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => openTab(t.dataset.panel)));
  $("brand").addEventListener("click", () => openTab("home"));
  $("cta-check").addEventListener("click", () => openTab("single"));
  $("cta-about").addEventListener("click", () => { openTab("about"); $("test-card").scrollIntoView({ block: "start" }); });
  $("theme-btn").addEventListener("click", toggleTheme);
  applyPreset(0);
  showPanel(routeName());
  window.addEventListener("popstate", () => {
    const name = routeName();
    if (name === S.panel) return;
    showPanel(name);
    window.scrollTo({ top: 0 });
  });
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(redrawCharts, 150); });
}

const PANELS = ["home", "single", "batch", "about"];

function routeName() {
  const h = location.hash.slice(1);
  return PANELS.includes(h) ? h : h.startsWith("limit") ? "about" : "home";
}

function openTab(name) {
  if (name !== S.panel) history.pushState(null, "", name === "home" ? location.pathname : "#" + name);
  showPanel(name);
  window.scrollTo({ top: 0 });
}

function setPanel(name) {
  S.panel = name;
  document.querySelectorAll(".tab").forEach((x) => x.setAttribute("aria-selected", x.dataset.panel === name));
  for (const p of PANELS) $(p === "home" ? "home" : "panel-" + p).hidden = p !== name;
}

function toggleTheme() {
  const root = document.documentElement, dark = root.dataset.theme !== "dark";
  if (dark) root.dataset.theme = "dark"; else delete root.dataset.theme;
  try { localStorage.setItem("xenu-theme", dark ? "dark" : "light"); } catch (e) {}
}

function showPanel(name) {
  setPanel(name);
  if (name === "batch" && !S.rows.length) loadSample();
  if (name === "about") animateJourney();
  redrawCharts();
}

const ART = {
  HDF: '<rect x="36" y="14" width="58" height="58" rx="13" fill="var(--surface)" stroke="var(--ink)" stroke-width="3"/><circle cx="65" cy="43" r="21" fill="var(--primary-soft)" stroke="var(--ink)" stroke-width="2.5"/><g fill="var(--primary)"><path d="M65 43c-6-7-5-15 2-18 7 4 6 13-2 18Z"/><path d="M65 43c7-6 15-5 18 2-4 7-13 6-18-2Z"/><path d="M65 43c6 7 5 15-2 18-7-4-6-13 2-18Z"/><path d="M65 43c-7 6-15 5-18-2 4-7 13-6 18 2Z"/></g><circle cx="65" cy="43" r="4" fill="var(--ink)"/><g fill="none" stroke="var(--accent)" stroke-width="4.5" stroke-linecap="round"><path d="M107 66c-6-8 6-13 0-22s6-13 0-21"/><path d="M122 60c-5-7 5-10 0-17s5-10 0-17"/></g>',
  PWF: '<g fill="none" stroke-width="11" stroke-linecap="round"><path d="M40 66a38 38 0 0 1 76 0" stroke="var(--surface)"/><path d="M40 66a38 38 0 0 1 38-38" stroke="var(--primary)"/><path d="M106.5 40.8a38 38 0 0 1 9.5 25.2" stroke="var(--accent)"/></g><path d="M78 66l23-18" stroke="var(--ink)" stroke-width="4.5" stroke-linecap="round"/><circle cx="78" cy="66" r="7" fill="var(--ink)"/><path d="M133 8l-15 21h9l-4 16 16-22h-9l6-15Z" fill="var(--accent)" stroke="var(--ink)" stroke-width="2.5" stroke-linejoin="round"/>',
  OSF: '<path d="M33 76l10-18 10 18ZM107 76l10-18 10 18Z" fill="var(--ink)" stroke="var(--ink)" stroke-width="2" stroke-linejoin="round"/><path d="M24 53c24 1 34 9 56 9s32-8 56-9" fill="none" stroke="var(--primary)" stroke-width="8" stroke-linecap="round"/><path d="M72 21a8 8 0 0 1 16 0" fill="none" stroke="var(--ink)" stroke-width="3.5"/><path d="M66 21h28l8 36H58Z" fill="var(--surface)" stroke="var(--ink)" stroke-width="3" stroke-linejoin="round"/><path d="M80 28v18M73 40l7 7 7-7" fill="none" stroke="var(--accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>',
  TWF: '<rect x="20" y="25" width="34" height="34" rx="8" fill="var(--primary)" stroke="var(--ink)" stroke-width="3"/><path d="M31 25v34M42 25v34" stroke="var(--ink)" stroke-width="2.5"/><path d="M54 33h39l-6 6 7 5-6 7H54Z" fill="var(--surface)" stroke="var(--ink)" stroke-width="3" stroke-linejoin="round"/><path d="M63 50l9-16M75 50l9-16" stroke="var(--ink)" stroke-width="2.5" stroke-linecap="round"/><g transform="translate(4 9) rotate(16 118 42)"><path d="M107 33h14l19 9-19 9h-18l6-7-6-5Z" fill="var(--surface)" stroke="var(--ink)" stroke-width="3" stroke-linejoin="round"/><path d="M115 50l8-16" stroke="var(--ink)" stroke-width="2.5" stroke-linecap="round"/></g><path d="M98 26l3-11M108 27l9-8M89 25l-3-9" stroke="var(--accent)" stroke-width="4" stroke-linecap="round"/>',
};

function renderRisks() {
  const rows = S.info.analysis?.by_failure?.rows || [];
  const list = S.info.presets.map((p, i) => ({ ...p, i })).filter((p) => ART[p.code]);
  $("risks").innerHTML = list.map((p) => {
    const r = rows.find((x) => x.type === p.code);
    return `<button type="button" class="risk-card" data-i="${p.i}"><span class="art"><svg viewBox="0 0 160 84" aria-hidden="true">${ART[p.code]}</svg></span><b>${esc(p.name)}</b><small>${r && r.cases ? `จับได้ ${r.caught}/${r.cases} เครื่อง` : `ลองกับเครื่อง ${esc(p.id)}`}</small></button>`;
  }).join("");
  document.querySelectorAll(".risk-card").forEach((b) => b.addEventListener("click", () => { openTab("single"); applyPreset(+b.dataset.i); }));
}

function renderHero() {
  renderRisks();
  const t = S.info.test_metrics || {}, cost = S.info.cost;
  const pos = (t.tp ?? 0) + (t.fn ?? 0);
  const total = t.fn * cost.missed_failure + t.fp * cost.false_alarm;
  const noSys = pos * cost.missed_failure;
  const cut = noSys ? (1 - total / noSys) * 100 : 0;
  const base = S.info.summary?.test?.baseline;
  $("kpis").innerHTML = `
    <div class="kpi"><div class="k">จับเครื่องเสียได้</div><div class="v">${t.tp}<small>/${pos}</small></div><div class="d">Recall ${(t.recall * 100).toFixed(0)}% บนชุดทดสอบ</div></div>
    <div class="kpi"><div class="k">ต้นทุนการซ่อมลดลง</div><div class="v">${cut.toFixed(0)}<small>%</small></div><div class="d">เทียบกับไม่มีระบบ</div></div>
    <div class="kpi"><div class="k">PR-AUC</div><div class="v">${t.pr_auc.toFixed(3)}</div><div class="d">${base ? `Baseline ${base.pr_auc.toFixed(3)}` : "บนชุดทดสอบ"}</div></div>
    <div class="kpi"><div class="k">เกณฑ์แจ้งเตือน</div><div class="v">${Math.round(S.thr * 100)}<small>%</small></div><div class="d">เลือกจากต้นทุน ${cost.missed_failure}:${cost.false_alarm}</div></div>`;
}

function redrawCharts() {
  drawWhatif();
  drawCurve();
  drawScatter();
  drawLC();
}

init();

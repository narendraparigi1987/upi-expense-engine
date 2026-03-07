// ─── Upload zone drag/drop ────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  const zone = document.getElementById("upload-zone");
  if (!zone) return;

  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) submitFile(file);
  });

  zone.addEventListener("click", () => document.getElementById("file-input").click());
  document.getElementById("file-input").addEventListener("change", (e) => {
    if (e.target.files[0]) submitFile(e.target.files[0]);
  });
});

function submitFile(file) {
  const allowed = ["pdf", "csv", "xlsx", "xls"];
  const ext = file.name.split(".").pop().toLowerCase();
  if (!allowed.includes(ext)) {
    showError("Unsupported file type. Upload PDF, CSV, or Excel.");
    return;
  }

  showLoading(file.name);

  const form = new FormData();
  form.append("file", file);

  fetch("/analyze", { method: "POST", body: form })
    .then((r) => {
      if (!r.ok) return r.json().then((e) => { throw new Error(e.detail || "Upload failed"); });
      return r.text();
    })
    .then((html) => {
      document.open();
      document.write(html);
      document.close();
    })
    .catch((e) => {
      hideLoading();
      showError(e.message);
    });
}

function showLoading(name) {
  document.getElementById("upload-zone").style.display = "none";
  document.getElementById("loading-state").style.display = "block";
  const fn = document.getElementById("loading-filename");
  if (fn) fn.textContent = name;
}
function hideLoading() {
  document.getElementById("upload-zone").style.display = "";
  document.getElementById("loading-state").style.display = "none";
}
function showError(msg) {
  const el = document.getElementById("error-msg");
  if (el) { el.textContent = msg; el.style.display = "flex"; }
}

// ─── Tabs ────────────────────────────────────────────────────────────────────

function initTabs(groupId) {
  const buttons = document.querySelectorAll(`[data-tab-group="${groupId}"] .tab-btn`);
  const panels  = document.querySelectorAll(`[data-panel-group="${groupId}"] .tab-panel`);

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      panels.forEach((p) => p.classList.toggle("active", p.dataset.panel === target));
    });
  });
}

// ─── Transaction table filter + pagination + sort ────────────────────────────

function initTransactionTable() {
  const tbody   = document.getElementById("txn-tbody");
  if (!tbody) return;

  const rows    = Array.from(tbody.querySelectorAll("tr[data-merchant]"));
  const search  = document.getElementById("txn-search");
  const catSel  = document.getElementById("txn-cat");
  const typeSel = document.getElementById("txn-type");
  const counter = document.getElementById("txn-count");
  const prevBtn = document.getElementById("txn-prev");
  const nextBtn = document.getElementById("txn-next");
  const pageInfo= document.getElementById("txn-page-info");

  const PAGE = 15;
  let page = 0;
  let visible = rows;
  let sortKey  = null;   // "date" | "amount"
  let sortAsc  = true;

  function filter() {
    const q    = (search?.value || "").toLowerCase();
    const cat  = catSel?.value  || "All";
    const type = typeSel?.value || "All";
    visible = rows.filter((r) => {
      const matchCat  = cat  === "All" || r.dataset.category === cat;
      const matchType = type === "All" || r.dataset.type     === type;
      const matchQ    = !q   || r.dataset.merchant.toLowerCase().includes(q) || r.dataset.desc.toLowerCase().includes(q);
      return matchCat && matchType && matchQ;
    });
    if (sortKey) applySort();
    page = 0;
    render();
  }

  function applySort() {
    visible.sort((a, b) => {
      let av, bv;
      if (sortKey === "amount") {
        av = parseFloat(a.dataset.amount || 0);
        bv = parseFloat(b.dataset.amount || 0);
      } else {
        av = a.dataset.date || "";
        bv = b.dataset.date || "";
      }
      return sortAsc ? (av > bv ? 1 : -1) : (av < bv ? 1 : -1);
    });
  }

  function render() {
    const start = page * PAGE;
    const end   = start + PAGE;
    rows.forEach((r) => r.style.display = "none");
    visible.slice(start, end).forEach((r) => r.style.display = "");
    if (counter)  counter.textContent = visible.length;
    const total = Math.ceil(visible.length / PAGE) || 1;
    if (pageInfo) pageInfo.textContent = `Page ${page + 1} of ${total}`;
    if (prevBtn)  prevBtn.disabled = page === 0;
    if (nextBtn)  nextBtn.disabled = page >= total - 1;
    // Update sort arrows
    document.querySelectorAll("th[data-sort]").forEach((th) => {
      const arrow = th.querySelector(".sort-arrow");
      if (!arrow) return;
      arrow.textContent = th.dataset.sort === sortKey ? (sortAsc ? " ↑" : " ↓") : " ↕";
    });
  }

  // Sort header clicks
  document.querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      if (sortKey === th.dataset.sort) {
        sortAsc = !sortAsc;
      } else {
        sortKey = th.dataset.sort;
        sortAsc = th.dataset.sort === "date";  // date defaults asc, amount defaults desc
        if (th.dataset.sort === "amount") sortAsc = false;
      }
      applySort();
      page = 0;
      render();
    });
  });

  search?.addEventListener("input", filter);
  catSel?.addEventListener("change", filter);
  typeSel?.addEventListener("change", filter);
  prevBtn?.addEventListener("click", () => { page--; render(); });
  nextBtn?.addEventListener("click", () => { page++; render(); });
  render();
}

// ─── Inline category correction ──────────────────────────────────────────────

const ALL_CATEGORIES = [
  "Food & Dining","Groceries","Housing","Transportation","Shopping",
  "Entertainment","Utilities","Health","Education","Finance",
  "Travel","Personal Care","Transfer","Other",
];

function initCategoryCorrections() {
  const tbody = document.getElementById("txn-tbody");
  if (!tbody) return;
  tbody.addEventListener("click", (e) => {
    const badge = e.target.closest(".cat-badge[data-editable]");
    if (!badge) return;
    const tr = badge.closest("tr");
    _openCatPicker(badge, tr ? tr.dataset.merchant : "", tr ? (tr.dataset.txnId || "") : "");
  });
}

function _openCatPicker(badge, merchant, txnId) {
  document.querySelector(".cat-picker-dropdown")?.remove();
  const dd = document.createElement("div");
  dd.className = "cat-picker-dropdown";
  ALL_CATEGORIES.forEach((cat) => {
    const item = document.createElement("div");
    item.className = "cat-picker-item";
    item.textContent = cat;
    item.addEventListener("click", () => { _applyCorrection(merchant, txnId, cat, badge); dd.remove(); });
    dd.appendChild(item);
  });
  const rect = badge.getBoundingClientRect();
  dd.style.left = rect.left + "px";
  dd.style.top  = (rect.bottom + 4) + "px";
  document.body.appendChild(dd);
  setTimeout(() => document.addEventListener("click", function close(ev) {
    if (!dd.contains(ev.target)) { dd.remove(); document.removeEventListener("click", close, true); }
  }, true), 0);
}

function _applyCorrection(merchant, txnId, newCategory, badge) {
  fetch("/api/recategorize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ transaction_id: txnId, merchant: merchant, new_category: newCategory }),
  })
  .then((r) => r.json())
  .then(() => {
    badge.textContent = newCategory;
    const tr = badge.closest("tr");
    if (tr) tr.dataset.category = newCategory;
    badge.style.outline = "2px solid #34d399";
    setTimeout(() => { badge.style.outline = ""; }, 1500);
  })
  .catch(() => {
    badge.style.outline = "2px solid #ef4444";
    setTimeout(() => { badge.style.outline = ""; }, 1500);
  });
}

// ─── Spend forecast chart ─────────────────────────────────────────────────────

function buildForecastChart(canvasId, categories, lastData, forecastData) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  new Chart(ctx, {
    type: "bar",
    data: {
      labels: categories,
      datasets: [
        { label: "Last month", data: lastData, backgroundColor: "rgba(96,165,250,.5)", borderColor: "#60a5fa", borderWidth: 1, borderRadius: 3 },
        {
          label: "Forecast",
          data: forecastData,
          backgroundColor: forecastData.map((v, i) => v > lastData[i] ? "rgba(248,113,113,.7)" : "rgba(52,211,153,.7)"),
          borderColor:     forecastData.map((v, i) => v > lastData[i] ? "#f87171" : "#34d399"),
          borderWidth: 1, borderRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#94a3b8", font: { size: 11 }, padding: 10 } },
        tooltip: { ...CHART_DEFAULTS.tooltip, callbacks: { label: (c) => c.dataset.label + ": \u20B9" + Number(c.raw).toLocaleString("en-IN") } },
      },
      scales: {
        x: { ticks: { color: CHART_DEFAULTS.color, font: { size: 10 } }, grid: { color: CHART_DEFAULTS.grid } },
        y: { ticks: { color: CHART_DEFAULTS.color, font: { size: 11 }, callback: (v) => "\u20B9" + (v/1000).toFixed(0) + "k" }, grid: { color: CHART_DEFAULTS.grid } },
      },
    },
  });
}

// ─── Cashflow projection chart ────────────────────────────────────────────────

function buildCashflowChart(canvasId, labels, balances, stressFlags, criticalFlags) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [{
        label: "Projected Balance",
        data: balances,
        borderColor: "#6366f1",
        backgroundColor: "rgba(99,102,241,.08)",
        fill: true, tension: 0.3,
        pointBackgroundColor: balances.map((_, i) => criticalFlags[i] ? "#ef4444" : stressFlags[i] ? "#f59e0b" : "#6366f1"),
        pointRadius:          balances.map((_, i) => (criticalFlags[i] || stressFlags[i]) ? 5 : 2),
        pointHoverRadius: 5,
      }],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: { ...CHART_DEFAULTS.tooltip, callbacks: { label: (c) => "\u20B9" + Number(c.raw).toLocaleString("en-IN") } },
      },
      scales: {
        x: { ticks: { color: CHART_DEFAULTS.color, font: { size: 10 }, maxTicksLimit: 10 }, grid: { color: CHART_DEFAULTS.grid } },
        y: { ticks: { color: CHART_DEFAULTS.color, font: { size: 11 }, callback: (v) => "\u20B9" + (v/1000).toFixed(0) + "k" }, grid: { color: CHART_DEFAULTS.grid } },
      },
    },
  });
}

// ─── Charts (Chart.js) ───────────────────────────────────────────────────────

const CHART_COLORS = [
  "#6366f1","#10b981","#f59e0b","#3b82f6","#ef4444",
  "#8b5cf6","#06b6d4","#f97316","#84cc16","#ec4899",
];

const CHART_DEFAULTS = {
  color: "#94a3b8",
  grid:  "rgba(45,49,84,.6)",
  tooltip: {
    backgroundColor: "#1a1d2e",
    borderColor: "#2d3154",
    borderWidth: 1,
    titleColor: "#e2e8f0",
    bodyColor: "#94a3b8",
    padding: 10,
  },
};

function buildTrendChart(canvasId, labels, data, anomalyFlags) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const pointColors = data.map((_, i) => anomalyFlags[i] ? "#ef4444" : "#6366f1");
  const pointRadius = data.map((_, i) => anomalyFlags[i] ? 6 : 3);

  new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [{
        label: "Spend",
        data,
        borderColor: "#6366f1",
        backgroundColor: "rgba(99,102,241,.12)",
        fill: true,
        tension: 0.3,
        pointBackgroundColor: pointColors,
        pointRadius: pointRadius,
        pointHoverRadius: 6,
      }],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          ...CHART_DEFAULTS.tooltip,
          callbacks: {
            label: (c) => `₹${Number(c.raw).toLocaleString("en-IN")}`,
          },
        },
      },
      scales: {
        x: { ticks: { color: CHART_DEFAULTS.color, font: { size: 11 } }, grid: { color: CHART_DEFAULTS.grid } },
        y: {
          ticks: {
            color: CHART_DEFAULTS.color, font: { size: 11 },
            callback: (v) => `₹${(v/1000).toFixed(0)}k`,
          },
          grid: { color: CHART_DEFAULTS.grid },
        },
      },
    },
  });
}

function buildPieChart(canvasId, labels, data) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const chart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels,
      datasets: [{ data, backgroundColor: CHART_COLORS, borderWidth: 2, borderColor: "#1a1d2e" }],
    },
    options: {
      responsive: true,
      cutout: "62%",
      plugins: {
        legend: { position: "right", labels: { color: "#94a3b8", font: { size: 11 }, padding: 12 } },
        tooltip: {
          ...CHART_DEFAULTS.tooltip,
          callbacks: {
            label: (c) => {
              const total = c.dataset.data.reduce((a, b) => a + b, 0);
              const pct   = ((c.raw / total) * 100).toFixed(1);
              return `₹${Number(c.raw).toLocaleString("en-IN")} (${pct}%)`;
            },
          },
        },
      },
      onClick: (_evt, elements) => {
        if (!elements.length) return;
        const cat = labels[elements[0].index];
        const sel = document.getElementById("txn-cat");
        if (sel) {
          sel.value = cat;
          sel.dispatchEvent(new Event("change"));
          document.getElementById("txn-tbody")?.closest("section")
            ?.scrollIntoView({behavior: "smooth", block: "start"});
        }
      },
    },
  });
  return chart;
}

function buildStackedBar(canvasId, labels, datasets) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: datasets.map((d, i) => ({
        label: d.label,
        data:  d.data,
        backgroundColor: CHART_COLORS[i % CHART_COLORS.length],
        borderRadius: 3,
        stack: "a",
      })),
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#94a3b8", font: { size: 11 }, padding: 10 } },
        tooltip: {
          ...CHART_DEFAULTS.tooltip,
          callbacks: { label: (c) => `${c.dataset.label}: ₹${Number(c.raw).toLocaleString("en-IN")}` },
        },
      },
      scales: {
        x: { stacked: true, ticks: { color: CHART_DEFAULTS.color, font: { size: 11 } }, grid: { color: CHART_DEFAULTS.grid } },
        y: {
          stacked: true,
          ticks: { color: CHART_DEFAULTS.color, font: { size: 11 }, callback: (v) => `₹${(v/1000).toFixed(0)}k` },
          grid: { color: CHART_DEFAULTS.grid },
        },
      },
    },
  });
}

function buildMomChart(canvasId, labels, lastData, thisData) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Last month",
          data: lastData,
          backgroundColor: "rgba(96,165,250,.5)",
          borderColor: "#60a5fa", borderWidth: 1, borderRadius: 3,
        },
        {
          label: "This month",
          data: thisData,
          backgroundColor: thisData.map((v, i) => v > lastData[i] ? "rgba(248,113,113,.7)" : "rgba(52,211,153,.7)"),
          borderColor:     thisData.map((v, i) => v > lastData[i] ? "#f87171" : "#34d399"),
          borderWidth: 1, borderRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#94a3b8", font: { size: 11 }, padding: 10 } },
        tooltip: {
          ...CHART_DEFAULTS.tooltip,
          callbacks: { label: (c) => `${c.dataset.label}: ₹${Number(c.raw).toLocaleString("en-IN")}` },
        },
      },
      scales: {
        x: { ticks: { color: CHART_DEFAULTS.color, font: { size: 10 } }, grid: { color: CHART_DEFAULTS.grid } },
        y: {
          ticks: { color: CHART_DEFAULTS.color, font: { size: 11 }, callback: (v) => `₹${(v/1000).toFixed(0)}k` },
          grid: { color: CHART_DEFAULTS.grid },
        },
      },
    },
  });
}

// ─── Score ring (SVG) ────────────────────────────────────────────────────────

function animateRing(svgId, score) {
  const circle = document.querySelector(`#${svgId} .ring-progress`);
  if (!circle) return;
  const r   = parseFloat(circle.getAttribute("r"));
  const c   = 2 * Math.PI * r;
  const off = c - (score / 100) * c;
  circle.style.strokeDasharray  = c;
  circle.style.strokeDashoffset = c;          // start at 0
  requestAnimationFrame(() => {
    circle.style.transition = "stroke-dashoffset 1s ease";
    circle.style.strokeDashoffset = off;
  });
}

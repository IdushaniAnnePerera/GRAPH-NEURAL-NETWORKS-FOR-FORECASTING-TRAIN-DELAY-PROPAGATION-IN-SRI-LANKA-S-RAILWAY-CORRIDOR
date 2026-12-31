/* Insights → downloadable reports (CSV and PDF) for today.
 * Uses insightData() from app.js so the files match what the page shows.
 * The PDF is built in the browser with jsPDF (frontend/vendor, loaded on
 * first use); charts are drawn as SVG and placed in the PDF as images. */

const RC = { red: "#c8102e", navy: "#1e3a8a", ink: "#111827", muted: "#6b7280", grid: "#e5e7eb",
  ok: "#16a34a", warn: "#d97706", crit: "#dc2626", none: "#9ca3af", light: "#94a3b8" };
const RSTAT = { "On time": RC.ok, Delayed: RC.warn, Critical: RC.crit, "Awaiting departure": RC.none };
const ascii = (x) => String(x ?? "").replace(/→/g, "to").replace(/±/g, "+/-").replace(/[—–]/g, "-")
  .replace(/·/g, "|").replace(/×/g, "x").replace(/[^\x20-\x7e]/g, "");
const num = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? "" : (+x).toFixed(d);
const stamp = () => `${S.date}_${hm(nowMin()).replace(":", "")}`;

function saveBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

/* ------------------------------------------------------------------ CSV */
/* Today's (the viewing day's) data only, as plain tables that line up in Excel:
   a title block, then SUMMARY, TRAINS, STOP-BY-STOP, DELAY BY TYPE and HOTSPOTS. */
function reportCSV() {
  const D = insightData(), rows = [];
  const q = (v) => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const add = (...r) => rows.push(r.map(q).join(","));
  const src = (s) => s.reported !== null ? "Reported" : (SRC_TXT[s.source] || "");
  const signed = (x) => (x === null || x === undefined) ? "" : (+x).toFixed(1);
  add("SLR Delay Forecaster - daily report");
  add("Date", `${S.date} (${dateTxt(S.date, { weekday: "long" })})`);
  add("Line", "Colombo Fort to Rambukkana (up)");
  add("Report time", hm(nowMin()) + (S.clock.mode === "demo" ? " (demo clock)" : ""));
  add("Status rule", ascii(ruleText()));
  add();
  add("SUMMARY");
  add("Measure", "Value");
  add("Trains running today", D.tr.length);
  add("Trains with a forecast", D.fc.length);
  add("Updated from a main-station report", D.fc.filter((t) => t.live_update).length);
  add("On time", D.n.ok); add("Delayed", D.n.warn); add("Critical", D.n.crit); add("Awaiting departure", D.n.none);
  add("Punctuality today (% of forecast trains on time)", D.todayP ?? "");
  add("Average predicted delay at final stop (min)", num(D.avg));
  add("Delay-minutes at final stops", D.delayMin ?? "");
  add("Most delayed train", D.worst ? `${D.worst.train_no} (${num(D.worst.predicted_final)} min at ${D.worst.terminus})` : "");
  add("Forecast margin at final stop (+/- min)", num(D.margin));
  add();
  add("TRAINS");
  add("Train", "Type", "From", "Departs", "To", "Scheduled arrival", "Colombo Fort delay (min)", "Latest main-station report",
    "Delay there (min)", "Forecast based on", "Predicted delay at final stop (min)", "+/- (min)", "Expected arrival", "Status");
  D.trains.forEach(({ t, s1, upd, arrival, status }) => add(t.train_no, t.type, t.origin, t.sched_start, t.terminus, t.sched_end,
    signed(s1), upd ? upd.station : "", upd ? signed(upd.reported) : "",
    t.has_forecast ? (t.live_update ? `${t.last_reported_at} report` : "Colombo Fort delay") : "",
    signed(t.predicted_final), num(t.band_final), arrival === null ? "" : hm(arrival), status));
  add();
  add("STOP-BY-STOP FORECAST (trains with a forecast)");
  add("Train", "Stop no", "Station", "Scheduled arrival", "Scheduled departure", "Delay (min)", "+/- (min)", "Source", "Expected arrival", "Expected departure");
  D.trains.filter(({ t }) => t.has_forecast).forEach(({ t }) => t.stops.forEach((s) => {
    const d = s.reported ?? s.forecast;
    add(t.train_no, s.seq, s.station, s.arr, s.dep, signed(d), num(s.band), src(s),
      d === null ? "" : hm(s.arr_min + d), d === null ? "" : hm(s.dep_min + d));
  }));
  add();
  add("DELAY BY TRAIN TYPE (today)");
  add("Type", "Trains with a forecast", "Average predicted delay at final stop (min)");
  D.bytype.forEach((r) => add(r.ty, r.nToday, num(r.today)));
  add();
  add("DELAY HOTSPOTS (today's forecasts)");
  add("Section", "Average delay gained (min)", "Trains");
  if (D.hot.length) D.hot.forEach((h) => add(ascii(h.segment), num(h.gain, 2), h.runs));
  else add("none yet", "", "");
  saveBlob(new Blob(["\ufeff" + rows.join("\r\n")], { type: "text/csv;charset=utf-8" }), `slrdf_report_${stamp()}.csv`);
}

/* ------------------------------------------------------- light charts */
const svgWrap = (W, H, body) => `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif"><rect width="${W}" height="${H}" fill="#fff"/>${body}</svg>`;
const tx = (x, y, s, o = "") => `<text x="${x}" y="${y}" ${o}>${esc(ascii(s))}</text>`;

function yAxis(L, R, W, py, ticks, fmt) {
  return ticks.map((v) => `<line x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}" stroke="${RC.grid}"/>` +
    tx(L - 8, py(v) + 4, fmt(v), `font-size="12" text-anchor="end" fill="${RC.muted}"`)).join("");
}
const niceMax = (v, step = 5) => Math.max(step, Math.ceil(v / step) * step);
const ticksTo = (ym) => { const st = ym <= 20 ? 5 : ym <= 60 ? 10 : 20, t = []; for (let v = 0; v <= ym + 1e-9; v += st) t.push(v); return t; };

function chartTrains(D) {           // predicted delay at final stop, per train today
  const items = D.trains.filter((x) => x.t.has_forecast), W = 1000, H = 380, L = 56, R = 16, T = 44, B = 70;
  if (!items.length) return svgWrap(W, 120, tx(W / 2, 64, "No forecasts yet: enter the Colombo Fort departure delays on the Trains page.", `font-size="16" text-anchor="middle" fill="${RC.muted}"`));
  const ym = niceMax(Math.max(S.cfg.crit + 2, ...items.map((x) => x.t.predicted_final + (x.t.band_final || 0))), 10);
  const py = (v) => T + (1 - Math.max(0, v) / ym) * (H - T - B), bw = (W - L - R) / items.length;
  let s = yAxis(L, R, W, py, ticksTo(ym), (v) => v.toFixed(0));
  [[S.cfg.ontime, RC.ok], [S.cfg.crit, RC.crit]].forEach(([v, c]) => (s += `<line x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}" stroke="${c}" stroke-dasharray="6 5"/>`));
  items.forEach(({ t, status }, i) => {
    const x = L + i * bw + bw * 0.18, w = bw * 0.64, v = t.predicted_final, y = py(v), b = t.band_final || 0;
    s += `<rect x="${x}" y="${y}" width="${w}" height="${py(0) - y}" fill="${RSTAT[status]}" rx="3"/>`;
    s += `<line x1="${x + w / 2}" x2="${x + w / 2}" y1="${py(v + b)}" y2="${py(v - b)}" stroke="${RC.ink}" stroke-width="1.5"/>`;
    s += tx(x + w / 2, py(v + b) - 6, (v > 0 ? "+" : "") + v.toFixed(1), `font-size="13" font-weight="700" text-anchor="middle" fill="${RC.ink}"`);
    s += tx(x + w / 2, H - B + 20, t.train_no, `font-size="13" font-weight="700" text-anchor="middle" fill="${RC.ink}"`);
    s += tx(x + w / 2, H - B + 38, t.type, `font-size="11" text-anchor="middle" fill="${RC.muted}"`);
  });
  s += tx(L, 14, "minutes late at final stop (bar), +/- measured error (line); dashed: on-time and critical limits", `font-size="12" fill="${RC.muted}"`);
  return svgWrap(W, H, s);
}

function svgToPng(svg) {
  return new Promise((res, rej) => {
    const img = new Image(), m = svg.match(/width="(\d+)" height="(\d+)"/);
    img.onload = () => {
      const c = document.createElement("canvas"); c.width = +m[1] * 2; c.height = +m[2] * 2;
      const g = c.getContext("2d"); g.scale(2, 2); g.drawImage(img, 0, 0);
      res({ url: c.toDataURL("image/jpeg", 0.9), w: +m[1], h: +m[2] });
    };
    img.onerror = () => rej(new Error("chart could not be drawn"));
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  });
}

function loadJsPDF() {
  if (window.jspdf) return Promise.resolve(window.jspdf.jsPDF);
  return new Promise((res, rej) => {
    const s = document.createElement("script"); s.src = "/static/vendor/jspdf.umd.min.js";
    s.onload = () => res(window.jspdf.jsPDF); s.onerror = () => rej(new Error("PDF library could not be loaded"));
    document.head.appendChild(s);
  });
}

/* ------------------------------------------------------------------ PDF */
async function reportPDF() {
  const jsPDF = await loadJsPDF(), D = insightData();
  const doc = new jsPDF({ unit: "mm", format: "a4" }), PW = 210, PH = 297, M = 14, CW = PW - 2 * M;
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  let y = M;
  const color = (h) => doc.setTextColor(...hex(h));
  const text = (s, x, yy, o = {}) => doc.text(ascii(s), x, yy, o);
  const need = (h) => { if (y + h > PH - 16) { doc.addPage(); y = M; } };
  const h2 = (s, sub) => { need(16); doc.setFont("helvetica", "bold"); doc.setFontSize(12.5); color(RC.ink); text(s, M, y + 5);
    if (sub) { doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); color(RC.muted);
      const ls = doc.splitTextToSize(ascii(sub), CW); ls.forEach((l, k) => text(l, M, y + 10 + k * 3.8)); y += 13 + (ls.length - 1) * 3.8; } else y += 9; };
  const section = async (title, sub, svg) => { const p = await svgToPng(svg), h = (CW * p.h) / p.w; need(h + 18); h2(title, sub);
    doc.addImage(p.url, "JPEG", M, y, CW, h); y += h + 5; };
  const table = (cols, rows, widths, opt = {}) => {
    const rh = 6.2, fs = opt.fs || 8;
    const head = () => { doc.setFillColor(...hex(RC.navy)); doc.rect(M, y, CW, rh + 0.6, "F"); doc.setFont("helvetica", "bold"); doc.setFontSize(fs); doc.setTextColor(255, 255, 255);
      let x = M; cols.forEach((c, i) => { text(c, x + 1.8, y + 4.3); x += widths[i]; }); y += rh + 0.6; };
    need(rh * 3); head();
    rows.forEach((r, k) => {
      if (y + rh > PH - 16) { doc.addPage(); y = M; head(); }
      if (k % 2) { doc.setFillColor(246, 247, 249); doc.rect(M, y, CW, rh, "F"); }
      doc.setFont("helvetica", "normal"); doc.setFontSize(fs);
      let x = M; r.forEach((c, i) => { const cell = typeof c === "object" && c ? c : { v: c };
        color(cell.c || RC.ink); if (cell.b) doc.setFont("helvetica", "bold");
        text(doc.splitTextToSize(ascii(cell.v ?? ""), widths[i] - 3)[0] || "", x + 1.8, y + 4.3); doc.setFont("helvetica", "normal"); x += widths[i]; });
      y += rh;
    });
    y += 5;
  };

  // header band
  doc.setFillColor(...hex("#0b1430")); doc.rect(0, 0, PW, 30, "F");
  doc.setFillColor(...hex(RC.red)); doc.rect(0, 30, PW, 1.4, "F");
  doc.setFont("helvetica", "bold"); doc.setFontSize(17); doc.setTextColor(255, 255, 255);
  text("Daily delay report", M, 13);
  doc.setFont("helvetica", "normal"); doc.setFontSize(9.5); doc.setTextColor(214, 219, 231);
  text(`Colombo Fort to Rambukkana  |  ${dateTxt(S.date, { weekday: "long", day: "numeric", month: "long", year: "numeric" })}  |  at ${hm(nowMin())}${S.clock.mode === "demo" ? " (demo clock)" : ""}`, M, 20.5);
  text("GATv2-GRU delay forecasts (the model predicts the departure delay at each stop)", M, 26);
  y = 38;

  // KPI tiles
  const tiles = [["Trains today", String(D.tr.length), `${D.fc.length} with forecast`],
    ["On time", String(D.n.ok), `up to ${S.cfg.ontime} min late`, RC.ok], ["Delayed", String(D.n.warn), `over ${S.cfg.ontime}, under ${S.cfg.crit} min`, RC.warn],
    ["Critical", String(D.n.crit), `${S.cfg.crit} min or more`, RC.crit],
    ["Average delay", D.avg === null ? "-" : `${num(D.avg)} min`, "at final stop"],
    ["Punctuality", D.todayP === null ? "-" : `${D.todayP}%`, D.fc.length ? `${D.n.ok} of ${D.fc.length} on time` : "no forecasts yet"],
    ["Most delayed", D.worst ? D.worst.train_no : "-", D.worst ? `${num(D.worst.predicted_final)} min at ${D.worst.terminus}` : "awaiting departures"],
    ["Forecast margin", D.margin === null ? "-" : `+/-${num(D.margin)} min`, "avg test error at final stops"]];
  const tw = (CW - 3 * 3) / 4, th = 19;
  tiles.forEach(([k, v, sub, c], i) => {
    const x = M + (i % 4) * (tw + 3), yy = y + Math.floor(i / 4) * (th + 3);
    doc.setDrawColor(...hex(RC.grid)); doc.setFillColor(250, 250, 251); doc.roundedRect(x, yy, tw, th, 1.5, 1.5, "FD");
    doc.setFillColor(...hex(c || RC.navy)); doc.rect(x, yy, 1.2, th, "F");
    doc.setFont("helvetica", "normal"); doc.setFontSize(7.5); color(RC.muted); text(k.toUpperCase(), x + 4, yy + 5);
    doc.setFont("helvetica", "bold"); doc.setFontSize(13); color(RC.ink); text(v, x + 4, yy + 12);
    doc.setFont("helvetica", "normal"); doc.setFontSize(7); color(RC.muted); text(doc.splitTextToSize(ascii(sub), tw - 6)[0], x + 4, yy + 16.5);
  });
  y += 2 * th + 3 + 7;

  await section("Predicted delay at the final stop", "Forecast from the Colombo Fort departure delay, updated after a main-station report. Predicted arrival = scheduled time at the final stop + predicted delay.", chartTrains(D));
  h2("Trains today");
  table(["Train", "Type", "To", "Departs", "S1 / latest report", "Final stop delay", "Pred. arrival", "Status"],
    D.trains.map(({ t, s1, upd, arrival, status }) => [{ v: t.train_no, b: 1 }, t.type, t.terminus, t.sched_start,
      s1 === null ? "-" : `${num(s1, 0)}${upd ? ` / ${num(upd.reported, 0)} at S${upd.seq}` : ""}`,
      t.has_forecast ? `${t.predicted_final > 0 ? "+" : ""}${num(t.predicted_final)} +/-${num(t.band_final)}` : "-",
      arrival === null ? "-" : hm(arrival), { v: status, c: RSTAT[status], b: 1 }]),
    [15, 23, 26, 16, 27, 30, 21, CW - 158]);

  const pages = doc.getNumberOfPages();
  for (let i = 1; i <= pages; i++) {
    doc.setPage(i); doc.setFont("helvetica", "normal"); doc.setFontSize(7.5); color(RC.muted);
    text(ascii(ruleText()), M, PH - 8);
    text(`Page ${i} of ${pages}`, PW - M, PH - 8, { align: "right" });
  }
  doc.save(`slrdf_report_${stamp()}.pdf`);
}

function bindReports() {
  const run = async (b, fn, label) => {
    const m = $("i-msg"); m.className = "msg"; b.disabled = true; b.textContent = "Preparing…";
    try { await fn(); } catch (e) { m.className = "msg err"; m.textContent = e.message; }
    b.disabled = false; b.textContent = label;
  };
  $("i-csv").onclick = () => run($("i-csv"), reportCSV, "Download CSV");
  $("i-pdf").onclick = () => run($("i-pdf"), reportPDF, "Download PDF");
}
bindReports();

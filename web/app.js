// Page logic. Mirrors csa/analyzer.py: Analyzer.analyze for one review and
// Analyzer.analyze_frame for a CSV.
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const COLORS = { negative: "var(--neg)", neutral: "var(--neu)", positive: "var(--pos)" };
  const pct = (x, d = 0) => (100 * x).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  let model = null;
  const status = $("#status");

  fetch("model.json")
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((m) => {
      model = new CSA.Model(m);
      status.textContent = `Model loaded: ${m.terms.length.toLocaleString()} word and two-word features, trained on 17,154 clothing reviews.`;
      analyzeOne();
    })
    .catch((e) => { status.textContent = "Could not load the model (" + e.message + ")."; status.classList.add("err"); });

  fetch("insights.json").then((r) => r.json()).then(drawDrivers).catch(() => { $("#drivers").hidden = true; });

  // ---- tabs
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
    $("#tab-one").hidden = b.dataset.tab !== "one";
    $("#tab-many").hidden = b.dataset.tab !== "many";
  }));

  // ---- one review
  const box = $("#review");
  let timer = null;
  box.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(analyzeOne, 180); });
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => { box.value = c.dataset.ex; analyzeOne(); }));

  function analyzeOne() {
    if (!model) return;
    const text = box.value;
    if (!text.trim()) { $("#one-out").hidden = true; return; }
    const res = model.analyze(text);
    $("#one-out").hidden = false;

    const lab = $("#label");
    lab.textContent = res.label;
    lab.className = "label " + res.label;

    $("#probs").innerHTML = model.classes.map((c) =>
      `<div class="prow"><span>${c}</span><div class="bar"><i style="width:${pct(res.probs[c], 1)};background:${COLORS[c]}"></i></div><span class="num">${pct(res.probs[c])}</span></div>`
    ).join("");

    $("#marked").innerHTML = markClauses(CSA.normalize(text), res.aspects);
    const tb = $("#aspects tbody");
    tb.innerHTML = res.aspects.map((a) =>
      `<tr><td>${a.aspect}</td><td>${esc(a.clause)}</td><td class="num">${a.score.toFixed(2)}</td><td><span class="pill ${a.polarity}">${a.polarity}</span></td></tr>`
    ).join("");
    $("#aspects").hidden = !res.aspects.length;
    $("#no-aspects").hidden = !!res.aspects.length;

    $("#why").innerHTML = model.contributions(text, res.label).map((t) =>
      `<li>${esc(t.term)}<span>+${t.weight.toFixed(2)}</span></li>`).join("") || "<li>no known words</li>";
  }

  // highlight each aspect clause once, coloured by the most extreme score it got
  function markClauses(text, aspects) {
    const byClause = new Map();
    for (const a of aspects) {
      const prev = byClause.get(a.clause);
      if (!prev || Math.abs(a.score) > Math.abs(prev.score)) byClause.set(a.clause, { ...a, names: [] });
      byClause.get(a.clause).names.push(a.aspect);
    }
    let out = "", pos = 0;
    for (const [clause, a] of byClause) {
      const i = text.indexOf(clause, pos);
      if (i < 0) continue;
      out += esc(text.slice(pos, i)) +
        `<mark class="${a.polarity}" title="${[...new Set(a.names)].join(", ")}: ${a.score.toFixed(2)}">${esc(clause)}</mark>`;
      pos = i + clause.length;
    }
    return out + esc(text.slice(pos));
  }

  // ---- CSV
  let rows = null, header = null;

  function parseCSV(s) {
    const out = [];
    let row = [], f = "", q = false;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (q) {
        if (c === '"') { if (s[i + 1] === '"') { f += '"'; i++; } else q = false; }
        else f += c;
      } else if (c === '"') q = true;
      else if (c === ",") { row.push(f); f = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && s[i + 1] === "\n") i++;
        row.push(f); f = "";
        if (row.length > 1 || row[0] !== "") out.push(row);
        row = [];
      } else f += c;
    }
    if (f !== "" || row.length) { row.push(f); out.push(row); }
    return out;
  }

  function loadCSV(text) {
    const all = parseCSV(text.replace(/^\ufeff/, ""));
    if (all.length < 2) { $("#many-out").hidden = false; $("#many-out").innerHTML = "<p class='muted'>That file has no data rows.</p>"; return; }
    header = all[0].map((h) => h.trim());
    rows = all.slice(1);
    // first pattern that matches any column wins, so "text" beats "review_id"
    const guess = (...res) => {
      for (const re of res) { const i = header.findIndex((h) => re.test(h)); if (i >= 0) return i; }
      return -1;
    };
    let ti = guess(/^(review[ _]?)?text$/i, /^(review|comment|body|content|feedback)$/i, /text|body|comment/i);
    if (ti < 0) {
      // fall back to the column with the longest average cell
      const avg = header.map((_, j) => rows.slice(0, 200).reduce((s, r) => s + (r[j] || "").length, 0));
      ti = avg.indexOf(Math.max(...avg));
    }
    const opts = (none) => (none ? '<option value="-1">(none)</option>' : "") + header.map((h, i) => `<option value="${i}">${esc(h)}</option>`).join("");
    $("#col-text").innerHTML = opts(false);
    $("#col-text").value = ti;
    $("#col-group").innerHTML = opts(true);
    $("#col-group").value = guess(/department|category|class|group/i, /product|sku/i);
    $("#col-rating").innerHTML = opts(true);
    $("#col-rating").value = guess(/^rating$/i, /stars?|rating|score/i);
    $("#cols").hidden = false;
    runBatch();
  }

  $("#csv").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = () => loadCSV(r.result);
    r.readAsText(f);
  });
  $("#sample").addEventListener("click", () => fetch("sample_reviews.csv").then((r) => r.text()).then(loadCSV));
  $("#run").addEventListener("click", runBatch);

  function runBatch() {
    if (!model || !rows) return;
    const out = $("#many-out");
    out.hidden = false;
    out.innerHTML = "<p class='muted'>Scoring...</p>";
    setTimeout(() => {
      const t0 = performance.now();
      const res = analyzeFrame(+$("#col-text").value, +$("#col-group").value, +$("#col-rating").value);
      res.ms = performance.now() - t0;
      out.innerHTML = renderBatch(res);
      const dl = out.querySelector("#dl");
      if (dl) dl.addEventListener("click", () => download(toMarkdown(res)));
    }, 20);
  }

  function analyzeFrame(ti, gi, ri) {
    const NEG = model.negT;
    const data = rows.map((r) => ({ text: (r[ti] || "").trim(), group: gi >= 0 ? r[gi] : null, rating: ri >= 0 ? parseFloat(r[ri]) : NaN }))
      .filter((d) => d.text.length > 0);
    const n = data.length;
    const sent = { negative: 0, neutral: 0, positive: 0 };
    const neg = [], pos = [];
    data.forEach((d, i) => {
      const p = model.predict(d.text);
      d.pred = p.label; d.probs = p.probs;
      sent[p.label]++;
      for (const a of model.aspects(d.text)) {
        if (a.score <= -NEG) neg.push({ row: i, ...a });
        else if (a.score >= NEG) pos.push({ row: i, ...a });
      }
    });
    for (const k in sent) sent[k] /= Math.max(1, n);

    const uniq = (arr, a) => new Set(arr.filter((x) => x.aspect === a).map((x) => x.row)).size;
    const aspects = model.aspectNames.map((a) => {
      const nn = uniq(neg, a), np = uniq(pos, a);
      const ex = neg.filter((x) => x.aspect === a).sort((x, y) => x.score - y.score).slice(0, 3).map((x) => x.clause);
      return { aspect: a, negative_share: nn / n, positive_share: np / n, net: (np - nn) / Math.max(1, np + nn), examples: ex, hits: nn + np };
    }).filter((a) => a.hits > 0).sort((x, y) => y.negative_share - x.negative_share);

    let groups = null;
    if (data.some((d) => d.group !== null)) {
      groups = {};
      data.forEach((d, i) => {
        const g = (groups[d.group] = groups[d.group] || { reviews: 0, negatives: 0, rows: new Set() });
        g.reviews++; if (d.pred === "negative") g.negatives++; g.rows.add(i);
      });
      for (const [k, g] of Object.entries(groups)) {
        const counts = {};
        neg.filter((x) => g.rows.has(x.row)).forEach((x) => (counts[x.aspect] = (counts[x.aspect] || 0) + 1));
        const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
        groups[k] = { reviews: g.reviews, negative_rate: g.negatives / g.reviews, top_complaint: top ? top[0] : null };
      }
    }

    let mismatch = null;
    if (data.some((d) => !isNaN(d.rating))) {
      mismatch = data.filter((d) => (d.rating >= 4 && d.probs.negative >= 0.6) || (d.rating <= 2 && d.probs.positive >= 0.6)).slice(0, 20);
    }
    return { reviews: n, sentiment: sent, aspects, groups, mismatch };
  }

  function renderBatch(res) {
    if (!res.reviews) return "<p class='muted'>No non-empty text in that column.</p>";
    const s = res.sentiment;
    let h = `<p class="muted small">${res.reviews.toLocaleString()} reviews scored in ${res.ms < 1000 ? Math.max(1, Math.round(res.ms)) + " ms" : (res.ms / 1000).toFixed(1) + " s"}.</p>`;
    h += `<div class="split">${model.classes.map((c) => s[c] > 0 ? `<div style="width:${pct(s[c], 2)};background:${COLORS[c]}">${s[c] > 0.07 ? pct(s[c]) : ""}</div>` : "").join("")}</div>`;
    h += `<div class="legend">${model.classes.map((c) => `<span><i style="background:${COLORS[c]}"></i>${c} ${pct(s[c], 1)}</span>`).join("")}</div>`;

    if (res.aspects.length) {
      const mx = Math.max(...res.aspects.map((a) => Math.max(a.negative_share, a.positive_share)));
      h += `<div class="block"><h3>Complaints and praise by aspect</h3><p class="muted small">Share of reviews with at least one negative (left) or positive (right) clause about each aspect. Sorted by complaints.</p>`;
      h += `<div class="arow ahead"><span></span><span class="l">complaints</span><span>praise</span></div>`;
      for (const a of res.aspects) {
        h += `<div class="arow"><span>${a.aspect}</span>
          <div class="half l"><i style="width:${(80 * a.negative_share / mx).toFixed(1)}%;background:var(--neg)"></i><span class="num">${pct(a.negative_share, 1)}</span></div>
          <div class="half"><i style="width:${(80 * a.positive_share / mx).toFixed(1)}%;background:var(--pos)"></i><span>${pct(a.positive_share, 1)}</span></div></div>`;
      }
      h += `</div>`;
      const withEx = res.aspects.filter((a) => a.examples.length).slice(0, 4);
      if (withEx.length) {
        h += `<div class="block"><h3>The worst clause for each top complaint</h3>`;
        for (const a of withEx) h += `<p class="lbl" style="margin-top:14px">${a.aspect}</p>` + a.examples.map((e) => `<p class="quote">${esc(e)}</p>`).join("");
        h += `</div>`;
      }
    }

    if (res.groups) {
      const g = sortedGroups(res.groups).slice(0, 15);
      h += `<div class="block"><h3>By group</h3><table class="tbl"><thead><tr><th>group</th><th class="num">reviews</th><th class="num">negative</th><th>top complaint</th></tr></thead><tbody>`;
      h += g.map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.reviews}</td><td class="num">${pct(v.negative_rate, 1)}</td><td>${v.top_complaint || "-"}</td></tr>`).join("");
      h += `</tbody></table></div>`;
    }

    if (res.mismatch) {
      h += `<div class="block"><h3>Stars and text disagree</h3><p class="muted small">4-5 stars with P(negative) at least 0.6, or 1-2 stars with P(positive) at least 0.6. In the clothing data these were worth reading: high-star reviews that read negative were recommended 85% of the time, against 99% for high-star reviews overall.</p>`;
      h += res.mismatch.length
        ? `<table class="tbl"><thead><tr><th class="num">stars</th><th>text</th><th>model says</th></tr></thead><tbody>` +
          res.mismatch.map((d) => `<tr><td class="num">${d.rating}</td><td>${esc(d.text.length > 240 ? d.text.slice(0, 240) + "..." : d.text)}</td><td><span class="pill ${d.pred}">${d.pred}</span></td></tr>`).join("") + `</tbody></table>`
        : `<p class="muted">None in this file.</p>`;
      h += `</div>`;
    }
    h += `<p style="margin-top:26px"><button id="dl" class="ghost">Download report (markdown)</button></p>`;
    return h;
  }

  // pandas groupby sorts keys, then report.py sorts by negative rate (stable)
  function sortedGroups(groups) {
    return Object.entries(groups)
      .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
      .sort((a, b) => b[1].negative_rate - a[1].negative_rate);
  }

  // same layout as csa/report.py
  function toMarkdown(res) {
    const p1 = (x) => pct(x, 1);
    const s = res.sentiment;
    const L = ["# Review report", "", `${res.reviews.toLocaleString("en-US")} reviews analysed.`, "",
      "## Overall", "", `Predicted positive ${p1(s.positive)}, neutral ${p1(s.neutral)}, negative ${p1(s.negative)}.`, ""];
    if (res.aspects.length) {
      L.push("## Aspects, most complained about first", "",
        "| aspect | reviews with a complaint | reviews with praise | net |", "|---|---|---|---|");
      for (const a of res.aspects) L.push(`| ${a.aspect} | ${p1(a.negative_share)} | ${p1(a.positive_share)} | ${a.net >= 0 ? "+" : ""}${a.net.toFixed(2)} |`);
      L.push("");
      for (const a of res.aspects.slice(0, 3)) {
        if (!a.examples.length) continue;
        L.push(`What people say about ${a.aspect}:`, "", ...a.examples.map((e) => `- "${e}"`), "");
      }
    }
    if (res.groups) {
      L.push("## By group", "", "| group | reviews | predicted negative | top complaint |", "|---|---|---|---|");
      sortedGroups(res.groups).forEach(([k, g]) => L.push(`| ${k} | ${g.reviews.toLocaleString("en-US")} | ${p1(g.negative_rate)} | ${g.top_complaint || "-"} |`));
      L.push("");
    }
    if (res.mismatch && res.mismatch.length) {
      L.push("## Stars and text disagree", "",
        "These reviews have a star rating that does not match what the text says. Worth reading by hand.", "");
      res.mismatch.slice(0, 10).forEach((d) =>
        L.push(`- ${d.rating} stars, text reads ${d.pred}: "${d.text.slice(0, 160)}${d.text.length > 160 ? "..." : ""}"`));
      L.push("");
    }
    return L.join("\n");
  }

  function download(md) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
    a.download = "review_report.md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ---- findings: driver chart from reports/insights.json
  function drawDrivers(d) {
    const rows = d.drivers.slice().sort((a, b) => b.ame - a.ame);
    // axis from min(0, lowest CI) so an interval that crosses zero stays inside the track
    const lo = Math.min(0, ...rows.map((r) => r.ame_lo));
    const hi = Math.max(...rows.map((r) => r.ame_hi));
    const span = hi - lo;
    const x = (v) => (100 * (v - lo) / span).toFixed(2) + "%";
    const w = (v) => (100 * v / span).toFixed(2) + "%";
    $("#drivers").innerHTML =
      `<div class="drow ahead"><span>complaint</span><span>change in P(not recommend)</span><span class="num">effect</span><span class="num">in reviews</span></div>` +
      rows.map((r) => `<div class="drow"><span>${r.aspect}</span>
        <div class="dtrack">${lo < 0 ? `<div class="d-zero" style="left:${x(0)}"></div>` : ""}
          <div class="d-bar" style="left:${x(0)};width:${w(r.ame)}"></div>
          <div class="d-ci" style="left:${x(r.ame_lo)};width:${w(r.ame_hi - r.ame_lo)}"></div></div>
        <span class="num">+${(100 * r.ame).toFixed(1)}</span>
        <span class="num">${pct(r.prevalence, 1)}</span></div>`).join("");
  }
})();

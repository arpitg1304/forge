"use strict";
const app = document.getElementById("app");
const fmt = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
const bar = (name, n, max, label) =>
  `<div class="bar"><span>${name}</span><i><b style="width:${(100 * n) / max}%"></b></i><strong>${label}</strong></div>`;
const percent = (x) => (x == null ? "N/A" : fmt(100 * x) + "%");
const options = (values) => values.map((v) => `<option>${v}</option>`).join("");
const { gates, scale, speed, ingest, quality } = results;
app.innerHTML = `
<div class="kicker">Apple M5 Pro · 64 GiB · December 2026</div>
<h1>Curation benchmarks</h1>
<p>Explore recorded runs on one laptop. Change a cutoff to see which known copies survive, or compare the cost of larger catalogs.</p>
<div class="cards">
<a class="panel" href="#ingest"><span>DROID · Hub ingest ↘</span><strong>95,658 episodes</strong><span>3.34 GB of HTTP response data</span></a>
<a class="panel" href="#scale"><span>Synthetic · Exact dedup ↘</span><strong>1 million vectors</strong><span>277.46 seconds · 128 dimensions</span></a>
<a class="panel" href="#speed"><span>DROID · Vision embedding ↘</span><strong>11.42 images/s</strong><span>Experimental FP16 · Check repeatability</span></a></div>
<section class="panel experiment"><div class="kicker">01 / Controlled copies</div><h2>When do different takes look alike?</h2>
<p>Each test uses 12 held-out demonstrations, five query variants per take and 660 different-take comparisons. Compare visual retrieval alone with a second check for matching robot states.</p>
<div class="actions"><label>Dataset<select id="dataset"><option value="aloha_static_coffee">ALOHA · Coffee</option><option value="droid_100">DROID · Exterior 1</option></select></label>
<label>Visual cutoff<select id="threshold">${options(Object.keys(gates.droid_100).reverse())}</select></label></div>
<div class="twins" id="comparison" aria-live="polite"></div>
<p class="info">Copied videos share synchronized states with their originals. Independent recordings can behave differently. <a href="https://arpitg1304.github.io/forge/reports/curation_cpu.html#motion-verification">Read the experiment →</a></p></section>
<div class="twins">
<section class="panel experiment" id="ingest"><div class="kicker">02 / Real data</div><h2>Streaming DROID</h2>
<label>Metric<select id="transfer"><option>HTTP response bodies</option><option>Elapsed time</option><option>Registered episodes</option></select></label>
<div id="transferChart"></div><p class="info">Overlapping source samples. The full run registered 95,562 episodes and skipped 96 matching hashes, with no observed video opens. Bytes exclude headers and TLS.</p></section>
<section class="panel experiment" id="scale"><div class="kicker">03 / Synthetic data</div><h2>Exact deduplication</h2>
<label>Metric<select id="metric"><option>Elapsed time</option><option>Peak process memory</option></select></label>
<div id="scaling"></div><p class="info">CPU · 128 dimensions · 0.97 cutoff. All 500 planted pairs recovered with no extra matches at every scale. Sparse output. The largest run overlapped other work.</p></section></div>
<div class="twins">
<section class="panel experiment" id="speed"><div class="kicker">04 / Apple Metal</div><h2>Embedding throughput</h2>
<p>100 DROID episodes · 1,113 images · 0.15 Hz</p>
${Object.entries(speed)
  .map(([k, v]) => bar(k.toUpperCase(), v, 12, fmt(v) + " img/s"))
  .join("")}
<p class="info">Model loading and ingest excluded. At a 0.90 cutoff, two FP16 runs disagreed on 39 of 4,950 pairs. Keep FP32 as the reference. <a href="https://arpitg1304.github.io/forge/reports/curation_cpu.html#repeatability-limitation">Repeatability notes →</a></p></section>
<section class="panel experiment" id="quality"><div class="kicker">05 / Injected faults</div><h2>Quality checks</h2>
<label>Signal or frame defect<select id="defect">${Object.keys(quality["15"])
  .map((k) => `<option value="${k}">${k.replaceAll("_", " ")}</option>`)
  .join("")}</select></label><div id="faults"></div>
<p class="info" id="faultNote"></p><a href="quality.html">Inspect individual faults →</a></section></div>
<div class="actions experiment"><a class="primary" href="https://arpitg1304.github.io/forge/reports/curation_cpu.html">Full report →</a><a class="control" href="https://github.com/arpitg1304/forge/releases/download/v0.2.0/forge-curation-m5-pro-2026-12-24.zip">Download data ↓</a><a class="control" href="https://github.com/arpitg1304/forge/tree/main/bench">Reproduce the runs ↗</a></div>`;
const el = (id) => document.getElementById(id);
function render() {
  const data = gates[el("dataset").value][el("threshold").value];
  el("comparison").innerHTML = ["visual", "verified"]
    .map((k, i) => {
      const r = data[k];
      return `<div><h3>${i ? "Visual + motion" : "Visual only"}</h3>${bar("Correct", r.tp, 60, r.tp + " / 60")}${bar("False hits", r.fp, 660, r.fp + " / 660")}<div class="spread"><span>Precision <b>${percent(r.precision)}</b></span><span>Recall <b>${percent(r.recall)}</b></span></div></div>`;
    })
    .join("");
  const m = el("metric").selectedIndex + 1,
    t = [2, 1, 3][el("transfer").selectedIndex];
  el("scaling").innerHTML = scale
    .map((r) =>
      bar(
        fmt(r[0]),
        r[m],
        scale.at(-1)[m],
        m === 1 ? fmt(r[m]) + " s" : fmt(Math.round(r[m] / 1048576)) + " MiB",
      ),
    )
    .join("");
  el("transferChart").innerHTML = ingest
    .map((r) =>
      bar(
        fmt(r[0]),
        r[t],
        ingest.at(-1)[t],
        t === 2
          ? fmt(Math.round(r[t] / 1e6)) + " MB"
          : fmt(r[t]) + (t === 1 ? " s" : ""),
      ),
    )
    .join("");
  const fault = el("defect").value;
  let missing = 0,
    clean = 0;
  el("faults").innerHTML = Object.entries(quality)
    .map(([fps, v]) => {
      const r = v[fault];
      missing += r.unavailable || 0;
      clean += r.clean_flags;
      return bar(
        fps + " fps",
        r.detected,
        10,
        r.unavailable === 10 ? "Unavailable" : r.detected + " / 10",
      );
    })
    .join("");
  el("faultNote").textContent =
    `Detections in ten synthetic trials per rate. ${clean} clean controls flagged. ${missing} trials unavailable. These checks do not measure field accuracy.`;
}
el("defect").value = "stuck_joint_candidate/partial";
app.addEventListener("change", render);
render();

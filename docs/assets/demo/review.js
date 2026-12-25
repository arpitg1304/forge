"use strict";
const app = document.getElementById("app");
const { episodes, pairs } = catalog;
const guide = document.body.dataset.page === "curation";
const params = new URLSearchParams(location.search);
let selected = episodes[Number(params.get("episode") ?? 93)]
  ? Number(params.get("episode") ?? 93)
  : 93;
let view = "corpus",
  step = 0,
  moment = 1,
  pairIndex = 0,
  cutoff = 0.95,
  query = "",
  filter = "all";
const labels = ["approved", "held", "rejected"];
const key = "forge.droid100.review.v1";
let choices = {},
  persistent = true;
function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(key) || "{}");
    choices = Object.fromEntries(
      Object.entries(saved).filter(
        ([i, v]) => Number.isInteger(+i) && episodes[i] && labels.includes(v),
      ),
    );
  } catch {
    persistent = false;
  }
}
load();
function save() {
  try {
    localStorage.setItem(key, JSON.stringify(choices));
  } catch {
    persistent = false;
  }
}
window.addEventListener("storage", (e) => {
  if (e.key === key) {
    load();
    render();
  }
});
const esc = (x) =>
  String(x)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const num = (i) => String(i).padStart(3, "0");
const title = (i) => esc(episodes[i].task || "No recorded instruction");
const btn = (act, text, on = false, extra = "") =>
  `<button type="button" data-act="${act}" aria-pressed="${on}" class="${extra}">${text}</button>`;
const shot = (i, m = 1) =>
  `<div role="img" aria-label="DROID episode ${num(i)}, exterior frame ${episodes[i].samples[m]}" class="shot" style="--x:${((i % 10) * 100) / 9}%;--y:${(Math.floor(i / 10) * 100) / 9}%;background-image:url(assets/demo/frames-${m}.webp)"></div>`;
const fmt = (n) => Number(n).toFixed(2);
function plot(i) {
  const row = episodes[i],
    colors = ["#82aaff", "#52e5bd", "#ffbc68"];
  const paths = row.state.map((values, k) => {
    const lo = Math.min(...values),
      span = Math.max(...values) - lo || 1;
    const pts = values
      .map((v, j) =>
        [j * 10, (82 - ((v - lo) / span) * 72).toFixed(1)].join(","),
      )
      .join(" ");
    return `<polyline fill="none" stroke="${colors[k]}" stroke-width="1.8" vector-effect="non-scaling-stroke" points="${pts}"/>`;
  });
  return `<div class="trace"><svg role="img" aria-label="First three recorded robot state channels, scaled independently" viewBox="0 0 630 92" preserveAspectRatio="none">${paths.join("")}<path d="M${(row.samples[moment] / (row.frames - 1)) * 630} 0v92" stroke="#fff" stroke-dasharray="4 3"/></svg></div><div class="legend">${colors.map((c, k) => `<span style="color:${c}">● State ${k}</span>`).join("")}<span>Individually scaled</span></div>`;
}
const scrub = () =>
  `<div class="frames">${["15% · Start", "50% · Middle", "85% · End"].map((l, i) => btn("frame:" + i, l, i === moment)).join("")}</div>`;
function decisions(i) {
  return `<div class="actions">${["Keep", "Hold", "Reject"].map((v, k) => btn("mark:" + i + ":" + k, v, choices[i] === labels[k])).join("")}${choices[i] ? btn("undo:" + i, "Undo") : ""}</div>`;
}
function episode(i, compare = false) {
  const e = episodes[i];
  return `<article class="episode panel"><div class="spread"><span class="kicker">EP ${num(i)} · ${(e.frames / 15).toFixed(1)} s</span><b class="score">${fmt(e.score)} / 10</b></div>
 <h3>${title(i)}</h3>
 <div class="still">${shot(i, moment)}<span>EXT 01 &nbsp; · &nbsp; #${e.samples[moment]}</span></div>
 ${compare ? "" : scrub()}
 ${plot(i)}
 <p class="info">Flags &nbsp; <b>${e.flags.map(esc).join(" · ") || "None"}</b><br>Catalog &nbsp; <b>${e.label}</b> ${esc(e.reason || "")}</p>
 ${decisions(i)}
 ${compare ? "" : btn("similar:" + i, "Compare closest match →", false, "link")}</article>`;
}
function list() {
  const items = episodes
    .map((e, i) => i)
    .filter((i) => {
      const e = episodes[i];
      return (
        (filter === "all" ||
          e.label === filter ||
          (filter === "flagged" && e.flags.length) ||
          (filter === "mine" && choices[i])) &&
        [num(i), e.task, e.reason, ...e.flags]
          .join(" ")
          .toLowerCase()
          .includes(query.toLowerCase().trim())
      );
    });
  return `<div class="spread info"><span>${items.length} episodes</span><span>Quality ↓</span></div><div class="items">${
    items
      .sort((a, b) => episodes[b].score - episodes[a].score)
      .map(
        (i) =>
          `<button class="entry" data-act="select:${i}" aria-pressed="${i === selected}">${shot(i)}<span><small>EP ${num(i)} · ${choices[i] ? "You: " + choices[i] : episodes[i].label}</small>${title(i)}</span><b>${fmt(episodes[i].score)}</b></button>`,
      )
      .join("") || "<p>No matches. Clear the search or change the filter.</p>"
  }</div>`;
}
function corpus() {
  return `<div class="work"><aside class="panel"><div class="filters"><input id="search" type="search" aria-label="Search episodes" placeholder="Task, flag or episode" value="${esc(query)}"><select id="filter" aria-label="Filter catalog">${Object.entries(
    {
      all: "All episodes",
      approved: "Approved",
      rejected: "Rejected",
      flagged: "Flagged",
      mine: "My review",
    },
  )
    .map(
      ([k, v]) =>
        `<option value="${k}" ${filter === k ? "selected" : ""}>${v}</option>`,
    )
    .join(
      "",
    )}</select></div><div id="list">${list()}</div></aside><div id="detail">${episode(selected)}</div></div>`;
}
function compare(a, b, score) {
  return `<div class="spread pairhead"><b>Visual cosine · ${score.toFixed(4)}</b>${scrub()}</div><div class="twins">${episode(a, true)}${episode(b, true)}</div>`;
}
function candidates() {
  const matches = pairs.filter((p) => p[2] >= cutoff);
  pairIndex = Math.min(pairIndex, Math.max(0, matches.length - 1));
  return `<div class="panel spread"><label>Minimum cosine &nbsp; <output id="value">${fmt(cutoff)}</output><input id="cutoff" type="range" min="90" max="99" value="${Math.round(cutoff * 100)}"></label><div class="actions">${matches.length > 1 ? btn("prev", "← Previous") : ""}<b>${matches.length ? pairIndex + 1 : 0} / ${matches.length} pairs</b>${matches.length > 1 ? btn("next", "Next →") : ""}</div></div>
 <p class="info">Best shared camera across 4,950 comparisons. These recomputed scores differ from the original catalog policy. Similarity alone cannot confirm a copy.</p>
 ${matches.length ? compare(...matches[pairIndex]) : '<div class="panel">No pairs at this threshold. Try 0.95 or lower.</div>'}`;
}
function selection() {
  const ids = Object.keys(choices);
  const counts = labels.map(
    (l) => episodes.filter((e, i) => (choices[i] || e.label) === l).length,
  );
  const preview = labels
    .map((l, i) => `<span><b>${counts[i]}</b> ${l}</span>`)
    .join("");
  return `<article class="panel"><h2>Your review</h2><p>Preview with your changes applied to the saved labels</p><div class="summary-strip">${preview}</div><p>${ids.length} of 100 reviewed. Download one Forge selection per label. Only your decisions are exported. IDs refer to the <a href="https://github.com/arpitg1304/forge/tree/main/forge/catalog/catalog_example_droid_100">bundled catalog</a>.</p>
 <div class="actions">${labels
   .map((l, k) => {
     const n = ids.filter((i) => choices[i] === l).length;
     return n
       ? btn("export:" + k, `↓ ${l} (${n})`)
       : `<span class="info">${l} (0)</span>`;
   })
   .join("")}</div>
 ${ids.map((i) => `<div class="reviewrow">${btn("select:" + i, "EP " + num(i) + " · " + title(i), false, "link")}<b>${choices[i]}</b>${btn("undo:" + i, "Undo")}</div>`).join("")}
 ${
   ids.length
     ? `<details><summary>Apply to a local copy</summary><p>Run from the source checkout. Set FILE to one downloaded selection. This writes labels only to a temporary catalog.</p><pre>demo=$(mktemp -d)
cp -R forge/catalog/catalog_example_droid_100 "$demo/catalog"
forge curate -c "$demo/catalog" --from "$FILE"</pre></details>` +
       btn("clear", "Reset my review")
     : "<p>Choose Keep, Hold or Reject on an episode to start.</p>"
 }</article>`;
}
const steps = [
  [
    "Ingest",
    "Start with a catalog",
    "These 100 DROID episodes already have quality scores, saved labels and embeddings. Browse the catalog here or build your own from a local copy of lerobot/droid_100.",
    'forge catalog init ./demo\nforge ingest "${DROID:?Set DROID to your local snapshot}" -c ./demo --limit 100',
  ],
  [
    "Check",
    "Find a signal worth checking",
    "The lowest-scoring take has two quality flags. Check the sampled state channels and the saved label. A flag points to a take worth inspecting.",
    'forge query "SELECT episode_id, overall_score, flags FROM v_latest_quality ORDER BY overall_score LIMIT 5" -c ./demo --format json',
  ],
  [
    "Search",
    "Find a similar take",
    "Pick a starting episode. Forge compares pooled SigLIP vectors from shared cameras. The browser uses precomputed matches. Local embedding requires media and model weights.",
    'forge embed -c ./demo --image-batch-size 12 --prefetch\nforge search --like "${EPISODE_ID:?Use an ID from step 2}" -c ./demo --top 5',
  ],
  [
    "Deduplicate",
    "Test the cutoff",
    "Move the slider from 0.95 to 0.97. Compare the images and state traces. How many pairs still qualify? The slider filters visual candidates only.",
    "forge catalog dedup -c ./demo --threshold 0.95",
  ],
  [
    "Curate",
    "Which take would you keep?",
    "Try Keep, Hold or Reject for each episode. In the CLI, the dry run below checks aligned robot states on a local dataset. These browser choices stay separate from that automated policy.",
    "forge curate -c ./demo --dedup 0.95 --verify-motion --dry-run",
  ],
  [
    "Review",
    "Take your decisions with you",
    "Download your labels or revisit a previous step to change them. The selection files use IDs from the bundled example. Fresh ingests assign new IDs.",
    "forge studio -c ./demo -o review.html",
  ],
];
function tour() {
  const [name, heading, desc, command] = steps[step];
  const i = episodes.findIndex(
    (e) => e.score === Math.min(...episodes.map((e) => e.score)),
  );
  const [near, sim] = episodes[selected].nearest;
  let content;
  if (step === 0)
    content = `<div class="twins">${[93, 69].map((i) => `<div class="panel">${shot(i)}<h3>${title(i)}</h3><span class="info">EP ${num(i)} · ${episodes[i].frames} frames · ${episodes[i].label}</span></div>`).join("")}</div>`;
  if (step === 1)
    content =
      episode(i, true) +
      scrub() +
      '<p><a href="quality.html">Compare a recording with four injected faults →</a></p>';
  if (step === 2)
    content =
      `<label>Reference episode <select id="seed">${[
        93,
        60,
        69,
        74,
        25,
        selected,
      ]
        .filter((i, n, arr) => arr.indexOf(i) === n)
        .map(
          (i) =>
            `<option value="${i}" ${i === selected ? "selected" : ""}>EP ${num(i)} · ${title(i)}</option>`,
        )
        .join("")}</select></label>` + compare(selected, near, sim);
  if (step === 3) content = candidates();
  if (step === 4) {
    const pair = pairs.filter((p) => p[2] >= cutoff)[pairIndex];
    content = pair
      ? compare(...pair)
      : '<div class="panel">No candidates at this cutoff. Go back to Deduplicate and lower the threshold.</div>';
  }
  if (step === 5) content = selection();
  const code = command.replaceAll("0.95", fmt(cutoff));
  return `<div class="steps">${steps.map(([name], i) => btn("step:" + i, i + 1 + " · " + name, step === i)).join("")}</div>
 <div class="guide"><div class="lesson"><div class="kicker">Step ${step + 1} / 6</div><h2>${heading}</h2><p>${desc}</p>
 <pre><code id="code">${esc(code)}</code></pre>${btn("copy", "Copy command")}
 <p class="info"><a href="index.html#quickstart">Install from source</a> · For the CLI, install the embed extra and set DROID to the local snapshot path.</p>
 <div class="actions">${step ? btn("step:" + (step - 1), "Back") : ""}${step === 5 ? '<a href="studio.html" class="primary">Open Studio →</a>' : btn("step:" + (step + 1), "Next · " + steps[step + 1][0] + " →", false, "primary")}</div></div><div class="exercise">${content}</div></div>`;
}
function render() {
  const old = app.querySelector(".items")?.scrollTop || 0;
  const active = document.activeElement?.dataset.act;
  app.innerHTML = `<div class="kicker">DROID 100 &nbsp; / &nbsp; Interactive demo</div><div class="spread"><h1>${guide ? "Curation walkthrough" : "Forge Studio"}</h1><a href="${guide ? "studio" : "curation"}.html">${guide ? "Open Studio" : "Guided walkthrough"} →</a></div>
 <p class="summary">100 episodes · 84 approved · 16 rejected in the saved catalog. ${persistent ? "Your edits stay in this browser." : "Storage unavailable. Download edits before leaving."}</p>
 ${guide ? tour() : `<div class="steps">${btn("view:corpus", "Corpus", view === "corpus")}${btn("view:pairs", "Compare pairs", view === "pairs")}${btn("view:review", "My review · " + Object.keys(choices).length, view === "review")}</div>${view === "corpus" ? corpus() : view === "pairs" ? candidates() : selection()}`}
 <p class="info">Three sampled frames per take · 15 fps · Exterior camera 1 · Saved labels and current visual matches use different scoring versions. <a href="assets/demo/credits.html">About the data</a></p>`;
  const items = app.querySelector(".items");
  if (items) {
    items.scrollTop = old;
    const chosen = items.querySelector("[aria-pressed=true]");
    if (chosen && !old && chosen.offsetTop > items.clientHeight)
      items.scrollTop =
        chosen.offsetTop - items.offsetTop - items.clientHeight / 2;
  }
  if (active)
    Array.from(app.querySelectorAll("[data-act]"))
      .find((b) => b.dataset.act === active)
      ?.focus({ preventScroll: true });
}
app.addEventListener("input", (e) => {
  if (e.target.id === "search") {
    query = e.target.value;
    document.getElementById("list").innerHTML = list();
  }
  if (e.target.id === "cutoff") {
    document.getElementById("value").value = fmt(e.target.value / 100);
  }
});
app.addEventListener("change", (e) => {
  if (e.target.id === "filter") {
    filter = e.target.value;
    document.getElementById("list").innerHTML = list();
    return;
  }
  if (e.target.id === "seed") selected = +e.target.value;
  if (e.target.id === "cutoff") {
    cutoff = +e.target.value / 100;
    pairIndex = 0;
  }
  if (e.target.id === "search") return;
  render();
  document.getElementById(e.target.id)?.focus({ preventScroll: true });
});
app.addEventListener("click", async (e) => {
  const target = e.target.closest("button[data-act]");
  if (!target) return;
  const [action, arg, k] = target.dataset.act.split(":"),
    i = Number(arg);
  if (action === "view") view = arg;
  if (action === "step") step = i;
  if (action === "select") {
    if (guide) {
      location.href = "studio.html?episode=" + i;
      return;
    }
    selected = i;
    view = "corpus";
  }
  if (action === "frame") moment = i;
  if (action === "similar") {
    const [near] = episodes[i].nearest;
    pairIndex = pairs.findIndex(
      ([a, b]) => (a === i && b === near) || (a === near && b === i),
    );
    if (pairIndex < 0) {
      location.href = "curation.html?episode=" + i + "&step=3";
      return;
    }
    cutoff = 0.9;
    view = "pairs";
  }
  if (action === "prev" || action === "next") {
    const n = pairs.filter((p) => p[2] >= cutoff).length;
    pairIndex = n ? (pairIndex + (action === "next" ? 1 : n - 1)) % n : 0;
  }
  if (action === "mark") {
    choices[i] = labels[k];
    save();
  }
  if (action === "undo") {
    delete choices[i];
    save();
  }
  if (action === "clear") {
    if (!confirm("Clear all your local decisions?")) return;
    choices = {};
    save();
  }
  if (action === "export") {
    const label = labels[i],
      episode_ids = Object.keys(choices)
        .filter((j) => choices[j] === label)
        .map((j) => episodes[j].id);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob(
        [
          JSON.stringify(
            { episode_ids, label, source: "studio-droid-demo" },
            null,
            2,
          ),
        ],
        { type: "application/json" },
      ),
    );
    a.download = "droid-" + label + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    return;
  }
  if (action === "copy") {
    try {
      await navigator.clipboard.writeText(
        document.getElementById("code").textContent,
      );
      target.textContent = "Copied ✓";
    } catch {
      target.textContent = "Select the command to copy";
    }
    return;
  }
  render();
  if (action === "step") app.scrollIntoView();
  if (action === "select" && matchMedia("(max-width: 800px)").matches)
    document.getElementById("detail").scrollIntoView();
});
if (guide && params.get("step") === "3") step = 2;
render();

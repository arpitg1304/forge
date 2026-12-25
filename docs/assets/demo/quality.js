"use strict";
const cases = [
  [
    "Frozen camera",
    "A single camera frame repeats for one second. Scrub to frame 34 to see the arm advance on the left while the right view stays fixed.",
    "Mean pixel change",
  ],
  [
    "Stuck state",
    "State channel 0 holds its frame 20 value for one second. The camera keeps recording normally. A stationary reading can also reflect an intentional pause.",
    "State channel 0",
  ],
  [
    "Action spike",
    "We added 3 to one recorded command on action channel 0 at frame 26. The edit happened after recording, so the video shows no corresponding movement.",
    "Action channel 0",
  ],
  [
    "Black frame",
    "Frame 26 turns black. Notice the two jumps in pixel change as the camera goes dark and recovers.",
    "Mean pixel change",
  ],
];
const app = document.getElementById("app");
app.innerHTML = `<div class="kicker">DROID / EP 093 · 15 fps</div><h1>Quality lab</h1>
<p>Compare four seconds of a real recording with a deliberately altered copy. Each chart shows what Forge measured on the same time scale.</p>
<div class="steps">${cases.map(([name], i) => `<button data-case="${i}">${name}</button>`).join("")}</div>
<p id="description"></p><div id="lab"></div>
<div class="panel spread"><label>Frame <output id="number"></output> / 59<input type="range" min="0" max="59" id="scrub"></label>
<div class="actions"><button id="previous">← Frame</button><button id="jump">Jump to fault</button><button id="next">Frame →</button></div></div>
<div id="evidence" class="panel"></div>
<p>Source frames 60–119, numbered from zero in this excerpt. The camera metric is the mean absolute RGB difference from the previous frame before web compression. Signal plots share a vertical range within each pair. <a href="benchmarks.html#quality">See aggregate quality tests →</a></p>`;
const el = (id) => document.getElementById(id);
let index = 0;
// For telemetry-only edits the pixels are identical. Show the difference
// directly on a shared scale, with a single camera view for context.
function signalView(signal, frame, min, max) {
  const [a, b] = signal.spans[0];
  const x = (j) => 10 + j * 10;
  const y = (v) => 150 - ((v - min) * 132) / (max - min || 1);
  const path = (values) =>
    values.map((v, j) => [x(j), y(v)].join(",")).join(" ");
  const delta = (j) => {
    const d = signal.changed[j] - signal.clean[j];
    return (d > 0 ? "+" : "") + d.toFixed(5);
  };
  const samples = [...new Set([a - 1, a, b - 1, b])];
  const label = index === 2 ? "Injected spike" : "Injected hold";
  return `<div class="panel signal-view">
    <div>
      <div class="spread"><strong>${cases[index][2]} · Frame ${frame}</strong><strong class="difference">Δ ${delta(frame)}</strong></div>
      <div class="trace"><svg viewBox="0 0 610 168" preserveAspectRatio="none" role="img" aria-label="Original and edited signal. The shaded interval marks the detected fault.">
        <rect x="${x(a) - 5}" width="${(b - a) * 10}" height="168" fill="#ffbc6824"/>
        <polyline points="${path(signal.changed)}" stroke="#ffbc68" stroke-width="3" fill="none" vector-effect="non-scaling-stroke"/>
        <polyline points="${path(signal.clean)}" stroke="#5ae0bd" stroke-width="2.5" fill="none" vector-effect="non-scaling-stroke"/>
        <path d="M${x(frame)} 0v168" stroke="#fff" stroke-dasharray="4 4"/>
        ${[signal.changed, signal.clean].map((values, i) => `<circle cx="${x(frame)}" cy="${y(values[frame])}" r="${i ? 4 : 6}" fill="${i ? "#5ae0bd" : "#ffbc68"}"/>`).join("")}
      </svg></div>
      <div class="spread signal-values"><span>● Original ${signal.clean[frame].toFixed(5)}</span><span>● Edited ${signal.changed[frame].toFixed(5)}</span></div>
      <table><caption>${label} · Select a frame to inspect</caption>
        <thead><tr><th>Frame</th><th>Original</th><th>Edited</th><th>Change</th></tr></thead>
        <tbody>${samples.map((j) => `<tr class="${j >= a && j < b ? "fault" : ""}"><td><button data-sample="${j}" aria-pressed="${j === frame}">${j}</button></td><td>${signal.clean[j].toFixed(5)}</td><td>${signal.changed[j].toFixed(5)}</td><td>${delta(j)}</td></tr>`).join("")}</tbody>
      </table>
    </div>
    <div><div class="spread"><span class="kicker">Unchanged video</span><b>${(frame / 15).toFixed(2)} s</b></div>
      <div class="clip" role="img" aria-label="Original video at clip frame ${frame}" style="background-position:${((frame % 10) * 100) / 9}% ${Math.floor(frame / 10) * 20}%"></div>
      <p class="info">Clip frame ${frame} · Source frame ${60 + frame}<br>Only the ${index === 2 ? "action" : "state"} data changed. The camera frames are identical in both copies.</p>
    </div>
  </div>`;
}
el("lab").addEventListener("click", (e) => {
  const button = e.target.closest("[data-sample]");
  if (!button) return;
  el("scrub").value = button.dataset.sample;
  render();
  el("lab")
    .querySelector('[aria-pressed="true"]')
    .focus({ preventScroll: true });
});
function render() {
  const signal = signals[index],
    frame = Number(el("scrub").value);
  el("number").value = frame;
  el("previous").disabled = frame === 0;
  el("next").disabled = frame === 59;
  const values = signal.clean.concat(signal.changed);
  const min = Math.min(...values),
    max = Math.max(...values);
  if (index === 1 || index === 2) {
    el("lab").innerHTML = signalView(signal, frame, min, max);
    return;
  }
  el("lab").innerHTML =
    '<div class="twins">' +
    [signal.clean, signal.changed]
      .map((line, side) => {
        const points = line
          .map((v, j) =>
            [j * 10, 85 - ((v - min) * 78) / (max - min || 1)].join(","),
          )
          .join(" ");
        const actual =
          side && index === 0 && frame >= 20 && frame < 35 ? 20 : frame;
        const black = side && index === 3 && frame === 26;
        return `<article class="panel"><div class="spread"><b class="kicker">${side ? "Injected fault" : "Original"}</b><b>${(frame / 15).toFixed(2)} s</b></div>
 <div role="img" aria-label="${black ? "Injected black frame" : "Exterior view at clip frame " + actual}" class="clip" style="background-position:${((actual % 10) * 100) / 9}% ${Math.floor(actual / 10) * 20}%;${black ? "background-image:none" : ""}"></div>
 <div class="spread"><span>${cases[index][2]}</span><b>${line[frame].toFixed(4)}</b></div>
 <div class="trace"><svg viewBox="0 0 590 92" preserveAspectRatio="none" aria-hidden="true">
 ${side ? signal.spans.map(([a, b]) => `<rect x="${a * 10 - 5}" width="${(b - a) * 10}" height="92" fill="#ffbc6830"/>`).join("") : ""}
 <polyline points="${points}" stroke="${side ? "#ffbc68" : "#5ae0bd"}" stroke-width="2" fill="none" vector-effect="non-scaling-stroke"/>
 <path d="M${frame * 10} 0v92" stroke="white" stroke-dasharray="4 3"/></svg></div></article>`;
      })
      .join("") +
    "</div>";
}
function choose(i) {
  index = i;
  document
    .querySelectorAll("[data-case]")
    .forEach((b, j) => b.setAttribute("aria-pressed", j === i));
  const { kind, spans } = signals[i];
  el("description").textContent = cases[i][1];
  el("evidence").innerHTML =
    `<div class="kicker">Forge detection · orange region</div><h3>${kind}</h3>${spans.map(([a, b]) => (b - a === 1 ? "Frame " + a : "Frames " + a + "–" + (b - 1))).join(", ")} · <a href="studio.html?episode=93">Inspect the source episode →</a>`;
  el("scrub").value = [34, 32, 26, 26][i];
  render();
}
document
  .querySelectorAll("[data-case]")
  .forEach((b, i) => (b.onclick = () => choose(i)));
el("scrub").oninput = render;
el("previous").onclick = () => {
  el("scrub").stepDown();
  render();
};
el("next").onclick = () => {
  el("scrub").stepUp();
  render();
};
el("jump").onclick = () => choose(index);
choose(location.hash === "#action-spike" ? 2 : 0);

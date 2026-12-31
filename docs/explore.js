"use strict";
const $ = (id) => document.getElementById(id);
const { rows, geometry } = window.VR;
const list = Object.keys(geometry).sort();
let current,
  site = 0,
  showDFT = true;
const num = (x) => x.toFixed(3);
const minId = (x) => x.indexOf(Math.min(...x));
const chemical = (f) => f.replace(/\d+/g, (n) => "<sub>" + n + "</sub>");
const chargeName = (q) => (q ? "+" + q : "0");
const sortSites = (y) => y.map((_, i) => i).sort((a, b) => y[a] - y[b]);
const palette = [
  "#71d8c0",
  "#ffd584",
  "#a6bcfd",
  "#e7a2db",
  "#e9f2f1",
  "#91b997",
];
const cv = $("view");
const ctx = cv.getContext("2d");
let az = 0,
  el = 0;
function resetAngle() {
  // Choose a clear starting projection for each environment without moving the atoms.
  const neighbors = geometry[current[0]][1][site][2];
  const points = [["O", 0, 0, 0], ...neighbors];
  let best = -Infinity;
  for (let a = 0; a < Math.PI; a += Math.PI / 30) {
    for (let b = -1.42; b <= 1.43; b += 0.13) {
      const xy = points.map(([, u, v, w]) => [
        u * Math.cos(a) + w * Math.sin(a),
        v * Math.cos(b) - (-u * Math.sin(a) + w * Math.cos(a)) * Math.sin(b),
      ]);
      let closest = Infinity,
        spread = 0;
      for (let i = 1; i < xy.length; i++) {
        for (let j = 0; j < i; j++) {
          const d = Math.hypot(xy[i][0] - xy[j][0], xy[i][1] - xy[j][1]);
          closest = Math.min(closest, j === 0 ? d * 0.86 : d);
          spread += Math.min(1.75, d);
        }
      }
      const quality = closest + 0.012 * spread;
      if (quality > best) {
        best = quality;
        az = a;
        el = b;
      }
    }
  }
}
$("formulas").innerHTML = list
  .map((f) => '<option value="' + f + '"></option>')
  .join("");
function change(f, q) {
  const valid = rows.filter((r) => r[0] === f);
  if (!valid.length) return;
  current = valid.find((r) => r[1] === +q) || valid[0];
  const [, charge, fold, y] = current;
  $("host").value = f;
  $("status").textContent = "";
  $("charge").replaceChildren();
  [0, 1, 2].forEach((v) => {
    const button = document.createElement("button");
    button.textContent = chargeName(v);
    button.disabled = !valid.some((r) => r[1] === v);
    button.setAttribute("aria-pressed", charge === v);
    button.onclick = () => change(f, v);
    $("charge").append(button);
  });
  const group = geometry[f][0];
  $("chemical").innerHTML = chemical(f);
  $("crystalinfo").textContent =
    group +
    "    /    " +
    y.length +
    " oxygen sites    /    q = " +
    chargeName(charge);
  $("fold").textContent = "Held-out fold " + fold;
  site = minId(y);
  resetAngle();
  document
    .querySelectorAll("[data-idx]")
    .forEach((b) => (b.dataset.active = b.dataset.idx === f + ":" + charge));
  render();
}
function render() {
  const [f, q, , y, t, votes] = current;
  const scale = Math.max(...y, ...(showDFT ? t : []), 0.05);
  const a = minId(y),
    b = minId(t);
  $("bars").style.setProperty("--n", y.length);
  $("bars").replaceChildren();
  for (const i of sortSites(y)) {
    const vals = showDFT ? [y[i], t[i]] : [y[i]];
    const s = document.createElement("button");
    s.className = "bar";
    s.setAttribute("aria-pressed", i === site);
    s.setAttribute(
      "aria-label",
      "Inspect site O" +
        (i + 1) +
        ", predicted " +
        num(y[i]) +
        " eV" +
        (showDFT ? ", DFT " + num(t[i]) + " eV" : ""),
    );
    s.innerHTML =
      "<b>O" +
      (i + 1) +
      "</b><span class='track'>" +
      vals
        .map((n) => "<i><i style='--w:" + (100 * n) / scale + "%'></i></i>")
        .join("") +
      "</span><span class='values'>" +
      vals.map((n) => "<span>" + num(n) + "</span>").join("") +
      "</span>";
    s.onclick = () => {
      site = i;
      resetAngle();
      render();
      $("bars")
        .querySelector("[aria-pressed='true']")
        .focus({ preventScroll: true });
    };
    $("bars").append(s);
  }
  $("reveal").textContent = showDFT ? "Hide DFT" : "Reveal DFT";
  $("reveal").setAttribute("aria-pressed", showDFT);
  document.querySelector(".dft").hidden = !showDFT;
  const voteText = votes[a] + " of 5 models put O" + (a + 1) + " first.";
  $("pick").textContent =
    "Try O" +
    (a + 1) +
    " first" +
    (showDFT
      ? a === b
        ? "  ·  DFT agrees"
        : "  ·  DFT favors O" + (b + 1)
      : "");
  $("note").textContent =
    voteText +
    " " +
    (showDFT
      ? a === b
        ? "Next-best DFT site is " + num(t[sortSites(t)[1]]) + " eV higher."
        : "This choice misses the minimum by " + num(t[a]) + " eV."
      : "Votes show how often the models agree.");
  $("chip").textContent = "Site O" + (site + 1);
  const [id, mul, env] = geometry[f][1][site];
  $("index").textContent = "Atom " + id + "  ·  Multiplicity " + mul;
  const names = [...new Set(env.map((n) => n[0]))].sort();
  $("elements").innerHTML =
    "<span><i style='background:#ff996d'></i>O site</span>" +
    names
      .map(
        (n, j) =>
          "<span><i style='background:" +
          palette[j % palette.length] +
          "'></i>" +
          n +
          "</span>",
      )
      .join("");
  draw();
}
function draw() {
  if (!current) return;
  const W = cv.clientWidth,
    H = cv.clientHeight,
    zoom = Math.min(W, H) / 9.3;
  const dpi = Math.min(devicePixelRatio || 1, 2);
  cv.width = Math.round(W * dpi);
  cv.height = Math.round(H * dpi);
  ctx.setTransform(dpi, 0, 0, dpi, (W * dpi) / 2, (H * dpi) / 2);
  const env = geometry[current[0]][1][site][2];
  const elements = [...new Set(env.map((n) => n[0]))].sort();
  const c = Math.cos(az),
    s = Math.sin(az),
    C = Math.cos(el),
    S = Math.sin(el);
  function project([n, u, v, w]) {
    const x = u * c + w * s,
      z = -u * s + w * c;
    return {
      n,
      x: x * zoom,
      y: (v * C - z * S) * zoom,
      z: v * S + z * C,
      d: Math.hypot(u, v, w),
    };
  }
  ctx.strokeStyle = "#acdfd01a";
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 5]);
  for (let i = 1; i <= 4; i++) {
    ctx.beginPath();
    ctx.arc(0, 0, i * zoom, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  const atoms = env.map(project).sort((a, b) => a.z - b.z);
  function sphere(p) {
    const center = p.n === "O",
      r = zoom * (center ? 0.55 : 0.45) * (1 + p.z * 0.035);
    const color = center
      ? "#ff986e"
      : palette[elements.indexOf(p.n) % palette.length];
    const g = ctx.createRadialGradient(
      p.x - r * 0.33,
      p.y - r * 0.4,
      0.1,
      p.x,
      p.y,
      r,
    );
    g.addColorStop(0, "#ffffff");
    g.addColorStop(0.31, color);
    g.addColorStop(0.75, color + "ef");
    g.addColorStop(1, color + "82");
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = g;
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.stroke();
    ctx.fillStyle = "#102e30";
    ctx.font =
      "600 " +
      Math.round(Math.max(10, zoom * 0.36)) +
      "px Helvetica, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(p.n, p.x, p.y + 0.5);
  }
  for (const p of atoms) {
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(p.x, p.y);
    ctx.strokeStyle = p.d > 3 ? "#a8bccc66" : "#d8f8efbb";
    ctx.lineWidth = p.d > 3 ? 1.1 : 2.6;
    ctx.stroke();
  }
  ctx.lineWidth = 0.8;
  atoms.filter((a) => a.z < 0).forEach(sphere);
  sphere({ n: "O", x: 0, y: 0, z: 0 });
  atoms.filter((a) => a.z >= 0).forEach(sphere);
}
let drag = null;
cv.onpointerdown = (e) => {
  drag = [e.clientX, e.clientY];
  cv.setPointerCapture(e.pointerId);
};
cv.onpointermove = (e) => {
  if (!drag) return;
  az += (e.clientX - drag[0]) * 0.012;
  el += (e.clientY - drag[1]) * 0.012;
  drag = [e.clientX, e.clientY];
  draw();
};
cv.onlostpointercapture = () => {
  drag = null;
};
cv.onkeydown = (e) => {
  if (!e.key.startsWith("Arrow")) return;
  e.preventDefault();
  az += (e.key === "ArrowRight") * 0.2 - (e.key === "ArrowLeft") * 0.2;
  el += (e.key === "ArrowDown") * 0.2 - (e.key === "ArrowUp") * 0.2;
  draw();
};
$("reset").onclick = () => {
  resetAngle();
  draw();
};
new ResizeObserver(draw).observe(cv);
$("reveal").onclick = () => {
  showDFT = !showDFT;
  render();
};
document
  .querySelectorAll("[data-idx]")
  .forEach(
    (btn) => (btn.onclick = () => change(...btn.dataset.idx.split(":"))),
  );
$("sample").onclick = () => {
  const r = rows[Math.floor(Math.random() * rows.length)];
  change(r[0], r[1]);
};
const input = $("host");
input.onfocus = () => input.select();
function selectFormula() {
  const k = input.value.trim().toLowerCase();
  const match = list.includes(input.value.trim())
    ? input.value.trim()
    : list.find((f) => k === f.toLowerCase());
  if (match) change(match, current[1]);
  else
    $("status").textContent = "Choose a formula from the 601 benchmark hosts.";
}
input.onchange = selectFormula;
input.oninput = () => {
  if (list.includes(input.value)) selectFormula();
  else $("status").textContent = "";
};
input.onkeydown = (e) => {
  if (e.key === "Enter") selectFormula();
};
function policy(mode) {
  document
    .querySelectorAll("#budget button")
    .forEach((b) => b.setAttribute("aria-pressed", b.value === mode));
  let hits = 0,
    loss = 0,
    count = 0,
    subsetHits = 0,
    subset = 0;
  for (const [, , , s, t, v] of rows) {
    const n =
      mode === "one" || (mode === "auto" && Math.max(...v) === 5) ? 1 : 2;
    const best = Math.min(
      ...sortSites(s)
        .slice(0, n)
        .map((i) => t[i]),
    );
    count += n;
    hits += best < 1e-9;
    loss += best;
    if (t.length > 2) {
      subset++;
      subsetHits += best < 1e-9;
    }
  }
  $("hit").textContent = ((100 * hits) / rows.length).toFixed(1) + "%";
  $("hits").textContent =
    hits.toLocaleString("en") +
    " of " +
    rows.length.toLocaleString("en") +
    " tasks";
  $("regret").textContent = ((1000 * loss) / rows.length).toFixed(1) + " meV";
  $("spend").textContent = count.toLocaleString("en");
  $("subset").textContent = ((100 * subsetHits) / subset).toFixed(1) + "%";
  $("policy").textContent =
    {
      one: "Take the lowest mean score. Uniform random choice recovers the minimum in 39.2% of these tasks.",
      two: "Take the top two. This includes 570 two-site tasks where selecting both is guaranteed to work.",
      auto: "Take one site when all five models agree and two otherwise. This policy was explored after evaluation.",
    }[mode] + " Each site counts once regardless of computational cost.";
}
document
  .querySelectorAll("#budget button")
  .forEach((b) => (b.onclick = () => policy(b.value)));
change("TiO2", 2);
policy("one");
$("audit-example").onclick = () => {
  showDFT = true;
  change("Li2SiO3", 1);
  document.querySelector(".intro").scrollIntoView();
};

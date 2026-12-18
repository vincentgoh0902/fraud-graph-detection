// SVG charts in the dashboard's validated palette (dashboard/views.py, D-045). Colour never
// carries meaning alone: values are written next to marks, flagged nodes change shape, and
// every chart has a table view next to it. Elements are built with DOM APIs, never from
// HTML strings, so no data is ever parsed as markup.

import { fixed, integer, signed } from "./format.js";

export const INK = "#111110";
export const MUTED = "#5f5e5a";
export const SURFACE = "#fcfcfb";
export const GRID = "#e4e3df";
// Risk bands, light to dark: 0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1 (ordinal check passed).
export const RISK_EDGES = [0.2, 0.4, 0.6, 0.8];
export const RISK_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"];
export const RISK_LABELS = ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1"];
export const TOWARDS_ILLICIT = "#e34948";
export const TOWARDS_LICIT = "#2a78d6";
export const CAUGHT = "#1c5cab";
export const MISSED = "#e34948";
const FLAGS = "#bdbcb6";
const AFTER_BG = "#f7f0e6";
const NS = "http://www.w3.org/2000/svg";

export const riskBand = (s) => RISK_EDGES.filter((e) => s >= e).length;

function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  for (const c of children) node.append(c);
  return node;
}

const title = (text) => svg("title", {}, text);

function root(width, height, label) {
  return svg("svg", {
    viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label,
    width: "100%", preserveAspectRatio: "xMidYMid meet",
  });
}

// Caught = recall x labelled illicit, as the step's logged test metrics give it.
export const caughtOf = (s) => (s.recall == null || s.n_illicit == null ? null : Math.round(s.recall * s.n_illicit));

// Per step: labelled illicit transactions split into caught and missed (top panel), and the
// flags the model raised (bottom panel). Steps from `afterStep` on are shaded: the period
// after the dark-market shutdown. Each step links to its alert queue.
// Charts are drawn at the width they will get on screen, so text stays at its real size on
// a phone instead of shrinking with the SVG.
export function stepsChart(steps, afterStep, width = 900, href = (t) => `#/alerts/${t}`) {
  const W = Math.max(320, Math.min(width, 1040));
  const narrow = W < 560;
  const L = 40, R = 8, T = 44, TOP = 180, GAP = 40, BOT = 60, B = 26;
  const H = T + TOP + GAP + BOT + B;
  const n = steps.length;
  const band = (W - L - R) / n;
  const bw = Math.min(band * 0.64, 44);
  const x = (i) => L + i * band + (band - bw) / 2;
  const maxIllicit = Math.max(...steps.map((s) => s.n_illicit ?? 0), 1);
  const maxFlags = Math.max(...steps.map((s) => s.n_flagged), 1);
  const yTop = (v) => T + TOP - (v / maxIllicit) * TOP;
  const flagBase = T + TOP + GAP + BOT;
  const yFlag = (v) => flagBase - (v / maxFlags) * BOT;
  const s = root(W, H, "Labelled illicit transactions caught and missed per time step, and flags raised");

  const firstAfter = steps.findIndex((d) => d.time_step >= afterStep);
  if (firstAfter >= 0) {
    const x0 = L + firstAfter * band;
    s.append(svg("rect", { x: x0, y: 0, width: W - R - x0, height: H - B + 4, fill: AFTER_BG }));
    s.append(svg("text", { x: x0 + 8, y: 16, class: "strong" },
      narrow ? "After the shutdown" : "After the dark-market shutdown"));
  }

  // Top panel grid: round numbers up to the max.
  const tick = maxIllicit > 150 ? 100 : maxIllicit > 60 ? 50 : 20;
  for (let v = 0; v <= maxIllicit; v += tick) {
    s.append(svg("line", { x1: L, x2: W - R, y1: yTop(v), y2: yTop(v), stroke: GRID }));
    s.append(svg("text", { x: L - 6, y: yTop(v) + 4, "text-anchor": "end" }, String(v)));
  }
  s.append(svg("text", { x: L, y: T + TOP + GAP - 6, class: "strong" }, "Flags raised"));
  s.append(svg("line", { x1: L, x2: W - R, y1: flagBase, y2: flagBase, stroke: GRID }));

  steps.forEach((d, i) => {
    const caught = caughtOf(d);
    const total = d.n_illicit ?? 0;
    const missed = caught == null ? 0 : total - caught;
    const a = svg("a", { href: href(d.time_step), class: "step-link",
      "aria-label": `Step ${d.time_step}: ${caught ?? "–"} of ${total} labelled illicit caught, ` +
        `${d.n_flagged} flags. Open its alert queue` });
    a.append(svg("rect", { x: L + i * band, y: T - 8, width: band, height: H - B - T + 8,
      fill: "transparent", class: "hit" }));
    if (caught != null) {
      a.append(svg("rect", { x: x(i), y: yTop(caught), width: bw, height: Math.max(T + TOP - yTop(caught), 0),
        fill: CAUGHT }));
      a.append(svg("rect", { x: x(i), y: yTop(total), width: bw, height: Math.max(yTop(caught) - yTop(total), 0),
        fill: MISSED }));
      if (!narrow) {
        a.append(svg("text", { x: x(i) + bw / 2, y: yTop(total) - 5, "text-anchor": "middle",
          class: "strong" }, `${caught}/${total}`));
      }
    }
    a.append(svg("rect", { x: x(i), y: yFlag(d.n_flagged), width: bw, height: flagBase - yFlag(d.n_flagged),
      fill: FLAGS }));
    if (!narrow) {
      a.append(svg("text", { x: x(i) + bw / 2, y: yFlag(d.n_flagged) - 4, "text-anchor": "middle" },
        integer(d.n_flagged)));
    }
    a.append(svg("text", { x: x(i) + bw / 2, y: H - 8, "text-anchor": "middle" }, String(d.time_step)));
    a.append(title(`Step ${d.time_step}\nCaught ${caught ?? "–"} of ${total} labelled illicit` +
      ` (missed ${missed})\nFlags raised: ${integer(d.n_flagged)} of ${integer(d.n_transactions)} transactions`));
    s.append(a);
  });
  s.append(svg("text", { x: L, y: 16, class: "strong" }, "Labelled illicit transactions"));
  return s;
}

const GROUP_SHORT = { local: "own", aggregated: "nbhd agg.", risk: "nbr risk", structure: "graph" };

// Top SHAP contributions, signed, with each value written past the end of its bar and the
// feature's group under its name.
export function shapChart(tx, width = 560) {
  const rows = tx.top_features;
  const W = Math.max(300, Math.min(width, 640)), L = W < 420 ? 132 : 158, R = 46, T = 8, ROW = 34;
  const H = T + rows.length * ROW + 30;
  const vals = rows.map((r) => r.shap);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  // Room past each bar end for its written value.
  const pad = (hi - lo || 1) * 0.18;
  const d0 = lo < 0 ? lo - pad : 0, d1 = hi > 0 ? hi + pad : 0;
  const x = (v) => L + ((v - d0) / (d1 - d0 || 1)) * (W - L - R);
  const s = root(W, H, "SHAP contributions of the top features, in log-odds");
  s.append(svg("line", { x1: x(0), x2: x(0), y1: T, y2: H - 26, stroke: "#b9b8b2" }));
  rows.forEach((r, i) => {
    const cy = T + i * ROW + ROW / 2;
    const color = r.shap > 0 ? TOWARDS_ILLICIT : TOWARDS_LICIT;
    s.append(svg("text", { x: L - 10, y: cy, "text-anchor": "end", class: "label" }, r.feature));
    s.append(svg("text", { x: L - 10, y: cy + 13, "text-anchor": "end", "font-size": 10.5 },
      GROUP_SHORT[r.group] ?? r.group));
    const x0 = Math.min(x(0), x(r.shap)), w = Math.max(Math.abs(x(r.shap) - x(0)), 1);
    s.append(svg("rect", { x: x0, y: cy - 7, width: w, height: 14, rx: 2, fill: color },
      title(`${r.feature} (${r.group}): ${signed(r.shap, 3)}`)));
    const pos = r.shap > 0;
    s.append(svg("text", { x: x(r.shap) + (pos ? 5 : -5), y: cy + 4,
      "text-anchor": pos ? "start" : "end", class: "label" }, signed(r.shap, 2)));
  });
  s.append(svg("text", { x: x(0), y: H - 8, "text-anchor": "middle" },
    "← towards licit    SHAP (log-odds)    towards illicit →"));
  return s;
}

function star(cx, cy, r) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r;
    pts.push(`${cx + rr * Math.cos(a)},${cy + rr * Math.sin(a)}`);
  }
  return pts.join(" ");
}

// The neighbourhood with build-time positions (D-045). The build spreads every graph over
// the whole canvas, so a 3-node neighbourhood would fill a large empty box: positions are
// pulled towards their centre in proportion to the node count, then the view is cropped to
// them. width is the on-screen width, so marks are sized in screen pixels.
// onSelect(node) on tap or Enter.
export function networkChart(nb, onSelect, width = 560) {
  const raw = nb.positions;
  const rx = raw.map((p) => p[0]), ry = raw.map((p) => p[1]);
  const mx = (Math.min(...rx) + Math.max(...rx)) / 2, my = (Math.min(...ry) + Math.max(...ry)) / 2;
  const span = Math.max(Math.max(...rx) - Math.min(...rx), Math.max(...ry) - Math.min(...ry)) || 1;
  const f = Math.min(1, (110 * Math.sqrt(nb.nodes.length)) / span);
  const positions = raw.map(([x, y]) => [mx + (x - mx) * f, my + (y - my) * f]);
  const xs = positions.map((p) => p[0]), ys = positions.map((p) => p[1]);
  const PAD = 50;
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const w = Math.max(Math.max(...xs) - Math.min(...xs) + 2 * PAD, 320);
  const hgt = Math.max(Math.max(...ys) - Math.min(...ys) + 2 * PAD, 200);
  // Drawn at most `width` px wide and 520 px tall (style.css): u = SVG units per screen pixel.
  // Never above 1: a small graph is drawn at its natural size, not stretched to fill.
  const u = Math.max(1, w / width, hgt / 520);
  nb = { ...nb, positions };
  const s = svg("svg", {
    // Its real size in pixels, not 100%: a small graph stays small instead of being blown up.
    viewBox: `${cx - w / 2} ${cy - hgt / 2} ${w} ${hgt}`, role: "img", width: Math.round(w / u),
    preserveAspectRatio: "xMidYMid meet",
    "aria-label": `Payment neighbourhood of transaction ${nb.tx_id}: ${nb.nodes.length} transactions`,
  });
  s.classList.add("network");
  s.append(svg("defs", {}, svg("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 10, refY: 5,
    markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse", markerUnits: "strokeWidth" },
    svg("path", { d: "M0,0 L10,5 L0,10 z", fill: "#a9a8a2" }))));
  const pos = new Map(nb.nodes.map((n, i) => [n.tx_id, nb.positions[i]]));
  const radius = (n) => (n.tx_id === nb.tx_id ? 15 : n.flagged ? 9 : 6) * u;
  const rOf = new Map(nb.nodes.map((n) => [n.tx_id, radius(n)]));
  for (const e of nb.edges) {
    const [x1, y1] = pos.get(e.src), [x2, y2] = pos.get(e.dst);
    // Stop the line at the target's edge so the arrowhead stays visible.
    const len = Math.hypot(x2 - x1, y2 - y1) || 1, cut = rOf.get(e.dst) + 2 * u;
    s.append(svg("line", { x1, y1, x2: x2 - ((x2 - x1) / len) * cut, y2: y2 - ((y2 - y1) / len) * cut,
      stroke: "#c9c8c2", "stroke-width": 1.5 * u, "marker-end": "url(#arrow)" }));
  }
  nb.nodes.forEach((n, i) => {
    const [px, py] = nb.positions[i];
    const focal = n.tx_id === nb.tx_id;
    const fill = RISK_COLORS[riskBand(n.risk_score)];
    const r = rOf.get(n.tx_id);
    const g = svg("g", { class: "node", tabindex: 0, role: "button",
      "aria-label": `Transaction ${n.tx_id}, risk ${fixed(n.risk_score, 3)}, ${n.flagged ? "flagged" : "not flagged"}, hop ${n.hop}` });
    const shape = focal
      ? svg("polygon", { points: star(px, py, r), fill, stroke: INK, "stroke-width": 2 * u })
      : n.flagged
        ? svg("polygon", { points: `${px},${py - r} ${px + r},${py} ${px},${py + r} ${px - r},${py}`,
          fill, stroke: INK, "stroke-width": 1.2 * u })
        : svg("circle", { cx: px, cy: py, r, fill, stroke: "#ffffff", "stroke-width": 1.2 * u });
    g.append(shape, title(`Transaction ${n.tx_id}\nRisk ${fixed(n.risk_score, 3)}\nHop ${n.hop}\n` +
      `${n.flagged ? "Flagged" : "Not flagged"}`));
    if (focal) {
      g.append(svg("text", { x: px, y: py + r + 16 * u, "text-anchor": "middle", class: "label",
        "font-size": 12 * u }, String(n.tx_id)));
    }
    const pick = () => onSelect(n);
    g.addEventListener("click", pick);
    g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } });
    s.append(g);
  });
  return s;
}

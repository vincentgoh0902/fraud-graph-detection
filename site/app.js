// The static demo (Phase 7): the dashboard's views over prebuilt JSON (D-043 to D-045).
// Hash routes keep every URL inside the page, so the site works under any base path:
//   #/                     overview: what the model catches, step by step
//   #/alerts/40?k=20       alert queue of one step
//   #/tx/96928334?step=40  transaction detail (step optional: looked up when missing)
// #/patterns/... (communities) was dropped: on this data Louvain communities are close to
// whole steps (D-023), so the view had nothing to show. Old links land on the alert queue.

import * as data from "./data.js";
import { RISK_COLORS, RISK_LABELS, caughtOf, networkChart, shapChart, stepsChart } from "./charts.js";
import { fixed, integer, signed } from "./format.js";

const REPO = "https://github.com/vincentgoh0902/fraud-graph-detection";
const main = document.getElementById("main");

// Small DOM builder: text is always set as text, never parsed as HTML.
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c);
  return node;
}
const link = (href, text, props = {}) => h("a", { href, ...props }, text);
const pct = (num, den) => (den ? `${Math.round((100 * num) / den)}%` : "–");
// Room a chart gets: main's content width (main has 16px padding each side).
const contentWidth = () => main.clientWidth - 32;
// The graph's panel: the right column (6 of 11 parts) when two columns fit (style.css: 860px).
const shapWidth = () => (window.innerWidth > 860 ? ((contentWidth() - 16) * 5) / 11 : contentWidth()) - 34;
const graphWidth = () => (window.innerWidth > 860 ? ((contentWidth() - 16) * 6) / 11 : contentWidth()) - 34;

function table(columns, rows) {
  return h("div", { class: "table-wrap" },
    h("table", {},
      h("thead", {}, h("tr", {}, columns.map((c) => h("th", { scope: "col", class: c.num ? "num" : "" }, c.title)))),
      h("tbody", {}, rows.map((r, i) => h("tr", {}, columns.map((c) =>
        h("td", { class: [c.num ? "num" : "", c.id ? "id" : ""].join(" ").trim() }, c.cell(r, i))))))));
}

function details(summary, ...content) {
  return h("details", {}, h("summary", {}, summary), ...content);
}

const inRange = (meta, t) => Math.min(Math.max(t, meta.steps[0]), meta.steps[1]);
// The first step after the dark-market shutdown (Weber et al., 2019); the build's tour uses it.
const isAfter = (tour, t) => t >= tour.after;

function totals(steps) {
  let illicit = 0, caught = 0, flagged = 0;
  for (const s of steps) {
    illicit += s.n_illicit ?? 0;
    caught += caughtOf(s) ?? 0;
    flagged += s.n_flagged;
  }
  return { illicit, caught, flagged, n: steps.length };
}

function stepTable(steps) {
  return table([
    { title: "Step", cell: (r) => String(r.time_step), num: true },
    { title: "Transactions", cell: (r) => integer(r.n_transactions), num: true },
    { title: "Flagged", cell: (r) => integer(r.n_flagged), num: true },
    { title: "Illicit (labelled)", cell: (r) => (r.n_illicit == null ? "–" : integer(r.n_illicit)), num: true },
    { title: "Caught", cell: (r) => { const c = caughtOf(r); return c == null ? "–" : integer(c); }, num: true },
    { title: "Recall", cell: (r) => (r.recall == null ? "–" : fixed(r.recall, 3)), num: true },
    { title: "F1", cell: (r) => (r.f1 == null ? "–" : fixed(r.f1, 3)), num: true },
    { title: "PR-AUC", cell: (r) => (r.pr_auc == null ? "–" : fixed(r.pr_auc, 3)), num: true },
  ], steps);
}

// --- overview ------------------------------------------------------------------------------

async function overviewView() {
  const { meta, steps, tour } = await data.index();
  const before = totals(steps.filter((s) => !isAfter(tour, s.time_step)));
  const after = totals(steps.filter((s) => isAfter(tour, s.time_step)));
  const afterStep = steps.find((s) => s.time_step === tour.after) ?? {};
  const [first, last] = meta.steps;
  const lastBefore = tour.after - 1;
  const stat = (cls, label, value, note, valueCls = "") => h("div", { class: `stat ${cls}` },
    h("div", { class: "stat-label" }, label), h("div", { class: `stat-value ${valueCls}` }, value),
    h("div", { class: "stat-note" }, note));
  return [
    h("p", { class: "eyebrow" }, `Time steps ${first}–${last}, never seen in training`),
    h("h1", {}, "A fraud model that works until the fraud changes"),
    h("p", { class: "lead" },
      "An XGBoost model scores every Bitcoin transaction and an investigator reviews the riskiest. " +
      `It catches most illicit transactions until a dark-market shutdown after step ${lastBefore}. ` +
      "After that it catches almost none, and nothing in its own output shows it."),
    h("div", { class: "stats" },
      stat("", `Caught, steps ${first}–${lastBefore}`, pct(before.caught, before.illicit),
        `${integer(before.caught)} of ${integer(before.illicit)} labelled illicit transactions`),
      stat("after", `Caught, steps ${tour.after}–${last}`, pct(after.caught, after.illicit),
        `${integer(after.caught)} of ${integer(after.illicit)} labelled illicit transactions`, "missed"),
      stat("after", `Flags raised, steps ${tour.after}–${last}`, integer(after.flagged),
        `About ${integer(after.flagged / after.n)} a step, against ${integer(before.flagged / before.n)} ` +
        "before: the queue never goes quiet")),
    h("section", { class: "panel" },
      h("div", { class: "panel-head" },
        h("h2", {}, "What the model catches, step by step"),
        h("ul", { class: "keys" },
          h("li", {}, h("span", { class: "swatch caught" }), "Caught"),
          h("li", {}, h("span", { class: "swatch missed" }), "Missed"),
          h("li", {}, h("span", { class: "swatch flags" }), "Flags raised"),
          h("li", {}, h("span", { class: "swatch after" }), "After the shutdown"))),
      h("figure", {}, stepsChart(steps, tour.after, contentWidth() - 32),
        h("figcaption", {},
          "Labelled illicit transactions per two-week step, split by whether the model flagged them " +
          `(score ≥ ${fixed(meta.threshold, 3)}, the threshold tuned on validation). From the logged ` +
          "test metrics; most transactions are unlabelled, so flags include them too. Select a step " +
          "to open its alert queue.")),
      details("The chart's numbers", stepTable(steps))),
    h("h2", {}, "Walk through it"),
    h("ol", { class: "walk" },
      h("li", {}, h("span", { class: "num" }, "1"),
        h("div", {}, h("h3", {}, "An alert queue that works"),
          h("p", {}, `Step ${tour.before}'s riskiest transactions, before the shutdown.`)),
        link(`#/alerts/${tour.before}`, `Step ${tour.before} queue`, { class: "button" })),
      h("li", {}, h("span", { class: "num" }, "2"),
        h("div", {}, h("h3", {}, "Why the top alert was flagged"),
          h("p", {}, `Transaction ${tour.alert.tx_id} scores ${fixed(tour.alert.risk_score, 4)}: ` +
            "the features behind the score, and who it pays.")),
        link(`#/tx/${tour.alert.tx_id}?step=${tour.before}`, "Open the alert", { class: "button" })),
      h("li", {}, h("span", { class: "num" }, "3"),
        h("div", {}, h("h3", {}, "The same queue after the shutdown"),
          h("p", {}, afterStep.n_illicit == null ? `Step ${tour.after}.` :
            `Step ${tour.after} still raises ${integer(afterStep.n_flagged)} flags, but catches ` +
            `${integer(caughtOf(afterStep))} of its ${integer(afterStep.n_illicit)} labelled illicit transactions.`)),
        link(`#/alerts/${tour.after}`, `Step ${tour.after} queue`, { class: "button" }))),
    h("p", { class: "note" }, "Why it fails, and why graph models don't do better, is in the ",
      link(`${REPO}#the-dark-market-collapse`, "project README"), "."),
  ];
}

// --- alert queue ---------------------------------------------------------------------------

function stepStrip(steps, tour, current, k) {
  return h("nav", { class: "strip", "aria-label": "Time steps" }, steps.map((s) => {
    const caught = caughtOf(s);
    const share = caught == null || !s.n_illicit ? 0 : caught / s.n_illicit;
    return link(`#/alerts/${s.time_step}?k=${k}`, [
      h("span", {}, String(s.time_step)),
      h("span", { class: "meter", "aria-hidden": "true" }, h("span", { style: `width:${Math.round(share * 100)}%` })),
    ], {
      class: `chip${isAfter(tour, s.time_step) ? " after" : ""}`,
      "aria-label": `Step ${s.time_step}: caught ${caught ?? "–"} of ${s.n_illicit ?? "–"} labelled illicit`,
      ...(s.time_step === current ? { "aria-current": "page" } : {}),
    });
  }));
}

async function alertsView(params, query) {
  const { meta, steps, tour } = await data.index();
  const t = inRange(meta, Number(params[0] ?? tour.before));
  const k = Math.min(Number(query.get("k") ?? 20), meta.alerts_k);
  const stepData = await data.step(t);
  const summary = steps.find((s) => s.time_step === t);
  const rows = stepData.alerts.slice(0, k); // the service's top k is the prefix (tested)
  const caught = caughtOf(summary);
  const kSelect = h("select", { id: "k", onchange: (e) => (location.hash = `#/alerts/${t}?k=${e.target.value}`) },
    [10, 20, 50, 100].filter((v) => v <= meta.alerts_k).map((v) => {
      const o = h("option", { value: v }, `Top ${v}`);
      if (v === k) o.selected = true;
      return o;
    }));
  // 1-hop counts come from the shipped neighbourhoods, which exist for each step's top alerts.
  const oneHop = (txId) => stepData.neighbourhoods[String(txId)]?.["1"];
  const lowest = rows.length ? rows[rows.length - 1].risk_score : null;
  const after = isAfter(tour, t);
  return [
    h("div", { class: "page-head" },
      h("div", {}, h("p", { class: "eyebrow" }, after ? "After the dark-market shutdown" : "Before the shutdown"),
        h("h1", {}, `Alert queue, step ${t}`)),
      h("label", { class: "field" }, "Show ", kSelect)),
    stepStrip(steps, tour, t, k),
    h("p", { class: "note" }, "Bars under each step: share of its labelled illicit transactions the model caught."),
    h("div", { class: `callout${after ? " after" : ""}` },
      `${integer(summary.n_transactions)} transactions in this step, ${integer(summary.n_flagged)} flagged ` +
      `(score ≥ ${fixed(meta.threshold, 3)}). `,
      summary.n_illicit == null ? "" :
        `Of its ${integer(summary.n_illicit)} labelled illicit transactions the model caught ` +
        `${integer(caught)} (${pct(caught, summary.n_illicit)}).`,
      after ? " The top of the queue looks as confident as before the shutdown." : ""),
    table([
      { title: "Rank", cell: (_, i) => String(i + 1), num: true },
      { title: "Transaction", cell: (r) => link(`#/tx/${r.tx_id}?step=${t}`, String(r.tx_id)), id: true },
      { title: "Risk score", cell: (r) => fixed(r.risk_score, 4), num: true },
      { title: "Pays or is paid by", cell: (r) => { const nb = oneHop(r.tx_id); return nb ? integer(nb.nodes.length - 1) : "–"; }, num: true },
      { title: "of them flagged", cell: (r) => {
        const nb = oneHop(r.tx_id);
        return nb ? integer(nb.nodes.filter((n) => n.flagged && n.tx_id !== r.tx_id).length) : "–";
      }, num: true },
    ], rows),
    h("p", { class: "note" },
      lowest == null ? "" : `Every alert shown scores at least ${fixed(lowest, 4)}. `,
      "Labels are not shipped with this demo, so single alerts can't be marked right or wrong; the step " +
      "totals above come from the logged test metrics. Direct payment links are shipped for each step's " +
      "top alerts only (–: not shipped)."),
  ];
}

// --- transaction ---------------------------------------------------------------------------

const GROUP_WORDS = {
  local: "one of its own (anonymised) features",
  aggregated: "an anonymised summary of its neighbours' features",
  risk: "the model's predicted risk of the transactions around it",
  structure: "its position in the payment graph",
};

function riskLegend() {
  return h("ul", { class: "keys" },
    RISK_COLORS.map((c, i) => h("li", {}, h("span", { class: "swatch", style: `background:${c}` }), RISK_LABELS[i])),
    h("li", {}, "★ this transaction · ◆ flagged · ● not flagged · arrows: direction of payment"));
}

async function neighbourhoodSection(tx, meta, stepData, hops) {
  const roots = meta.neighbourhood_roots ?? [];
  const head = h("div", { class: "panel-head" }, h("h2", {}, "Who it transacts with"));
  if (!roots.includes(tx.tx_id)) {
    return [head, h("p", { class: "note" },
      "This demo ships payment neighbourhoods for each step's top alerts only. The full stack (",
      link(`${REPO}#serving`, "docker compose up"),
      ") answers this for any transaction, with Cypher queries in Neo4j.")];
  }
  const nb = stepData.neighbourhoods[String(tx.tx_id)][String(hops)];
  const picked = h("p", { class: "note picked", "aria-live": "polite" },
    "Select a transaction in the graph to see its score.");
  const select = (n) => {
    picked.replaceChildren(`Transaction ${n.tx_id}: risk ${fixed(n.risk_score, 3)}, ${n.hop} hop${n.hop === 1 ? "" : "s"} away, ` +
      `${n.flagged ? "flagged" : "not flagged"}. `, link(`#/tx/${n.tx_id}?step=${tx.time_step}`, "Open it"));
  };
  head.append(h("div", { class: "segmented", role: "group", "aria-label": "Hops" },
    Array.from({ length: meta.max_hops }, (_, i) => i + 1).map((v) =>
      link(`#/tx/${tx.tx_id}?step=${tx.time_step}&hops=${v}`, `${v} hop${v > 1 ? "s" : ""}`,
        v === hops ? { "aria-current": "true" } : {}))));
  const flaggedNear = nb.nodes.filter((n) => n.flagged && n.tx_id !== tx.tx_id).length;
  return [
    head,
    h("p", { class: "sub" }, `${integer(nb.nodes.length - 1)} transactions within ${hops} hop${hops > 1 ? "s" : ""}, ` +
      `${integer(flaggedNear)} of them flagged.`),
    nb.truncated ? h("p", { class: "callout" }, `Showing the nearest ${nb.nodes.length} transactions, ` +
      "riskiest first within each hop; the full neighbourhood is larger.") : null,
    h("figure", { class: "graph" }, networkChart(nb, select, Math.max(graphWidth(), 280))),
    picked, riskLegend(),
    details("Neighbourhood (table)", table([
      { title: "Transaction", cell: (r) => link(`#/tx/${r.tx_id}?step=${tx.time_step}`, String(r.tx_id)), id: true },
      { title: "Hops away", cell: (r) => String(r.hop), num: true },
      { title: "Risk score", cell: (r) => fixed(r.risk_score, 4), num: true },
      { title: "Flagged", cell: (r) => (r.flagged ? "yes" : "no") },
    ], nb.nodes)),
  ];
}

async function transactionView(params, query) {
  const { meta, tour } = await data.index();
  const txId = Number(params[0] ?? 0);
  const step = query.get("step") ? Number(query.get("step")) : null;
  const hops = Math.min(Math.max(Number(query.get("hops") ?? meta.max_hops), 1), meta.max_hops);
  const search = h("form", { class: "search", role: "search", onsubmit: (e) => {
    e.preventDefault();
    location.hash = `#/tx/${e.target.elements.id.value.trim()}`;
  } }, h("label", { class: "field" }, "Transaction id",
    h("input", { name: "id", inputmode: "numeric", pattern: "[0-9]+", value: txId || "", required: "",
      placeholder: "e.g. 96928334" })),
  h("button", { type: "submit", style: "align-self:end" }, "Open"));
  const tx = txId ? await data.transaction(txId, step) : null;
  if (!tx) {
    return [h("h1", {}, "Transaction"), search,
      txId ? h("p", { class: "callout" }, `Transaction ${txId} is not in the served steps.`) :
        h("p", { class: "note" }, "Enter a transaction id from steps 35–49, or open one from an ",
          link(`#/alerts/${tour.before}`, "alert queue"), ".")];
  }
  const stepData = await data.step(tx.time_step);
  const rank = stepData.alerts.findIndex((a) => a.tx_id === tx.tx_id);
  const { steps } = await data.index();
  const summary = steps.find((s) => s.time_step === tx.time_step);
  const fact = (label, value, note) => h("div", { class: "fact" }, h("div", { class: "fact-label" }, label),
    h("div", { class: "fact-value" }, value), note ? h("div", { class: "fact-note" }, note) : null);
  const top = tx.top_features[0];
  const strongest = [...tx.top_features].sort((a, b) => b.shap - a.shap)[0];
  const reason = strongest && strongest.shap > 0
    ? [`The biggest push towards illicit is `, h("code", {}, strongest.feature), `, ${GROUP_WORDS[strongest.group] ?? strongest.group}.`]
    : top ? [`The largest contribution is `, h("code", {}, top.feature), ", which pushes towards licit."] : [];
  return [
    h("div", { class: "page-head" },
      h("div", {},
        h("p", { class: "crumb" }, link(`#/alerts/${tx.time_step}`, `← Step ${tx.time_step} alert queue`)),
        h("h1", {}, `Transaction ${tx.tx_id}`)),
      search),
    h("div", { class: "facts" },
      fact("Risk score", fixed(tx.risk_score, 4), `threshold ${fixed(tx.threshold, 3)}`),
      fact("Decision", h("span", { class: `flag${tx.flagged ? "" : " off"}` }, tx.flagged ? "Flagged" : "Not flagged")),
      fact("Rank in its step", rank >= 0 ? `${rank + 1}` : `below ${meta.alerts_k}`,
        `of ${integer(summary?.n_transactions ?? 0)} transactions`),
      fact("Time step", String(tx.time_step), isAfter(tour, tx.time_step) ? "after the shutdown" : "before the shutdown")),
    h("div", { class: "columns" },
      h("section", { class: "panel" },
        h("h2", {}, "Why this score"),
        h("p", { class: "sub" }, ...reason),
        h("figure", {}, shapChart(tx, shapWidth())),
        h("p", { class: "note" }, `The ${tx.top_features.length} largest SHAP contributions, in log-odds. ` +
          `The model starts from ${signed(tx.base_value, 2)} and adds every feature's contribution; ` +
          "+1 multiplies the odds of illicit by about 2.7. The dataset's features are anonymised, so " +
          "only their names and groups are known."),
        details("Contributions (table)", table([
          { title: "Feature", cell: (r) => r.feature, id: true },
          { title: "Group", cell: (r) => r.group },
          { title: "SHAP", cell: (r) => fixed(r.shap, 4), num: true },
        ], tx.top_features))),
      h("section", { class: "panel" }, ...(await neighbourhoodSection(tx, meta, stepData, hops)))),
  ];
}

// --- shell ---------------------------------------------------------------------------------

const ROUTES = { "": overviewView, alerts: alertsView, tx: transactionView, patterns: alertsView };
const NAV_OF = { patterns: "alerts" };

async function render() {
  const [path, qs = ""] = location.hash.replace(/^#\/?/, "").split("?");
  const [name, ...params] = path.split("/");
  const known = Object.hasOwn(ROUTES, name);
  const view = known ? ROUTES[name] : overviewView;
  const navName = known ? NAV_OF[name] ?? name : "";
  document.querySelectorAll("nav a[data-route]").forEach((a) =>
    a.toggleAttribute("aria-current", a.dataset.route === navName));
  main.setAttribute("aria-busy", "true");
  try {
    main.replaceChildren(...(await view(params, new URLSearchParams(qs))));
  } catch (err) {
    main.replaceChildren(h("h1", {}, "Something went wrong"), h("p", { class: "callout" }, String(err.message)));
  }
  main.setAttribute("aria-busy", "false");
  // Switching hops or queue length redraws the same page: keep the reader where they are.
  const page = location.hash.replace(/[?&](hops|k)=\d+/, "");
  if (page !== lastPage) window.scrollTo(0, 0);
  lastPage = page;
}
let lastPage = null;

async function footer() {
  const { meta } = await data.index();
  const rev = meta.dataset_revision;
  document.getElementById("model").textContent = meta.model_version;
  const ds = document.getElementById("dataset");
  ds.href = `https://huggingface.co/datasets/${meta.dataset_repo}/tree/${rev}`;
  ds.textContent = `${meta.dataset_repo} @ ${rev.slice(0, 7)}`;
}

let resizeTimer;
window.addEventListener("resize", () => {
  // Charts are drawn at their on-screen width; redraw when that changes a lot (rotation).
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (Math.abs(main.clientWidth - lastWidth) > 80) { lastWidth = main.clientWidth; render(); } }, 250);
});
let lastWidth = main.clientWidth;
window.addEventListener("hashchange", render);
render();
footer();

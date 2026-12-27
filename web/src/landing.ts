import results from "../../eval/results.json";
import "./base.css";
import "./landing.css";

// The figures come straight from the evaluation output, so the page can't drift from it.
const LABELS: Record<string, string> = {
  "Baseline: fixed windows, vector search": "Fixed windows, vector search (baseline)",
  "Structured passages, vector search": "Passages that follow the document’s structure",
  "+ title and headings embedded": "Headings included in the search",
  "+ keyword search, cross-encoder order": "Keyword search and close reading",
  "+ fused with vector order (Sidenote)": "Both rankings combined (Sidenote)",
};
const rows = Object.entries(results.retrieval);
const total = rows[0]![1].held_out.ranks.length;

document.getElementById("bars")!.replaceChildren(
  ...rows.map(([name, { held_out }], index) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = LABELS[name] ?? name;
    const value = document.createElement("dd");
    const bar = document.createElement("span");
    bar.style.width = `${(held_out["hit@1"] / total) * 100}%`;
    bar.title = `First passage: ${held_out["hit@1"]} of ${total}. Top six: ${held_out["hit@6"]} of ${total}.`;
    if (index === rows.length - 1) bar.className = "final";
    value.append(bar, String(held_out["hit@1"]));
    row.append(term, value);
    return row;
  }),
);
const fill = (id: string, value: number) => {
  document.getElementById(id)!.textContent = String(value);
};
const [baseline, final] = [rows[0]![1], rows.at(-1)![1]];
fill("missed", total - final.held_out["hit@6"]);
fill("all-final", final.all["hit@1"]);
fill("all-baseline", baseline.all["hit@1"]);

// The demo is a static site, so there is no live API reference to open.
if (import.meta.env.MODE === "demo") {
  document
    .querySelector("#api-reference")!
    .setAttribute("href", "https://github.com/yatharthbajare/rag-document-intelligence#api");
}

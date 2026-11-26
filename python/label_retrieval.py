"""Generate data/label_retrieval.html, a local relevance and failure review sheet."""

import json
from random import Random

from evaluate import REPO_ROOT, read_json

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aesthetic Finder evaluation</title>
<style>
  body { max-width: 76rem; margin: auto; padding: 1rem; font: 1rem/1.5 system-ui; background: #f8f7f2; color: #191c19; }
  button, select, input { font: inherit; }
  button, select { padding: .3rem .5rem; }
  button { cursor: pointer; }
  button:disabled { cursor: default; }
  nav { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 12rem), 1fr)); gap: 1rem; }
  figure { margin: 0; }
  .grid figure img { width: 100%; height: 9rem; object-fit: contain; background: #edece5; }
  .pair { display: flex; flex-wrap: wrap; gap: 1rem; }
  .pair img { width: min(15rem, 80vw); height: 10rem; object-fit: contain; }
  article { border-top: 1px solid #a3a799; margin-top: 1rem; padding: 1rem 0; }
</style>
</head>
<body>
<h1>Aesthetic Finder evaluation</h1>
<p>Judge each image against the query. Use Relevant or Irrelevant and leave uncertain images unreviewed. Candidates from both models are pooled and shuffled.</p>
<nav aria-label="Review controls">
  <button id="export" type="button">Export labels</button>
  <label>Import labels <input type="file" id="import" accept=".json,application/json"></label>
  <span id="status" role="status"></span>
</nav>
<h2>Vibe relevance</h2>
<nav aria-label="Query navigation">
  <label>Query <select id="query"></select></label>
  <button id="prev" type="button">Previous</button>
  <button id="next" type="button">Next</button>
  <span id="progress" aria-live="polite"></span>
</nav>
<div id="candidates" class="grid"></div>
<h2>Caption retrieval failures</h2>
<p>Compare the paired image with the first result and select the main cause. A truncation flag shows that tokens were dropped. Review the caption before deciding whether that explains the miss.</p>
<label>Model <select id="model"></select></label>
<div id="failures"></div>
<script type="application/json" id="review">__REVIEW_JSON__</script>
<script>
"use strict";
const review = JSON.parse(document.querySelector("#review").textContent);
const element = id => document.getElementById(id);
const querySelect = element("query");
const modelSelect = element("model");
const status = element("status");
const causes = {
  unreviewed: "Unreviewed",
  very_similar_images: "Very similar images",
  abstract_captions: "Abstract caption",
  truncation: "Truncation",
  other: "Other"
};
const storageKey = "aesthetic-finder-review-" + review.review_id;
let labels = {review_id: review.review_id, relevance: {}, failure_causes: {}};
try {
  const saved = localStorage.getItem(storageKey);
  if (saved) labels = JSON.parse(saved);
} catch {}

function save() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(labels));
  } catch {
    status.textContent = "Export labels to keep your work.";
  }
}

function figureFor(id, caption) {
  const figure = document.createElement("figure");
  const image = document.createElement("img");
  const label = document.createElement("figcaption");
  image.src = "../web/public/thumbs/" + encodeURIComponent(id) + ".webp";
  image.alt = caption;
  image.loading = "lazy";
  label.textContent = caption;
  figure.append(image, label);
  return figure;
}

function showProgress(query) {
  const judgements = labels.relevance[query.id];
  const count = query.ids.filter(id => typeof judgements[id] === "boolean").length;
  element("progress").textContent = count + "/" + query.ids.length + " candidates labelled";
}

function showQuery() {
  const query = review.queries[querySelect.selectedIndex];
  const target = element("candidates");
  target.replaceChildren();
  const judgements = labels.relevance[query.id] ??= {};
  query.ids.forEach((id, index) => {
    const figure = figureFor(id, "Candidate " + (index + 1));
    const field = document.createElement("select");
    field.setAttribute("aria-label", "Relevance of candidate " + (index + 1));
    field.add(new Option("Unreviewed", ""));
    field.add(new Option("Relevant", "yes"));
    field.add(new Option("Irrelevant", "no"));
    if (typeof judgements[id] === "boolean") field.value = judgements[id] ? "yes" : "no";
    field.addEventListener("change", () => {
      if (field.value === "") delete judgements[id];
      else judgements[id] = field.value === "yes";
      save();
      showProgress(query);
    });
    figure.append(field);
    target.append(figure);
  });
  element("prev").disabled = querySelect.selectedIndex === 0;
  element("next").disabled = querySelect.selectedIndex === review.queries.length - 1;
  showProgress(query);
}

function showFailures() {
  const model = modelSelect.value;
  const target = element("failures");
  target.replaceChildren();
  const judgements = labels.failure_causes[model] ??= {};
  for (const miss of review.failures[model]) {
    const card = document.createElement("article");
    const detail = document.createElement("p");
    detail.textContent = "Paired image rank: " + miss.rank
      + " · Caption truncated: " + (miss.truncated ? "yes" : "no");
    const caption = document.createElement("p");
    caption.textContent = miss.caption;
    const pair = document.createElement("div");
    pair.className = "pair";
    pair.append(figureFor(miss.id, "Paired image"), figureFor(miss.top_result_id, "Rank 1"));
    const field = document.createElement("select");
    field.setAttribute("aria-label", "Main cause for miss at rank " + miss.rank);
    for (const [key, name] of Object.entries(causes)) field.add(new Option(name, key));
    field.value = judgements[miss.id] ?? "unreviewed";
    field.addEventListener("change", () => {
      judgements[miss.id] = field.value;
      save();
    });
    card.append(detail, caption);
    if (miss.truncated) {
      const retained = document.createElement("p");
      retained.textContent = "Text kept by CLIP tokenizer: " + miss.retained_caption;
      card.append(retained);
    }
    card.append(pair, field);
    target.append(card);
  }
}

review.queries.forEach(query => querySelect.add(new Option(query.text, query.id)));
Object.keys(review.failures).forEach(model => modelSelect.add(new Option(model, model)));
querySelect.addEventListener("change", showQuery);
modelSelect.addEventListener("change", showFailures);
element("prev").addEventListener("click", () => { querySelect.selectedIndex--; showQuery(); });
element("next").addEventListener("click", () => { querySelect.selectedIndex++; showQuery(); });
element("export").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(labels, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "evaluation_labels.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = "Exported labels.";
});
element("import").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const imported = JSON.parse(await file.text());
    if (imported.review_id !== review.review_id) throw new Error("Labels belong to a different review.");
    const isObject = value => value && typeof value === "object" && !Array.isArray(value);
    if (!isObject(imported.relevance) || !isObject(imported.failure_causes)
        || !Object.values(imported.relevance).every(isObject)
        || !Object.values(imported.failure_causes).every(isObject)) {
      throw new Error("Invalid labels file.");
    }
    labels = imported;
    save();
    showQuery();
    showFailures();
    status.textContent = "Imported labels.";
  } catch (error) {
    status.textContent = error.message;
  }
  event.target.value = "";
});
showQuery();
showFailures();
</script>
</body>
</html>
"""


def make_review(run):
    rng = Random(42)
    queries = []
    for query in run["vibe_queries"]:
        candidates = list(dict.fromkeys(
            image_id
            for result in run["models"].values()
            for image_id in result["vibe_rankings"][query["id"]]
        ))
        rng.shuffle(candidates)
        queries.append({**query, "ids": candidates})
    failures = {
        model: result["worst_misses"]
        for model, result in run["models"].items()
    }
    return {"review_id": run["review_id"], "queries": queries, "failures": failures}


def main():
    run = read_json(REPO_ROOT / "data/evaluation_run.json")
    review = json.dumps(make_review(run), ensure_ascii=False).replace("<", "\\u003c")
    path = REPO_ROOT / "data/label_retrieval.html"
    path.write_text(HTML.replace("__REVIEW_JSON__", review), encoding="utf-8")
    print(f"Open {path} in your browser.")


if __name__ == "__main__":
    main()

import { useEffect, useState } from "react";
import { assetUrl } from "./gallery-data";

const MODEL_NAMES = ["ViT-B-32", "ViT-B-16"] as const;
const DATASET = "https://huggingface.co/datasets/zhang0jhon/Aesthetic-4K";
const CAUSES: Record<string, string> = {
  very_similar_images: "Very similar images",
  abstract_captions: "Abstract caption",
  truncation: "Truncation",
  other: "Other",
};

type Failure = {
  id: string; top_result_id: string; model: string; caption: string;
  rank: number; truncated: boolean; cause: string; retained_caption?: string | null; top_result_caption?: string;
};
type ModelMetrics = {
  caption_retrieval: Record<string, number | null>;
  vibe_precision_at_10: number | null;
  performance: Record<string, number> | null;
};
type Metrics = {
  status: string;
  image_count: number | null;
  vibe_query_count: number;
  models: Partial<Record<typeof MODEL_NAMES[number], ModelMetrics>>;
  comparison: Record<string, string | null> | null;
  failure_cases?: Failure[];
};
type Pilot = { image_count: number; cases: Failure[] };

const measures = [
  { key: "recall_at_1", label: "Recall@1", group: "caption" },
  { key: "recall_at_5", label: "Recall@5", group: "caption" },
  { key: "recall_at_10", label: "Recall@10", group: "caption" },
  { key: "median_rank", label: "Median rank", group: "caption" },
  { key: "vibe_precision_at_10", label: "Vibe precision@10", group: "vibe" },
  { key: "image_encode_seconds", label: "Image encoding time", group: "performance", suffix: " s" },
  { key: "vibe_encode_seconds", label: "Vibe encoding time", group: "performance", suffix: " s" },
  { key: "model_parameter_bytes", label: "Model parameters in memory", group: "performance", suffix: " MB", scale: 1e6 },
  { key: "image_index_bytes", label: "Image index size", group: "performance", suffix: " MB", scale: 1e6 },
] as const;

function modelLabel(model: string) { return model.replace("ViT-B-", "ViT-B/"); }

function display(value: number | null | undefined, measure: typeof measures[number]) {
  if (value == null || !Number.isFinite(value)) return "Pending";
  if (measure.key.startsWith("recall") || measure.group === "vibe") return `${(100 * value).toFixed(1)}%`;
  if ("suffix" in measure) return `${(value / ("scale" in measure ? measure.scale : 1)).toFixed(2)}${measure.suffix}`;
  return String(value);
}

async function fetchJson<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(assetUrl(path), { signal });
  if (!response.ok) throw new Error("Evaluation data could not be loaded.");
  return response.json() as Promise<T>;
}

export default function Evaluation() {
  const [metrics, setMetrics] = useState<Metrics>();
  const [pilot, setPilot] = useState<Pilot>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    fetchJson<Metrics>("data/metrics.json", controller.signal)
      .then((value) => {
        if (!value?.models) throw new Error("Evaluation data has an unexpected format.");
        setMetrics(value);
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "Evaluation data could not be loaded.");
      });
    fetchJson<Pilot>("data/failure_examples.json", controller.signal).then(setPilot).catch(() => {});
    return () => controller.abort();
  }, [attempt]);

  const benchmarkCases = metrics?.failure_cases ?? [];
  const benchmarkIds = new Set(benchmarkCases.map((item) => item.id));
  const cases = [
    ...benchmarkCases.map((item) => ({ item, fromPilot: false })),
    ...(pilot?.cases ?? []).filter((item) => !benchmarkIds.has(item.id)).map((item) => ({ item, fromPilot: true })),
  ].slice(0, 6);
  const hasPilot = cases.some(({ fromPilot }) => fromPilot);

  return (
    <main className="shell evaluation">
      <h1>Evaluation</h1>
      <section aria-labelledby="comparison">
        <h2 id="comparison">Model comparison</h2>
        {!metrics && !error && <p role="status">Loading evaluation…</p>}
        {error && (
          <div className="state" role="alert">
            <p>{error}</p>
            <button className="quiet-button" type="button" onClick={() => setAttempt((n) => n + 1)}>Retry evaluation</button>
          </div>
        )}
        {metrics && (
          <>
            <p>{metrics.image_count == null
              ? "The full benchmark is pending. Precision@10 also requires human relevance labels."
              : `Caption retrieval was measured on ${metrics.image_count.toLocaleString()} images. Vibe precision@10 uses up to ${metrics.vibe_query_count} human-labelled queries.`}</p>
            <div className="table-wrap" role="region" aria-label="Model metrics" tabIndex={0}>
              <table>
                <thead><tr><th scope="col">Measure</th>{MODEL_NAMES.map((model) => <th key={model} scope="col">{modelLabel(model)}</th>)}<th scope="col">Better</th></tr></thead>
                <tbody>{measures.map((measure) => {
                  const winner = metrics.comparison?.[measure.group === "performance" ? `lowest_${measure.key}` : measure.key];
                  return (
                    <tr key={measure.key}>
                      <th scope="row">{measure.label}</th>
                      {MODEL_NAMES.map((model) => {
                        const values = metrics.models[model];
                        const value = measure.group === "caption" ? values?.caption_retrieval?.[measure.key]
                          : measure.group === "vibe" ? values?.vibe_precision_at_10
                            : values?.performance?.[measure.key];
                        return <td key={model}>{display(value, measure)}</td>;
                      })}
                      <td>{winner ? winner === "tie" ? "Tie" : modelLabel(winner) : "Pending"}</td>
                    </tr>
                  );
                })}</tbody>
              </table>
            </div>
          </>
        )}
      </section>
      <section aria-labelledby="failures">
        <h2 id="failures">Caption retrieval misses</h2>
        {hasPilot && <p>Pilot examples are observed top-1 misses from a {pilot?.image_count}-image ViT-B/32 run. The full benchmark uses a larger comparison set.</p>}
        {!hasPilot && cases.length > 0 && <p>In each example the caption’s paired image ranked below another thumbnail.</p>}
        {!cases.length && <p>Failure examples will appear when measured retrieval results are available.</p>}
        <div className="failure-grid">
          {cases.map(({ item, fromPilot }) => {
            const thumbnailFolder = fromPilot ? "evaluation-thumbs" : "thumbs";
            return (
            <article className="failure" key={`${item.model}/${item.id}`}>
              <h3>{modelLabel(item.model)} · paired image at rank {item.rank}</h3>
              <p>{item.caption}</p>
              <div className="failure-pair">
                <figure>
                  <img src={assetUrl(`${thumbnailFolder}/${item.id}.webp`)} alt={item.caption} loading="lazy" />
                  <figcaption>Paired image</figcaption>
                </figure>
                <figure>
                  <img src={assetUrl(`${thumbnailFolder}/${item.top_result_id}.webp`)} alt={item.top_result_caption ?? "First-ranked thumbnail for this query"} loading="lazy" />
                  <figcaption>First result</figcaption>
                </figure>
              </div>
              <p className="credit">
                <a href={DATASET} target="_blank" rel="noreferrer">Aesthetic-4K</a>
                {fromPilot && " · Pilot run"}
                {item.truncated && " · Caption truncated"}
                {CAUSES[item.cause] && ` · ${CAUSES[item.cause]}`}
              </p>
            </article>
            );
          })}
        </div>
      </section>
      <section className="limitations" aria-labelledby="limitations">
        <h2 id="limitations">Limitations</h2>
        <ul>
          <li>GPT-4o generated the captions. CLIP truncates long captions to 77 tokens, including start and end tokens.</li>
          <li>Caption recall counts only the paired image as correct. A different image can still fit the caption.</li>
          <li>Precision@10 depends on the 40 selected vibes and the reviewer’s judgments. Palette similarity captures colour, which can miss the scene or mood.</li>
          <li>Benchmark timing comes from the offline Python run. The gallery uses quantized browser text inference and only ViT-B/32 serves live search.</li>
        </ul>
      </section>
    </main>
  );
}

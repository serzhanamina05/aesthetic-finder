import { decodeIndex, normalize, rank } from "./ranking";
import { createPaletteScorer } from "./palette";
import type { SearchReply, SearchRequest } from "./search-protocol";

let index: Promise<Float32Array> | undefined;
let encoder: Promise<(query: string) => Promise<Float32Array>> | undefined;
type TextSearch = Extract<SearchRequest, { kind: "search" }>;

let latest: TextSearch | undefined;
let scorePalette: ReturnType<typeof createPaletteScorer> | undefined;
let previousText: { query: string; vector: Float32Array } | undefined;
let running = false;

function reply(message: SearchReply): void {
  self.postMessage(message);
}

function loadVectors(request: SearchRequest): Promise<Float32Array> {
  index ??= fetch(request.embeddingsUrl)
    .then((response) => {
      if (!response.ok) throw new Error("The image embeddings could not be loaded.");
      return response.arrayBuffer();
    })
    .then((buffer) => decodeIndex(buffer, request.count, request.dimension))
    .catch((error: unknown) => {
      index = undefined;
      throw error;
    });
  return index;
}

async function loadEncoder(progress: (percent: number) => void) {
  const [{ env }, { loadTextEncoder }] = await Promise.all([
    import("@huggingface/transformers"),
    import("./clip-text"),
  ]);
  if (env.backends.onnx.wasm) {
    // One WASM thread works on GitHub Pages without cross-origin isolation.
    env.backends.onnx.wasm.numThreads = 1;
    env.backends.onnx.wasm.wasmPaths = {
      mjs: new URL("../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.mjs", import.meta.url).href,
      wasm: new URL("../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.wasm", import.meta.url).href,
    };
  }
  env.allowLocalModels = false;
  return loadTextEncoder("wasm", (event) => {
    if (event.status === "progress" && event.file === "onnx/text_model_q4f16.onnx" && event.total > 0) {
      progress(Math.round(event.progress));
    }
  });
}

async function search(request: TextSearch): Promise<void> {
  const { requestId, query, colors, dimension } = request;
  const similarities = colors.length ? scorePalette?.(colors) : undefined;
  if (!query) {
    const rows = Array.from(similarities ?? [], (score, row) => ({ score, row }))
      .sort((a, b) => b.score - a.score || a.row - b.row)
      .slice(0, 60)
      .map(({ row }) => row);
    reply({ requestId, type: "results", rows });
    return;
  }

  if (!encoder) {
    reply({ requestId, type: "phase", phase: "loading" });
    encoder = loadEncoder((percent) => {
      reply({ requestId: latest?.requestId ?? requestId, type: "progress", percent });
    }).catch((error: unknown) => {
      encoder = undefined;
      console.error("CLIP text encoder failed to load", error);
      throw new Error("The text model could not load. Check your connection and try again.");
    });
  }

  const [vectors, encode] = await Promise.all([loadVectors(request), encoder]);
  if (latest) return;
  reply({ requestId, type: "phase", phase: "encoding" });
  if (previousText?.query !== query) previousText = { query, vector: normalize(await encode(query)) };
  // A colour match can add at most 0.12 to text cosine; other results remain eligible.
  const boost = similarities?.map((score) => 0.12 * score);
  const matches = rank(vectors, previousText.vector, dimension, 60, { boost });
  reply({ requestId, type: "results", rows: matches.map(({ row }) => row) });
}

async function related(request: Extract<SearchRequest, { kind: "related" }>): Promise<void> {
  const { requestId, row, dimension, count } = request;
  if (!Number.isInteger(row) || row < 0 || row >= count) throw new Error("This image is missing from the index.");
  const vectors = await loadVectors(request);
  const selected = vectors.subarray(row * dimension, (row + 1) * dimension);
  const matches = rank(vectors, selected, dimension, 12, { exclude: row });
  reply({ requestId, type: "results", rows: matches.map((match) => match.row) });
}

async function answer<T extends SearchRequest>(request: T, job: (data: T) => Promise<void>) {
  try {
    await job(request);
  } catch (error) {
    reply({
      requestId: request.requestId,
      type: "error",
      message: error instanceof Error ? error.message : "The request could not finish.",
    });
  }
}

self.addEventListener("message", async (event: MessageEvent<SearchRequest>) => {
  const request = event.data;
  if (request.kind === "related") {
    void answer(request, related);
    return;
  }
  // Cache palettes even if a newer search replaces this one in the queue.
  if (request.palettes) scorePalette = createPaletteScorer(request.palettes);
  latest = { ...request, palettes: undefined };
  if (running) return;
  running = true;
  while (latest) {
    const pending = latest;
    latest = undefined;
    await answer(pending, search);
  }
  running = false;
});

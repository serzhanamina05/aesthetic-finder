import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { loadTextEncoder, MODEL_ID } from "../src/clip-text.ts";
import { normalize } from "../src/ranking.ts";

const reference = process.argv[2];
if (!reference) throw new Error("Pass the JSON exported by python-parity.py.");
const queries = JSON.parse(await readFile(reference, "utf8"));
assert.equal(queries.length, 10);
const encode = await loadTextEncoder("cpu", undefined, "fp32", process.env.CLIP_TEST_ASSETS ?? MODEL_ID);
const cosines = [];
for (const { query, vector } of queries) {
  const observed = normalize(await encode(query));
  assert.equal(observed.length, vector.length);
  const dot = observed.reduce((sum, value, i) => sum + value * vector[i], 0);
  const observedNorm = Math.hypot(...observed);
  const referenceNorm = Math.hypot(...vector);
  const cosine = Math.min(1, dot / (observedNorm * referenceNorm));
  cosines.push({ query, cosine });
}
const minimum = Math.min(...cosines.map((item) => item.cosine));
const mean = cosines.reduce((sum, item) => sum + item.cosine, 0) / cosines.length;
console.log(JSON.stringify({ provider: "ONNX Runtime CPU", dtype: "fp32", minimum, mean, cosines }, null, 2));
assert(minimum >= 0.999, "Full precision ONNX control below 0.999 cosine");

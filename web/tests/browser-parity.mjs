import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import { launch, target, useLocalModelFiles } from "./browser-support.mjs";

const [referencePath, assetDirectory = new URL("../dist/assets/", import.meta.url)] = process.argv.slice(2);
if (!referencePath) throw new Error("Pass the JSON exported by python-parity.py.");
const queries = JSON.parse(await readFile(referencePath, "utf8"));
assert.equal(queries.length, 10);
assert(queries.some(({ text_tokens }) => text_tokens > 75), "Use at least one truncated query");

const assets = await readdir(assetDirectory);
function asset(match) {
  const file = assets.filter((name) => match.test(name));
  assert.equal(file.length, 1, `Expected one built asset matching ${match}`);
  return new URL("assets/" + file[0], target).href;
}
const paths = {
  encoder: asset(/^clip-text-.*\.js$/),
  runtime: asset(/^transformers\.web-.*\.js$/),
  mjs: asset(/^ort-wasm-.*\.mjs$/),
  wasm: asset(/^ort-wasm-.*\.wasm$/),
};
const threshold = 0.95;
const browser = await launch();
try {
  const context = await browser.newContext();
  await useLocalModelFiles(context);
  const page = await context.newPage();
  await page.goto(target);
  const measured = await page.evaluate(async ({ paths, queries }) => {
    const [{ loadTextEncoder }, { env }] = await Promise.all([import(paths.encoder), import(paths.runtime)]);
    env.allowLocalModels = false;
    env.backends.onnx.wasm.numThreads = 1;
    env.backends.onnx.wasm.wasmPaths = { mjs: paths.mjs, wasm: paths.wasm };
    function cosine(a, b) {
      if (a.length !== b.length || a.length !== 512) throw new Error("Expected two 512D vectors.");
      let dot = 0, a2 = 0, b2 = 0;
      for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        a2 += a[i] ** 2;
        b2 += b[i] ** 2;
      }
      return dot / Math.sqrt(a2 * b2);
    }
    const encode = await loadTextEncoder("wasm");
    const rows = [];
    for (const item of queries) {
      rows.push({
        query: item.query,
        text_tokens: item.text_tokens,
        cosine: cosine(await encode(item.query), item.vector),
      });
    }
    return rows;
  }, { paths, queries });

  const values = measured.map((row) => row.cosine);
  const minimum = Math.min(...values);
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  console.log(JSON.stringify({ dtype: "q4f16", minimum, mean, threshold, queries: measured }, null, 2));
  assert(minimum >= threshold, "Q4F16 below the minimum cosine threshold.");
} finally {
  await browser.close();
}

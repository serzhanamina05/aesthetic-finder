import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeIndex, normalize, rank } from "../src/ranking.ts";
import { createPaletteScorer, hexToLab } from "../src/palette.ts";
import { normalizeQuery } from "../src/query.ts";

test("decodes half floats, restores unit norms and ranks by cosine", () => {
  const buffer = new ArrayBuffer(16);
  const data = new DataView(buffer);
  [0x4000, 0, 0, 0x3c00, 0xbc00, 0, 0x3c00, 0].forEach((bits, i) => data.setUint16(2 * i, bits, true));
  const vectors = decodeIndex(buffer, 4, 2);
  assert.deepEqual([...vectors], [1, 0, 0, 1, -1, 0, 1, 0]);
  const query = normalize(new Float32Array([4, 0]));
  assert.deepEqual(rank(vectors, query, 2), [
    { row: 0, score: 1 }, { row: 3, score: 1 }, { row: 1, score: 0 }, { row: 2, score: -1 },
  ]);
  assert.deepEqual(rank(vectors, query, 2, 1, { exclude: 0 }), [{ row: 3, score: 1 }]);
  assert.throws(() => decodeIndex(buffer, 5, 2), /different sizes/);
  assert.throws(() => normalize(new Float32Array(2)), /invalid norm/);
});

test("Lab distance prefers nearby swatches and can boost ranking", () => {
  assert.deepEqual(hexToLab("#000000"), [0, 0, 0]);
  assert.ok(Math.abs(hexToLab("#ffffff")[0] - 100) < 0.001);
  assert.equal(hexToLab("red"), undefined);
  const scorer = createPaletteScorer([["#0000ff"], ["#00fe00"], ["#00ff00"], []]);
  const scores = scorer(["#00ff00"]);
  assert.equal(scores[2], 1);
  assert.equal(scores[3], 0);
  assert.ok(scores[2] > scores[1] && scores[1] > scores[0]);
  assert.deepEqual([...scorer([])], [0, 0, 0, 0]);
  const vectors = normalize(new Float32Array([0.1, 1]));
  const candidates = new Float32Array([1, 0, vectors[1], vectors[0]]);
  const query = new Float32Array([1, 0]);
  assert.equal(rank(candidates, query, 2)[0].row, 0);
  assert.equal(rank(candidates, query, 2, 60, { boost: scores.map(s => s * 0.12) })[0].row, 1);
});

test("normalizes whitespace and Unicode without changing case or splitting a code point", () => {
  assert.equal(normalizeQuery("  Foggy\t morning,\n muted green  "), "Foggy morning, muted green");
  assert.equal(normalizeQuery("Cafe\u0301"), "Café");
  assert.equal(normalizeQuery("\t \n"), "");
  assert.equal(normalizeQuery("🌿".repeat(501)), "🌿".repeat(500));
});

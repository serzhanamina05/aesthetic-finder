function fromFloat16(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

function normalizeRange(vector: Float32Array, offset: number, length: number): void {
  let squaredNorm = 0;
  for (let j = offset; j < offset + length; j++) squaredNorm += vector[j] ** 2;
  if (!Number.isFinite(squaredNorm) || squaredNorm === 0) {
    throw new Error("An embedding vector has an invalid norm.");
  }
  const norm = Math.sqrt(squaredNorm);
  for (let j = offset; j < offset + length; j++) vector[j] /= norm;
}

export function normalize(vector: Float32Array): Float32Array {
  normalizeRange(vector, 0, vector.length);
  return vector;
}

export function decodeIndex(buffer: ArrayBuffer, rows: number, dimension: number): Float32Array {
  if (buffer.byteLength !== rows * dimension * 2) {
    throw new Error("Image embeddings and index have different sizes.");
  }
  const data = new DataView(buffer);
  const vectors = new Float32Array(rows * dimension);
  for (let i = 0; i < vectors.length; i++) vectors[i] = fromFloat16(data.getUint16(i * 2, true));
  // Re-normalize once to undo the small norm drift caused by float16 storage.
  for (let i = 0; i < vectors.length; i += dimension) normalizeRange(vectors, i, dimension);
  return vectors;
}

export function rank(
  vectors: Float32Array,
  query: Float32Array,
  dimension: number,
  limit = 60,
  options: { boost?: Float32Array; exclude?: number } = {},
): { row: number; score: number }[] {
  if (query.length !== dimension) throw new Error("The query embedding has the wrong dimension.");
  const matches = [];
  for (let offset = 0; offset < vectors.length; offset += dimension) {
    const row = offset / dimension;
    if (row === options.exclude) continue;
    let score = options.boost?.[row] ?? 0;
    for (let j = 0; j < dimension; j++) score += vectors[offset + j] * query[j];
    matches.push({ row, score });
  }
  matches.sort((a, b) => b.score - a.score || a.row - b.row);
  return matches.slice(0, limit);
}

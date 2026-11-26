type Lab = [number, number, number];

export function hexToLab(hex: string): Lab | undefined {
  if (!/^#[\da-f]{6}$/i.test(hex)) return;
  const channels = [1, 3, 5].map((start) => {
    const s = Number.parseInt(hex.slice(start, start + 2), 16) / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  const [r, g, b] = channels;
  const transform = (value: number) => value > 216 / 24389
    ? Math.cbrt(value)
    : ((24389 / 27) * value + 16) / 116;
  const x = transform((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047);
  const y = transform(0.2126729 * r + 0.7151522 * g + 0.072175 * b);
  const z = transform((0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

function toLab(colors: string[]): Lab[] {
  return colors.map(hexToLab).filter((color): color is Lab => Boolean(color));
}

export function createPaletteScorer(palettes: string[][]) {
  const indexed = palettes.map(toLab);
  return (selected: string[]): Float32Array => {
    const filters = toLab(selected);
    return Float32Array.from(indexed, (palette) => {
      if (!filters.length || !palette.length) return 0;
      let similarity = 0;
      for (const [l, a, b] of filters) {
        let closest = Infinity;
        for (const [pl, pa, pb] of palette) {
          closest = Math.min(closest, (l - pl) ** 2 + (a - pa) ** 2 + (b - pb) ** 2);
        }
        // CIE76 distance in Lab space. A ΔE of 20 contributes exp(-1/2).
        similarity += Math.exp(-closest / (2 * 20 ** 2));
      }
      return similarity / filters.length;
    });
  };
}

export const measurements = [
  ["Alın–burun açısı", ["glabella", "nasion", "pronasale"], "°"],
  ["Burun–dudak açısı", ["pronasale", "subnasale", "labrale_superius"], "°"],
  ["Burun uzunluğu", ["nasion", "pronasale"], "mm"],
  ["Burun ucu çıkıklığı", ["subnasale", "pronasale"], "mm"],
];

export function pointAt(positions, index) {
  return [...positions.slice(index * 3, index * 3 + 3)];
}

export function measure(positions, anchors = {}) {
  return measurements.flatMap(([name, keys, unit]) => {
    const indices = keys.map((key) => anchors[key]);
    if (!indices.every((index) => Number.isInteger(index) && index >= 0 && index * 3 + 2 < positions.length)) return [];
    const [a, b, c] = indices.map((index) => pointAt(positions, index));
    const ab = a.map((x, i) => x - b[i]);
    if (!c) return [{ name, indices, unit, value: 1000 * Math.hypot(...ab) }];
    const cb = c.map((x, i) => x - b[i]);
    const length = Math.hypot(...ab) * Math.hypot(...cb);
    if (length < 1e-12) return [];
    const cosine = ab.reduce((total, x, i) => total + x * cb[i], 0) / length;
    return [{ name, indices, unit, value: Math.acos(Math.max(-1, Math.min(1, cosine))) * 180 / Math.PI }];
  });
}

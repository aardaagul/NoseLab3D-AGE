import tools from "../../shared/tools.json" with { type: "json" };

export { tools };
export const zeroValues = () => Object.fromEntries(Object.keys(tools).map((id) => [id, 0]));

export function smoothSide(offset) {
  const x = Math.max(-1, Math.min(1, offset / 0.009));
  return x * (1.5 - 0.5 * x * x);
}

export function deform(original, regions, applied) {
  const next = original.slice();
  for (const id of Object.keys(tools)) {
    const value = applied[id];
    if (!value || !regions[id]) continue;
    const { indices, weights, pivot } = regions[id];
    indices.forEach((index, offset) => {
      const weight = weights[offset];
      const i = index * 3;
      if (id === "tip_rotation") {
        const angle = -value * weight * Math.PI / 180;
        const y = next[i + 1] - pivot[1];
        const z = next[i + 2] - pivot[2];
        next[i + 1] = pivot[1] + y * Math.cos(angle) - z * Math.sin(angle);
        next[i + 2] = pivot[2] + y * Math.sin(angle) + z * Math.cos(angle);
      } else if (id.endsWith("_width") || id === "alar_flare") {
        next[i] += smoothSide(original[i] - pivot[0]) * value * weight / 2000;
      } else if (id === "straightening") {
        next[i] -= value * weight * pivot[0] / 100;
      } else if (id === "nose_length" || id === "columella") {
        const metres = value * weight / 1000;
        next[i + 1] -= metres * (id === "nose_length" ? 0.94 : 0.97);
        next[i + 2] += metres * (id === "nose_length" ? 0.34 : 0.24);
      } else {
        next[i + 2] += value * weight / 1000;
      }
    });
  }
  return next;
}

export function prepareElasticEdit(original, triangles, source, regions) {
  const groups = new Map();
  const tools = Object.entries(regions).map(([id, { indices, weights }]) => {
    const controls = new Map();
    indices.forEach((index, i) => {
      const key = source[index];
      if (!groups.has(key)) groups.set(key, { id: groups.size, offsets: [], neighbors: new Map() });
      controls.set(groups.get(key).id, weights[i]);
    });
    return { id, controls };
  });
  source.forEach((key, index) => groups.get(key)?.offsets.push(index * 3));
  for (let i = 0; i < triangles.length; i += 3) {
    for (let corner = 0; corner < 3; corner++) {
      const a = triangles[i + corner];
      const group = groups.get(source[a]);
      if (!group) continue;
      for (const neighbor of [triangles[i + (corner + 1) % 3], triangles[i + (corner + 2) % 3]]) {
        const key = source[neighbor];
        if (key === source[a] || group.neighbors.has(key)) continue;
        const distance = Math.hypot(original[3 * a] - original[3 * neighbor],
          original[3 * a + 1] - original[3 * neighbor + 1], original[3 * a + 2] - original[3 * neighbor + 2]);
        group.neighbors.set(key, 1 / Math.max(0.001, distance));
      }
    }
  }
  return { tools, groups: [...groups.values()].map(({ id, offsets, neighbors }) => {
    const sum = [...neighbors.values()].reduce((total, weight) => total + weight, 0);
    const links = [...neighbors].filter(([key]) => groups.has(key))
      .map(([key, weight]) => [3 * groups.get(key).id, weight / sum]);
    return { index: id, offsets, links };
  }) };
}

export function relaxEdit(original, proposal, applied, elastic) {
  const amount = new Float32Array(elastic.groups.length);
  for (const { id, controls } of elastic.tools) {
    if (!applied[id]) continue;
    for (const [index, weight] of controls) amount[index] = Math.max(amount[index], weight);
  }
  const raw = new Float64Array(amount.length * 3);
  const movable = [];
  for (const { index, offsets: [offset], links } of elastic.groups) {
    if (!amount[index]) continue;
    const i = index * 3;
    for (let axis = 0; axis < 3; axis++) raw[i + axis] = proposal[offset + axis] - original[offset + axis];
    if (!(raw[i] || raw[i + 1] || raw[i + 2]) || !links.length) continue;
    const t = Math.max(0, Math.min(1, (amount[index] - .60) / .38));
    const blend = .88 * (1 - t * t * (3 - 2 * t));
    if (blend > 0) movable.push({ index, links, blend });
  }
  let previous = raw.slice();
  let current = raw.slice();
  // Screened Laplacian on displacement only, with fixed edges and tool handles.
  for (let pass = 0; pass < 26; pass++) {
    for (const { index, links, blend } of movable) {
      for (let axis = 0; axis < 3; axis++) {
        const i = index * 3 + axis;
        let average = 0;
        for (const [neighbor, weight] of links) average += previous[neighbor + axis] * weight;
        current[i] = raw[i] * (1 - blend) + average * blend;
      }
    }
    [previous, current] = [current, previous];
  }
  for (const { index, offsets } of elastic.groups) {
    if (!amount[index]) continue;
    for (const offset of offsets) for (let axis = 0; axis < 3; axis++) {
      proposal[offset + axis] = original[offset + axis] + previous[index * 3 + axis];
    }
  }
  return proposal;
}

function cross(points, a, b, c) {
  const abx = points[b] - points[a], aby = points[b + 1] - points[a + 1], abz = points[b + 2] - points[a + 2];
  const acx = points[c] - points[a], acy = points[c + 1] - points[a + 1], acz = points[c + 2] - points[a + 2];
  return [aby * acz - abz * acy, abz * acx - abx * acz, abx * acy - aby * acx];
}

export function stableDeformation(original, next, triangles) {
  for (let i = 0; i < triangles.length; i += 3) {
    const a = 3 * triangles[i], b = 3 * triangles[i + 1], c = 3 * triangles[i + 2];
    if ([a, b, c].every((j) => original[j] === next[j] && original[j + 1] === next[j + 1] &&
        original[j + 2] === next[j + 2])) continue;
    const old = cross(original, a, b, c);
    const changed = cross(next, a, b, c);
    const area = old[0] ** 2 + old[1] ** 2 + old[2] ** 2;
    if (area < 1e-24) continue;
    const alignment = old[0] * changed[0] + old[1] * changed[1] + old[2] * changed[2];
    // A valid winding alone can leave a nearly collapsed or highly stretched texture triangle.
    const changedArea = changed[0] ** 2 + changed[1] ** 2 + changed[2] ** 2;
    if (!(alignment >= 0.22 * area && changedArea <= 2.5 ** 2 * area)) return false;
  }
  return true;
}

export function bestToolValue(previous, requested, step, accepts) {
  let low = 0;
  const direction = Math.sign(requested - previous);
  const start = direction > 0 ? Math.floor(previous / step + 1e-9) : Math.ceil(previous / step - 1e-9);
  let high = Math.abs(Math.round(requested / step) - start);
  const at = (ticks) => ticks ? Number(((start + direction * ticks) * step).toFixed(6)) : previous;
  while (high - low > 1) {
    const middle = Math.floor((high + low) / 2);
    if (accepts(at(middle))) low = middle;
    else high = middle;
  }
  return at(low);
}

function cornerNormals(points, a, b, c) {
  const face = cross(points, a, b, c);
  const magnitude = Math.hypot(...face);
  const corners = [a, b, c];
  return corners.map((index, k) => {
    const u = corners[(k + 1) % 3], v = corners[(k + 2) % 3];
    const dot = (points[u] - points[index]) * (points[v] - points[index]) +
      (points[u + 1] - points[index + 1]) * (points[v + 1] - points[index + 1]) +
      (points[u + 2] - points[index + 2]) * (points[v + 2] - points[index + 2]);
    const angle = magnitude ? Math.atan2(magnitude, dot) / magnitude : 0;
    return face.map((axis) => axis * angle);
  });
}

export function prepareEditNormals(original, triangles, source, regions) {
  const editable = new Set(Object.values(regions).flatMap(({ indices }) => indices.map((index) => source[index])));
  const rows = [];
  const affected = new Map();
  for (let i = 0; i < triangles.length; i += 3) {
    const ids = [triangles[i], triangles[i + 1], triangles[i + 2]];
    const keys = ids.map((index) => source[index]);
    if (!keys.some((key) => editable.has(key))) continue;
    const offsets = ids.map((index) => 3 * index);
    rows.push({ offsets, keys, normals: cornerNormals(original, ...offsets) });
    for (const key of keys) affected.set(key, { indices: [], reference: [0, 0, 0] });
  }
  source.forEach((key, index) => affected.get(key)?.indices.push(index * 3));
  // Normalize the change against the full baseline normal around the welded vertex.
  for (let i = 0; i < triangles.length; i += 3) {
    const ids = [triangles[i], triangles[i + 1], triangles[i + 2]];
    const groups = ids.map((index) => affected.get(source[index]));
    if (!groups.some(Boolean)) continue;
    cornerNormals(original, ...ids.map((index) => 3 * index)).forEach((value, k) => {
      const reference = groups[k]?.reference;
      if (reference) for (let axis = 0; axis < 3; axis++) reference[axis] += value[axis];
    });
  }
  for (const group of affected.values()) group.strength = Math.hypot(...group.reference);
  return { rows, affected };
}

export function editNormals(original, next, originalNormals, { rows, affected }) {
  const deltas = new Map();
  for (const { offsets, keys, normals } of rows) {
    if (offsets.every((i) => next[i] === original[i] && next[i + 1] === original[i + 1] &&
        next[i + 2] === original[i + 2])) continue;
    const deformed = cornerNormals(next, ...offsets);
    for (let k = 0; k < 3; k++) {
      const delta = deltas.get(keys[k]) ?? [0, 0, 0];
      for (let axis = 0; axis < 3; axis++) delta[axis] += deformed[k][axis] - normals[k][axis];
      deltas.set(keys[k], delta);
    }
  }
  const result = originalNormals.slice();
  for (const [key, delta] of deltas) {
    if (delta.every((axis) => axis === 0)) continue;
    const { indices, strength } = affected.get(key);
    if (strength < 1e-10) continue;
    for (const i of indices) {
      const x = originalNormals[i] + delta[0] / strength;
      const y = originalNormals[i + 1] + delta[1] / strength;
      const z = originalNormals[i + 2] + delta[2] / strength;
      const length = Math.hypot(x, y, z);
      if (length > 1e-10) result.set([x / length, y / length, z / length], i);
    }
  }
  return result;
}

export function readChanges(data, topology) {
  if (data?.schema_version !== "1.0" || data.topology_id !== topology) {
    throw new Error("Bu düzenleme dosyası açık modelin topolojisiyle eşleşmiyor.");
  }
  const values = data.applied;
  if (!values || Object.keys(values).some((id) => !(id in tools)) ||
      Object.entries(tools).some(([id, { min, max, tier }]) => {
        const value = values[id] ?? (tier === "extra" && !(id in values) ? 0 : NaN);
        return !Number.isFinite(value) || value < min || value > max;
      })) {
    throw new Error("Düzenleme değerleri geçersiz veya araç aralığının dışında.");
  }
  return { ...zeroValues(), ...values };
}

import test from "node:test";
import assert from "node:assert/strict";
import { bestToolValue, deform, editNormals, prepareEditNormals, prepareElasticEdit, readChanges, relaxEdit, smoothSide,
  stableDeformation, tools, zeroValues } from "../src/deform.js";
import { measure } from "../src/measurements.js";

const shapes = Object.fromEntries(Object.keys(tools).map((id) =>
  [id, { indices: [0, 1], weights: [1, 1], pivot: [0, 0, 0] }]));
const baseline = new Float32Array([0.01, 0, 0.02, -0.01, 0, 0.02, 0, 0.03, 0]);

test("elastic deformation softens a local displacement spike, with seam and handle positions tied", () => {
  const mesh = new Float32Array([0, 0, 0, .005, 0, 0, .005, .005, 0, .01, 0, 0, .005, 0, 0]);
  const triangles = [0, 1, 2, 4, 3, 2];
  const source = [0, 1, 2, 3, 1];
  const regions = { tip_projection: { indices: [0, 1, 2, 4], weights: [1, .2, .9, .2], pivot: [0, 0, 0] } };
  const parameters = { tip_projection: 2 };
  const grid = prepareElasticEdit(mesh, triangles, source, regions);
  const proposed = deform(mesh, regions, parameters);
  const edited = relaxEdit(mesh, proposed.slice(), parameters, grid);
  assert.ok(edited[5] > proposed[5]);
  assert.equal(edited[2], proposed[2]);
  assert.deepEqual(edited.slice(9, 12), mesh.slice(9, 12));
  assert.deepEqual(edited.slice(3, 6), edited.slice(12, 15));
  assert.deepEqual(relaxEdit(mesh, mesh.slice(), {}, grid), mesh);
});

test("zero is exact, each control uses model units, outside positions stay fixed", () => {
  assert.deepEqual(deform(baseline, shapes, zeroValues()), baseline);
  for (const id of ["dorsal_hump", "tip_projection"]) {
    const result = deform(baseline, shapes, { ...zeroValues(), [id]: 1 });
    assert.ok(Math.abs(result[2] - baseline[2] - 0.001) < 1e-8);
    assert.deepEqual(result.slice(6), baseline.slice(6));
  }
  for (const id of ["tip_width", "alar_base_width", "bridge_width"]) {
    const result = deform(baseline, shapes, { ...zeroValues(), [id]: -2 });
    assert.ok(Math.abs(result[0] - baseline[0] + 0.001) < 1e-8);
    assert.ok(Math.abs(result[3] - baseline[3] - 0.001) < 1e-8);
  }
  const rotated = deform(baseline, shapes, { ...zeroValues(), tip_rotation: 15 });
  assert.ok(Math.abs(rotated[1] - baseline[2] * Math.sin(Math.PI / 12)) < 1e-8);
});

test("changes survive serialization and incompatible edits are rejected", () => {
  const applied = { ...zeroValues(), dorsal_hump: -1 };
  const data = JSON.parse(JSON.stringify({ schema_version: "1.0", topology_id: "model", applied }));
  assert.deepEqual(readChanges(data, "model"), applied);
  assert.throws(() => readChanges(data, "other"));
  assert.throws(() => readChanges({ ...data, applied: { ...applied, tip_rotation: 20 } }, "model"));
  const old = Object.fromEntries(Object.keys(tools).filter((id) => tools[id].tier === "base").map((id) => [id, applied[id]]));
  assert.deepEqual(readChanges({ ...data, applied: old }, "model"), applied);
  const swapped = new Float32Array([...baseline.slice(3, 6), ...baseline.slice(0, 3), ...baseline.slice(6)]);
  assert.equal(stableDeformation(baseline, swapped, [0, 1, 2]), false);
});

test("lateral kernel is symmetric, exactly zero centrally and C1 at its saturation edge", () => {
  const h = 1e-7;
  assert.equal(smoothSide(0), 0);
  assert.equal(smoothSide(0.009), 1);
  assert.ok(Math.abs(smoothSide(-h) + smoothSide(h)) < 1e-10);
  assert.ok((1 - smoothSide(0.009 - h)) / h < 0.01);
});

test("measurements use degrees and metres converted to model mm", () => {
  const p = new Float64Array([0.01, 0, 0, 0, 0, 0, 0, 0.02, 0, 0, 0.02, 0.01, 0, 0.01, 0.01]);
  const result = measure(p, { glabella: 0, nasion: 1, pronasale: 2, subnasale: 3, labrale_superius: 4 });
  assert.deepEqual(result.map((entry) => entry.value), [90, 90, 20, 10]);
});

test("all tool range endpoints compose without flipping the synthetic control triangle", () => {
  const orderedTools = Object.entries(tools);
  for (let choice = 0; choice < 2 ** orderedTools.length; choice++) {
    const values = Object.fromEntries(orderedTools.map(([id, { min, max }], index) =>
      [id, choice & (1 << index) ? max : min]));
    const result = deform(baseline, shapes, values);
    assert.ok(result.every(Number.isFinite));
    assert.ok(stableDeformation(baseline, result, [0, 1, 2]));
    assert.deepEqual(result.slice(6), baseline.slice(6));
  }
});

test("tiny edits preserve the exported shading away from the edit and on both UV chart copies", () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 2]);
  const triangles = [0, 1, 2, 3, 4, 5];
  const source = [0, 1, 2, 0, 2, 5, 6];
  const normals = new Float32Array(Array.from({ length: 7 }, () => [0.3, 0, Math.sqrt(0.91)]).flat());
  const regions = { tip_projection: { indices: [1], weights: [1], pivot: [0, 0, 0] } };
  const surface = prepareEditNormals(positions, triangles, source, regions);
  assert.deepEqual(editNormals(positions, positions, normals, surface), normals);
  const next = deform(positions, regions, { tip_projection: 0.1 });
  const edited = editNormals(positions, next, normals, surface);
  assert.deepEqual(edited.slice(0, 3), edited.slice(9, 12));
  assert.deepEqual(edited.slice(6, 9), edited.slice(12, 15));
  assert.deepEqual(edited.slice(15), normals.slice(15));
  assert.ok(edited[0] < normals[0]);
  assert.ok(Math.abs(edited[0] - normals[0]) < 0.0001);
  assert.ok(Math.abs(Math.hypot(...edited.slice(0, 3)) - 1) < 1e-7);
});

test("the edit limit blocks planar texture collapse without a flip and finds the last usable tick", () => {
  const triangle = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const indices = [0, 1, 2];
  const accepts = (value) => {
    const pressed = triangle.slice();
    pressed[7] = 1 - value;
    return stableDeformation(triangle, pressed, indices);
  };
  assert.equal(accepts(0.8), false);
  assert.equal(accepts(-1.6), false);
  assert.equal(bestToolValue(0.2, 0.9, 0.1, accepts), 0.7);
  assert.equal(bestToolValue(0, -2, 0.1, accepts), -1.5);
  assert.equal(bestToolValue(0.7, 0.8, 0.1, accepts), 0.7);
  assert.equal(bestToolValue(0.25, 0.9, 0.1, accepts), 0.7);
});

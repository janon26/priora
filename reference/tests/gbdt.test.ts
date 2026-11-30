import { test } from "node:test";
import assert from "node:assert/strict";
import { flattenTree, loadModel, nextNode, predictMargin, shapValues } from "../lib/gbdt.ts";
import type { DumpNode, FlatTree } from "../lib/gbdt.ts";

// Deterministic PRNG
function rng(seed: number) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32); }

function randomTree(r: () => number, M: number, depth: number, count: number): DumpNode {
  if (depth === 0 || count < 4 || r() < 0.15) return { leaf_value: r() * 2 - 1, leaf_count: count };
  const lc = Math.max(1, Math.floor(count * (0.2 + 0.6 * r())));
  const mt = ["None", "Zero", "NaN"][Math.floor(r() * 3)];
  return {
    // few features + deep trees => repeated features along a path (exercises unwind)
    split_feature: Math.floor(r() * M), threshold: Math.round((r() * 4 - 2) * 100) / 100, decision_type: "<=",
    default_left: r() < 0.5, missing_type: mt, internal_count: count,
    left_child: randomTree(r, M, depth - 1, lc), right_child: randomTree(r, M, depth - 1, count - lc),
  };
}

// Brute-force path-dependent conditional expectation and exact Shapley values.
function condExp(t: FlatTree, x: number[], S: Set<number>, i = 0): number {
  if (t.left[i] < 0) return t.value[i];
  if (S.has(t.feature[i])) return condExp(t, x, S, nextNode(t, i, x));
  const l = t.left[i], rr = t.right[i];
  return (t.cover[l] * condExp(t, x, S, l) + t.cover[rr] * condExp(t, x, S, rr)) / (t.cover[l] + t.cover[rr]);
}
const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));
function bruteShap(trees: FlatTree[], x: number[], M: number): number[] {
  const phi = new Array(M).fill(0);
  for (let i = 0; i < M; i++) {
    const others = [...Array(M).keys()].filter((j) => j !== i);
    for (let mask = 0; mask < 1 << others.length; mask++) {
      const S = new Set(others.filter((_, b) => mask & (1 << b)));
      const w = (fact(S.size) * fact(M - S.size - 1)) / fact(M);
      const withI = new Set(S); withI.add(i);
      for (const t of trees) phi[i] += w * (condExp(t, x, withI) - condExp(t, x, S));
    }
  }
  return phi;
}

test("TreeSHAP equals brute-force Shapley values and is additive", () => {
  const r = rng(42);
  const M = 5;
  for (let trial = 0; trial < 40; trial++) {
    const dumps = Array.from({ length: 4 }, () => randomTree(r, M, 6, 1000));
    const model = loadModel(dumps, M);
    const x = Array.from({ length: M }, () => (r() < 0.15 ? NaN : r() < 0.1 ? 0 : Math.round((r() * 4 - 2) * 100) / 100));
    const phi = shapValues(model, x);
    const ref = bruteShap(model.trees, x, M);
    for (let i = 0; i < M; i++) assert.ok(Math.abs(phi[i] - ref[i]) < 1e-9, `trial ${trial} feature ${i}: ${phi[i]} vs ${ref[i]}`);
    const sum = phi.reduce((a, b) => a + b, 0) + model.expected;
    assert.ok(Math.abs(sum - predictMargin(model, x)) < 1e-9, "additivity");
  }
});

test("LightGBM missing-value routing", () => {
  const mk = (missing_type: string, default_left: boolean): FlatTree => flattenTree({
    split_feature: 0, threshold: 0.5, decision_type: "<=", default_left, missing_type, internal_count: 10,
    left_child: { leaf_value: -1, leaf_count: 5 }, right_child: { leaf_value: 1, leaf_count: 5 },
  });
  // NaN with missing_type None is treated as 0 -> 0 <= 0.5 -> left
  assert.equal(nextNode(mk("None", false), 0, [NaN]), 1);
  // NaN with missing_type NaN follows default direction
  assert.equal(nextNode(mk("NaN", false), 0, [NaN]), 2);
  assert.equal(nextNode(mk("NaN", true), 0, [NaN]), 1);
  // zero with missing_type Zero follows default direction even though 0 <= 0.5
  assert.equal(nextNode(mk("Zero", false), 0, [0]), 2);
  assert.throws(() => flattenTree({ split_feature: 0, threshold: 1, decision_type: "==", left_child: { leaf_value: 0 }, right_child: { leaf_value: 1 } }));
});

// Minimal LightGBM evaluator + exact path-dependent TreeSHAP (Lundberg et al., Algorithm 2).
// Replaces onnxruntime-node (~300 MB unpacked, over Vercel's function size limit) and gives
// per-prediction SHAP contributions, which an ONNX graph does not.
// Input: LightGBM `booster.dump_model()` trees (numerical splits only; train.py one-hot encodes).

export type DumpNode = {
  split_feature?: number; threshold?: number; decision_type?: string;
  default_left?: boolean; missing_type?: string; internal_count?: number;
  leaf_value?: number; leaf_count?: number;
  left_child?: DumpNode; right_child?: DumpNode;
};

export type FlatTree = {
  feature: Int32Array; threshold: Float64Array; left: Int32Array; right: Int32Array;
  value: Float64Array; cover: Float64Array; defaultLeft: Uint8Array; missing: Uint8Array; // 0 None, 1 Zero, 2 NaN
  expected: number; maxDepth: number;
};

const K_ZERO = 1e-35;

export function flattenTree(root: DumpNode): FlatTree {
  const nodes: DumpNode[] = [];
  const index = new Map<DumpNode, number>();
  const visit = (n: DumpNode) => { index.set(n, nodes.length); nodes.push(n); if (n.left_child) visit(n.left_child); if (n.right_child) visit(n.right_child); };
  visit(root);
  const N = nodes.length;
  const t: FlatTree = {
    feature: new Int32Array(N), threshold: new Float64Array(N), left: new Int32Array(N), right: new Int32Array(N),
    value: new Float64Array(N), cover: new Float64Array(N), defaultLeft: new Uint8Array(N), missing: new Uint8Array(N),
    expected: 0, maxDepth: 0,
  };
  nodes.forEach((n, i) => {
    const leaf = n.left_child === undefined;
    if (!leaf && n.decision_type !== undefined && n.decision_type !== "<=") throw new Error(`unsupported decision_type ${n.decision_type} (one-hot categoricals instead)`);
    t.feature[i] = leaf ? -1 : n.split_feature!;
    t.threshold[i] = leaf ? 0 : n.threshold!;
    t.left[i] = leaf ? -1 : index.get(n.left_child!)!;
    t.right[i] = leaf ? -1 : index.get(n.right_child!)!;
    t.value[i] = leaf ? n.leaf_value ?? 0 : 0;
    t.cover[i] = (leaf ? n.leaf_count : n.internal_count) ?? 1;
    t.defaultLeft[i] = n.default_left ? 1 : 0;
    t.missing[i] = n.missing_type === "NaN" ? 2 : n.missing_type === "Zero" ? 1 : 0;
  });
  const ev = (i: number): number => {
    if (t.left[i] < 0) return t.value[i];
    const l = t.left[i], r = t.right[i];
    return (t.cover[l] * ev(l) + t.cover[r] * ev(r)) / (t.cover[l] + t.cover[r]);
  };
  const depth = (i: number): number => (t.left[i] < 0 ? 0 : 1 + Math.max(depth(t.left[i]), depth(t.right[i])));
  t.expected = ev(0);
  t.maxDepth = depth(0);
  return t;
}

/** LightGBM NumericalDecision: returns the child index x goes to. */
export function nextNode(t: FlatTree, i: number, x: ArrayLike<number>): number {
  let v = x[t.feature[i]];
  const mt = t.missing[i];
  if (Number.isNaN(v) && mt !== 2) v = 0;
  if ((mt === 1 && Math.abs(v) <= K_ZERO) || (mt === 2 && Number.isNaN(v))) return t.defaultLeft[i] ? t.left[i] : t.right[i];
  return v <= t.threshold[i] ? t.left[i] : t.right[i];
}

export function treeValue(t: FlatTree, x: ArrayLike<number>): number {
  let i = 0;
  while (t.left[i] >= 0) i = nextNode(t, i, x);
  return t.value[i];
}

// ---------------- TreeSHAP ----------------
type PE = { d: number; z: number; o: number; w: number };

function extendPath(m: PE[], D: number, z: number, o: number, d: number) {
  m[D] = { d, z, o, w: D === 0 ? 1 : 0 };
  for (let i = D - 1; i >= 0; i--) {
    m[i + 1].w += (o * m[i].w * (i + 1)) / (D + 1);
    m[i].w = (z * m[i].w * (D - i)) / (D + 1);
  }
}

function unwindPath(m: PE[], D: number, k: number) {
  const o = m[k].o, z = m[k].z;
  let next = m[D].w;
  for (let i = D - 1; i >= 0; i--) {
    if (o !== 0) {
      const tmp = m[i].w;
      m[i].w = (next * (D + 1)) / ((i + 1) * o);
      next = tmp - (m[i].w * z * (D - i)) / (D + 1);
    } else {
      m[i].w = (m[i].w * (D + 1)) / (z * (D - i));
    }
  }
  for (let i = k; i < D; i++) { m[i].d = m[i + 1].d; m[i].z = m[i + 1].z; m[i].o = m[i + 1].o; }
}

function unwoundSum(m: PE[], D: number, k: number): number {
  const o = m[k].o, z = m[k].z;
  let next = m[D].w, total = 0;
  for (let i = D - 1; i >= 0; i--) {
    if (o !== 0) {
      const tmp = (next * (D + 1)) / ((i + 1) * o);
      total += tmp;
      next = m[i].w - tmp * z * ((D - i) / (D + 1));
    } else {
      total += m[i].w / z / ((D - i) / (D + 1));
    }
  }
  return total;
}

function shapRec(t: FlatTree, x: ArrayLike<number>, phi: Float64Array, node: number, depth: number,
                 parent: PE[], pz: number, po: number, pf: number) {
  const m: PE[] = [];
  for (let i = 0; i < depth; i++) m.push({ ...parent[i] });
  m.push({ d: 0, z: 0, o: 0, w: 0 });
  extendPath(m, depth, pz, po, pf);
  if (t.left[node] < 0) {
    for (let i = 1; i <= depth; i++) {
      const w = unwoundSum(m, depth, i);
      phi[m[i].d] += w * (m[i].o - m[i].z) * t.value[node];
    }
    return;
  }
  const split = t.feature[node];
  const hot = nextNode(t, node, x);
  const cold = hot === t.left[node] ? t.right[node] : t.left[node];
  const hz = t.cover[hot] / t.cover[node], cz = t.cover[cold] / t.cover[node];
  let iz = 1, io = 1;
  let k = 0;
  for (; k <= depth; k++) if (m[k].d === split) break;
  if (k !== depth + 1) { iz = m[k].z; io = m[k].o; unwindPath(m, depth, k); depth -= 1; }
  shapRec(t, x, phi, hot, depth + 1, m, hz * iz, io, split);
  shapRec(t, x, phi, cold, depth + 1, m, cz * iz, 0, split);
}

export type Model = { trees: FlatTree[]; nFeatures: number; expected: number };

export function loadModel(trees: DumpNode[], nFeatures: number): Model {
  const flat = trees.map(flattenTree);
  return { trees: flat, nFeatures, expected: flat.reduce((s, t) => s + t.expected, 0) };
}

export function predictMargin(m: Model, x: ArrayLike<number>): number {
  let s = 0;
  for (const t of m.trees) s += treeValue(t, x);
  return s;
}

/** SHAP values in raw-margin (log-odds) units; sum(phi) + m.expected === predictMargin(m, x). */
export function shapValues(m: Model, x: ArrayLike<number>): Float64Array {
  const phi = new Float64Array(m.nFeatures);
  for (const t of m.trees) shapRec(t, x, phi, 0, 0, [], 1, 1, -1);
  return phi;
}

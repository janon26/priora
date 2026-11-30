import { FEATURES, FEATURE_NAMES, GROUP_LABELS, featurize } from "./features.ts";
import { loadModel, predictMargin, shapValues } from "./gbdt.ts";
import type { DumpNode, Model } from "./gbdt.ts";
import type { TrialInput } from "./trial.ts";

/** Shape of model/risk_model.json written by train/train.py */
export type RiskModelFile = {
  format: "lgbm-dump-v1";
  feature_names: string[];
  label_definition: string;
  base_rate: number;                 // prevalence in training data (natural, not re-balanced)
  platt: { a: number; b: number };   // p = sigmoid(a * margin + b), fit on the validation years
  metrics?: Record<string, unknown>;
  trees: DumpNode[];
};

export type Driver = { factor: string; value: string; oddsMultiplier: number; direction: "raises" | "lowers" };
export type RiskResult = {
  probability: number;
  typicalProbability: number;        // model's score for an average trial; drivers explain the gap from this
  relativeToTypical: number;
  baseRate: number;                  // historical rate in the training years
  drivers: Driver[];
  missingInputs: string[];
  warnings: string[];
  labelDefinition: string;
};

let cache: { file: RiskModelFile; model: Model } | null = null;

export function prepare(file: RiskModelFile): Model {
  if (cache?.file === file) return cache.model;
  if (file.format !== "lgbm-dump-v1") throw new Error("unknown model format");
  if (file.feature_names.join() !== FEATURE_NAMES.join()) {
    throw new Error("model feature list does not match lib/features.ts — retrain after changing features");
  }
  const model = loadModel(file.trees, FEATURE_NAMES.length);
  cache = { file, model };
  return model;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export function scoreTrial(file: RiskModelFile, t: TrialInput, topK = 5): RiskResult {
  const model = prepare(file);
  const { x, missing, display } = featurize(t);
  const margin = predictMargin(model, x);
  const { a, b } = file.platt;
  const probability = sigmoid(a * margin + b);
  const phi = shapValues(model, x);

  // Sum one-hot/related features into their display group; report as odds multipliers
  // (SHAP on a tree classifier is in log-odds, not percentage points).
  const byGroup = new Map<string, number>();
  FEATURES.forEach((f, i) => byGroup.set(f.group, (byGroup.get(f.group) ?? 0) + phi[i]));
  const drivers = [...byGroup.entries()]
    .filter(([, v]) => Math.abs(v) > 1e-6)
    .sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]))
    .slice(0, topK)
    .map(([g, v]) => ({
      factor: GROUP_LABELS[g] ?? g,
      value: display[g] ?? "",
      oddsMultiplier: Math.round(Math.exp(a * v) * 100) / 100,
      direction: (v > 0 ? "raises" : "lowers") as Driver["direction"],
    }));

  const warnings: string[] = [
    "Associations from historical trials, not causes: changing a factor will not necessarily change the risk.",
  ];
  if (t.overallStatus && !["NOT_YET_RECRUITING", "RECRUITING", "ENROLLING_BY_INVITATION", "ACTIVE_NOT_RECRUITING"].includes(t.overallStatus)) {
    warnings.push(`This trial's outcome is already known (${t.overallStatus}); it may be in the training data, so the score is illustrative only.`);
  }
  if (missing.length) warnings.push(`Missing inputs scored as unknown: ${missing.join(", ")}.`);

  const typical = sigmoid(a * model.expected + b);
  return {
    probability: Math.round(probability * 1000) / 1000,
    typicalProbability: Math.round(typical * 1000) / 1000,
    relativeToTypical: Math.round((probability / typical) * 100) / 100,
    baseRate: file.base_rate,
    drivers,
    missingInputs: missing,
    warnings,
    labelDefinition: file.label_definition,
  };
}

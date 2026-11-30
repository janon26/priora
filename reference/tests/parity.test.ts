// After `python train/train.py`, checks the TS evaluator reproduces LightGBM exactly.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { prepare } from "../lib/score.ts";
import { predictMargin, shapValues } from "../lib/gbdt.ts";

const ready = existsSync("model/parity_cases.json") && existsSync("model/risk_model.json");

test("TS evaluator matches LightGBM margins and pred_contrib", { skip: !ready && "train the model first" }, () => {
  const file = JSON.parse(readFileSync("model/risk_model.json", "utf8"));
  const cases = JSON.parse(readFileSync("model/parity_cases.json", "utf8"));
  const model = prepare(file);
  for (const c of cases) {
    const x = c.x.map((v: number | null) => (v === null ? NaN : v));
    assert.ok(Math.abs(predictMargin(model, x) - c.margin) < 1e-6, "margin");
    const phi = shapValues(model, x);
    c.contribs.forEach((v: number, i: number) => assert.ok(Math.abs(phi[i] - v) < 1e-5, `shap feature ${i}`));
    assert.ok(Math.abs(model.expected - c.expected) < 1e-5, "expected value");
  }
});

"""Train the accrual-termination model and export it for the TypeScript evaluator.

    pip install -r train/requirements.txt
    python train/train.py            # reads data/train.csv from scripts/build_dataset.ts

Fixes vs. the original plan:
  * natural class balance (no 1,000/1,000 resampling), so probabilities mean something
  * temporal split by start year, plus a cut-off that drops recent trials whose outcome is
    not yet known (otherwise the newest years over-represent fast failures)
  * Platt calibration fitted on the validation years; metrics reported on held-out test years
    next to simple baselines and the prevalence, with bootstrap CIs
  * exports LightGBM trees as JSON (no ONNX) + parity cases the TS evaluator is tested against
"""
import argparse, json, datetime, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/train.csv")
p.add_argument("--out", default="model/risk_model.json")
p.add_argument("--valid-start", type=int, default=2013)
p.add_argument("--test-start", type=int, default=2016)
p.add_argument("--max-start", type=int, default=2019, help="drop trials starting later (outcomes still censored)")
p.add_argument("--label-definition", default="Terminated early because of poor accrual/enrolment (vs. completed), "
               "interventional oncology trials on ClinicalTrials.gov")
args = p.parse_args()

df = pd.read_csv(args.data)
feature_names = json.load(open("data/feature_names.json"))
assert list(df.columns[3:]) == feature_names, "CSV columns differ from data/feature_names.json"
df = df[df.split_year <= args.max_start]
tr = df[df.split_year < args.valid_start]
va = df[(df.split_year >= args.valid_start) & (df.split_year < args.test_start)]
te = df[df.split_year >= args.test_start]
for name, part in [("train", tr), ("valid", va), ("test", te)]:
    print(f"{name}: {len(part)} rows, positive rate {part.label.mean():.3f}, years {part.split_year.min()}-{part.split_year.max()}")
assert min(len(tr), len(va), len(te)) > 200, "split too small: adjust --valid-start/--test-start/--max-start"

X = lambda d: d[feature_names].astype(float).values
params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=7, deterministic=True)
booster = lgb.train(params, lgb.Dataset(X(tr), tr.label.values, feature_name=feature_names),
                    num_boost_round=3000, valid_sets=[lgb.Dataset(X(va), va.label.values)],
                    callbacks=[lgb.early_stopping(150, verbose=False)])
print(f"best iteration: {booster.best_iteration}")

margin = lambda d: booster.predict(X(d), raw_score=True, num_iteration=booster.best_iteration)
platt = LogisticRegression(C=1e6).fit(margin(va).reshape(-1, 1), va.label.values)
a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
prob = lambda d: 1 / (1 + np.exp(-(a * margin(d) + b)))


def boot_ci(y, s, fn, n=300, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(fn(y[i], s[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


y = te.label.values
p_model = prob(te)
prev = float(tr.label.mean())
# Baseline: logistic regression on phase + sponsor only (what a reviewer would guess from the header)
base_cols = [c for c in feature_names if c.startswith(("phase_", "sponsor_"))]
lr = LogisticRegression(max_iter=1000).fit(tr[base_cols].fillna(0), tr.label)
p_base = lr.predict_proba(te[base_cols].fillna(0))[:, 1]
metrics = {
    "test_rows": int(len(te)), "test_positive_rate": round(float(y.mean()), 4),
    "model": {"roc_auc": round(roc_auc_score(y, p_model), 3), "roc_auc_ci95": boot_ci(y, p_model, roc_auc_score),
              "pr_auc": round(average_precision_score(y, p_model), 3), "brier": round(brier_score_loss(y, p_model), 4)},
    "baseline_phase_sponsor": {"roc_auc": round(roc_auc_score(y, p_base), 3),
                               "pr_auc": round(average_precision_score(y, p_base), 3), "brier": round(brier_score_loss(y, p_base), 4)},
    "prevalence_only": {"roc_auc": 0.5, "pr_auc": round(float(y.mean()), 3), "brier": round(brier_score_loss(y, np.full(len(y), prev)), 4)},
    "calibration_by_decile": [],
}
order = np.argsort(p_model)
for chunk in np.array_split(order, 10):
    metrics["calibration_by_decile"].append([round(float(p_model[chunk].mean()), 3), round(float(y[chunk].mean()), 3)])
print(json.dumps({k: v for k, v in metrics.items() if k != "calibration_by_decile"}, indent=2))
print("calibration (predicted, observed) by decile:", metrics["calibration_by_decile"])

# ---- export ----
keep = {"split_feature", "threshold", "decision_type", "default_left", "missing_type", "internal_count",
        "leaf_value", "leaf_count", "left_child", "right_child"}


def strip(node):
    if node.get("decision_type", "<=") != "<=":
        raise SystemExit("categorical split found; keep all features numeric/one-hot")
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in node.items() if k in keep}


dump = booster.dump_model(num_iteration=booster.best_iteration)
assert dump["feature_names"] == feature_names
trees = [strip(t["tree_structure"]) for t in dump["tree_info"]]
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump({"format": "lgbm-dump-v1", "created": datetime.date.today().isoformat(),
           "feature_names": feature_names, "label_definition": args.label_definition,
           "base_rate": round(prev, 4), "platt": {"a": a, "b": b}, "metrics": metrics, "trees": trees},
          open(args.out, "w"), separators=(",", ":"))
print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB, {len(trees)} trees)")

# Parity cases: the TS evaluator must reproduce LightGBM's margins and SHAP values (tests/parity.test.ts)
sample = te.sample(min(40, len(te)), random_state=1)
xs = X(sample)
contrib = booster.predict(xs, pred_contrib=True, num_iteration=booster.best_iteration)
cases = [{"x": [None if np.isnan(v) else float(v) for v in row],
          "margin": float(m), "contribs": [float(c) for c in cs[:-1]], "expected": float(cs[-1])}
         for row, m, cs in zip(xs, booster.predict(xs, raw_score=True, num_iteration=booster.best_iteration), contrib)]
json.dump(cases, open("model/parity_cases.json", "w"))
print("wrote model/parity_cases.json — now run: npm test")

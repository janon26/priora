import { test } from "node:test";
import assert from "node:assert/strict";
import { fromCtgov, fromDraft, parseAgeYears } from "../lib/trial.ts";
import { FEATURE_NAMES, countCriteria, featurize } from "../lib/features.ts";
import { categorizeWhyStopped, labelFor } from "../lib/whyStopped.ts";
import { scoreTrial } from "../lib/score.ts";
import type { RiskModelFile } from "../lib/score.ts";

// Shape follows ClinicalTrials.gov API v2 (protocolSection.*Module). Values are made up.
const study = {
  protocolSection: {
    identificationModule: { nctId: "NCT09999999", briefTitle: "Pembrolizumab in EGFR-mutant NSCLC" },
    statusModule: { overallStatus: "TERMINATED", whyStopped: "Slow accrual", startDateStruct: { date: "2016-05" } },
    sponsorCollaboratorsModule: { leadSponsor: { name: "Some University", class: "OTHER" } },
    conditionsModule: { conditions: ["Non-small Cell Lung Cancer", "Metastatic"] },
    designModule: {
      studyType: "INTERVENTIONAL", phases: ["PHASE2"],
      designInfo: { allocation: "NA", interventionModel: "SINGLE_GROUP", primaryPurpose: "TREATMENT", maskingInfo: { masking: "NONE" } },
      enrollmentInfo: { count: 7, type: "ACTUAL" },
    },
    armsInterventionsModule: { armGroups: [{ label: "A" }], interventions: [{ type: "DRUG", name: "Pembrolizumab" }] },
    outcomesModule: { primaryOutcomes: [{ measure: "ORR" }] },
    eligibilityModule: {
      eligibilityCriteria: "Inclusion Criteria:\n\n* EGFR mutation\n* ECOG 0-1\n\nExclusion Criteria:\n\n* Prior PD-1\n* Active autoimmune disease\n* Brain metastases",
      healthyVolunteers: false, minimumAge: "18 Years",
    },
  },
};

test("CT.gov normalisation and leakage-safe features", () => {
  const t = fromCtgov(study);
  assert.equal(t.nctId, "NCT09999999");
  assert.equal(t.startYear, 2016);
  assert.equal(t.minAgeYears, 18);
  const f = featurize(t);
  assert.equal(f.x.length, FEATURE_NAMES.length);
  const get = (n: string) => f.x[FEATURE_NAMES.indexOf(n)];
  assert.equal(get("phase_phase2"), 1);
  assert.equal(get("model_single_group"), 1);
  assert.equal(get("alloc_randomized"), 0);
  assert.equal(get("elig_n_inclusion"), 2);
  assert.equal(get("elig_n_exclusion"), 3);
  assert.equal(get("biomarker_selected"), 1);
  assert.equal(get("checkpoint_inhibitor"), 1);
  assert.equal(get("cond_lung"), 1);
  assert.equal(get("cond_advanced"), 1);
  assert.ok(Number.isNaN(get("max_age")));
  // enrollment (rewritten to ACTUAL after termination) must not be a feature
  assert.ok(!FEATURE_NAMES.some((n) => /enrol|duration|site|location|completion/.test(n)));
});

test("draft form produces the same feature vector shape and reports gaps", () => {
  const t = fromDraft({ phases: ["phase2"], conditions: ["Breast cancer"], eligibilityCriteria: "Inclusion Criteria:\n- a\nExclusion Criteria:\n- b" });
  const f = featurize(t);
  assert.equal(f.x.length, FEATURE_NAMES.length);
  assert.ok(f.missing.includes("sponsor") && f.missing.includes("masking"));
  assert.throws(() => fromDraft({ phases: "PHASE2" }));
  assert.throws(() => fromDraft({ nArms: "abc" }));
});

test("helpers", () => {
  assert.equal(parseAgeYears("6 Months"), 0.5);
  assert.equal(parseAgeYears("N/A"), undefined);
  assert.deepEqual(countCriteria("Inclusion Criteria:\n1. a\n2. b\nExclusion Criteria:\n1. c"), { inc: 2, exc: 1 });
  assert.equal(categorizeWhyStopped("Terminated due to low enrollment"), "accrual");
  assert.equal(categorizeWhyStopped("Slow accrual due to lack of funding"), "accrual");
  assert.equal(categorizeWhyStopped("Sponsor decision"), "business_funding");
  assert.equal(categorizeWhyStopped("Futility at interim analysis"), "efficacy_futility");
  assert.equal(categorizeWhyStopped("Unacceptable toxicity"), "safety");
  assert.equal(categorizeWhyStopped("PI left the institution"), "investigator_site");
  assert.equal(categorizeWhyStopped(""), "unknown");
  assert.equal(labelFor("COMPLETED", undefined), 0);
  assert.equal(labelFor("TERMINATED", "poor recruitment"), 1);
  assert.equal(labelFor("TERMINATED", "sponsor decision"), null);
  assert.equal(labelFor("TERMINATED", "sponsor decision", "any"), 1);
  assert.equal(labelFor("WITHDRAWN", "no participants enrolled"), null);
});

test("scoreTrial end-to-end with a toy model", () => {
  const i = FEATURE_NAMES.indexOf("model_single_group");
  const j = FEATURE_NAMES.indexOf("elig_n_exclusion");
  const file: RiskModelFile = {
    format: "lgbm-dump-v1", feature_names: FEATURE_NAMES, label_definition: "test", base_rate: 0.1,
    platt: { a: 1, b: 0 },
    trees: [
      { split_feature: i, threshold: 0.5, decision_type: "<=", default_left: true, missing_type: "None", internal_count: 100,
        left_child: { leaf_value: -2.5, leaf_count: 70 }, right_child: { leaf_value: -1.5, leaf_count: 30 } },
      { split_feature: j, threshold: 10, decision_type: "<=", default_left: true, missing_type: "NaN", internal_count: 100,
        left_child: { leaf_value: -0.2, leaf_count: 50 }, right_child: { leaf_value: 0.2, leaf_count: 50 } },
    ],
  };
  const r = scoreTrial(file, fromCtgov(study));
  assert.ok(r.probability > 0 && r.probability < 1);
  assert.equal(r.drivers[0].factor, "Design model");
  assert.equal(r.drivers[0].direction, "raises");
  assert.ok(r.warnings.some((w) => w.includes("already known")));
  file.feature_names = ["x"];
  assert.throws(() => scoreTrial({ ...file }, fromCtgov(study)), /does not match/);
});

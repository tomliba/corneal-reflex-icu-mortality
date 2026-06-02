"""
05_cox_and_revisions.py
Address reviewer concerns: Cox model with time-varying exposure,
incremental discrimination, missing data, and assessment frequency.
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import json
from pathlib import Path

OUT = Path(r"C:\Claude projects\Alon\corneal_icu\output")
TABLES = OUT / "tables"

cohort = pd.read_parquet(OUT / "intermediate" / "cohort_features.parquet")

# ============================================================
# 1. MISSING DATA ASSESSMENT
# ============================================================
print("=== MISSING DATA ASSESSMENT ===")
key_vars = ["age", "male", "gcs_total", "gcs_eye", "gcs_motor", "gcs_verbal",
            "vent_48h", "vasopressor_48h", "sed_propofol", "sed_any_benzo",
            "sed_dexmedetomidine", "nmb_any", "neuro_comorbidity", "diabetes",
            "n_diagnoses", "emergency_admit", "hospital_expire_flag"]

missing_data = []
for var in key_vars:
    n_miss = cohort[var].isna().sum()
    pct_miss = 100 * n_miss / len(cohort)
    missing_data.append((var, len(cohort), n_miss, f"{pct_miss:.1f}%"))
    if n_miss > 0:
        print(f"  {var}: {n_miss} missing ({pct_miss:.1f}%)")

if all(cohort[var].isna().sum() == 0 for var in key_vars if var != "gcs_total"):
    print("  Only GCS has missing values.")

missing_df = pd.DataFrame(missing_data, columns=["Variable", "N", "Missing", "Pct"])
missing_df.to_csv(TABLES / "etable_missing.csv", index=False)
print(f"  GCS missing: {cohort['gcs_total'].isna().sum()} ({100*cohort['gcs_total'].isna().mean():.1f}%)")
print(f"  Complete cases: {cohort.dropna(subset=['gcs_total']).shape[0]}")

# ============================================================
# 2. ASSESSMENT FREQUENCY COMPARISON
# ============================================================
print("\n=== ASSESSMENT FREQUENCY BY GROUP ===")
for grp, label in [(0, "Intact"), (1, "De novo loss")]:
    sub = cohort[cohort["de_novo_loss"] == grp]
    n_late = sub["n_late_assessments"]
    print(f"  {label}: median {n_late.median():.0f} late assessments (IQR {n_late.quantile(0.25):.0f}-{n_late.quantile(0.75):.0f})")

# ============================================================
# 3. COX-LIKE ANALYSIS (discrete-time survival with time-varying exposure)
# ============================================================
print("\n=== DISCRETE-TIME SURVIVAL ANALYSIS ===")

import duckdb
con = duckdb.connect()
MIMIC = r"C:\Claude projects\Alon\mimic-iv-3.1"

# Build person-day dataset from 48h onward
cohort["intime"] = pd.to_datetime(cohort["intime"])
cohort["first_absent_time"] = pd.to_datetime(cohort["first_absent_time"])

person_days = []
for _, row in cohort.iterrows():
    stay_id = row["stay_id"]
    max_days = min(int(row["hospital_los_days"]), 30)
    died = row["hospital_expire_flag"]
    loss_day = None
    if row["de_novo_loss"] == 1 and pd.notna(row["first_absent_hours"]):
        loss_day = int(row["first_absent_hours"] / 24)

    for day in range(2, max_days + 1):
        exposed = 1 if (loss_day is not None and day >= loss_day) else 0
        event = 1 if (died == 1 and day == max_days) else 0
        person_days.append({
            "stay_id": stay_id,
            "day": day,
            "exposed": exposed,
            "event": event,
            "age": row["age"],
            "male": row["male"],
            "gcs_total": row["gcs_total"],
            "vent_48h": row["vent_48h"],
            "vasopressor_48h": row["vasopressor_48h"],
            "sed_propofol": row["sed_propofol"],
            "sed_any_benzo": row["sed_any_benzo"],
            "sed_dexmedetomidine": row["sed_dexmedetomidine"],
            "nmb_any": row["nmb_any"],
            "neuro_comorbidity": row["neuro_comorbidity"],
            "n_diagnoses": row["n_diagnoses"],
            "emergency_admit": row["emergency_admit"],
        })

pd_df = pd.DataFrame(person_days).dropna()
print(f"Person-days dataset: {len(pd_df):,} rows from {pd_df['stay_id'].nunique():,} stays")
print(f"Events (deaths): {pd_df['event'].sum():,}")
print(f"Exposed person-days: {pd_df['exposed'].sum():,}")

features_cox = ["exposed", "age", "male", "gcs_total", "vent_48h",
                "vasopressor_48h", "sed_propofol", "sed_any_benzo",
                "sed_dexmedetomidine", "nmb_any", "neuro_comorbidity",
                "n_diagnoses", "emergency_admit"]

X_cox = pd_df[features_cox].values
y_cox = pd_df["event"].values

model_cox = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
model_cox.fit(X_cox, y_cox)

lr_cox = model_cox.named_steps["logisticregression"]
sc_cox = model_cox.named_steps["standardscaler"]
coefs_cox = lr_cox.coef_[0] / sc_cox.scale_
or_cox = np.exp(coefs_cox[0])

rng = np.random.RandomState(42)
boot_cox = []
for _ in range(1000):
    idx = rng.choice(len(X_cox), len(X_cox), replace=True)
    try:
        mb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        mb.fit(X_cox[idx], y_cox[idx])
        boot_cox.append(mb.named_steps["logisticregression"].coef_[0][0] / mb.named_steps["standardscaler"].scale_[0])
    except Exception:
        continue

boot_cox = np.array(boot_cox)
ci_cox = (np.exp(np.percentile(boot_cox, 2.5)), np.exp(np.percentile(boot_cox, 97.5)))
print(f"\nDiscrete-time survival OR (time-varying exposure): {or_cox:.2f} ({ci_cox[0]:.2f}-{ci_cox[1]:.2f})")

# ============================================================
# 4. INCREMENTAL DISCRIMINATION (C-statistic with vs without)
# ============================================================
print("\n=== INCREMENTAL DISCRIMINATION ===")

features_base = ["age", "male", "gcs_total", "vent_48h", "vasopressor_48h",
                 "sed_propofol", "sed_any_benzo", "sed_dexmedetomidine",
                 "nmb_any", "neuro_comorbidity", "n_diagnoses", "emergency_admit"]
features_full = ["de_novo_loss"] + features_base

analysis = cohort[features_full + ["hospital_expire_flag"]].dropna()
X_base = analysis[features_base].values
X_full = analysis[features_full].values
y_incr = analysis["hospital_expire_flag"].values

from sklearn.model_selection import cross_val_predict, StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model_base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model_full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

y_pred_base = cross_val_predict(model_base, X_base, y_incr, cv=cv, method="predict_proba")[:, 1]
y_pred_full = cross_val_predict(model_full, X_full, y_incr, cv=cv, method="predict_proba")[:, 1]

auroc_base = roc_auc_score(y_incr, y_pred_base)
auroc_full = roc_auc_score(y_incr, y_pred_full)
delta_auroc = auroc_full - auroc_base

print(f"Base model AUROC (without corneal reflex): {auroc_base:.3f}")
print(f"Full model AUROC (with corneal reflex): {auroc_full:.3f}")
print(f"Delta AUROC: {delta_auroc:.3f}")

# Bootstrap CI for delta AUROC
boot_delta = []
for _ in range(1000):
    idx = rng.choice(len(y_incr), len(y_incr), replace=True)
    try:
        a_base = roc_auc_score(y_incr[idx], y_pred_base[idx])
        a_full = roc_auc_score(y_incr[idx], y_pred_full[idx])
        boot_delta.append(a_full - a_base)
    except Exception:
        continue
boot_delta = np.array(boot_delta)
delta_ci = (np.percentile(boot_delta, 2.5), np.percentile(boot_delta, 97.5))
print(f"Delta AUROC 95% CI: ({delta_ci[0]:.3f}-{delta_ci[1]:.3f})")

# ============================================================
# 5. GCS CORRELATION WITH DE NOVO LOSS
# ============================================================
print("\n=== GCS AT TIME OF LOSS vs CONCURRENT ===")
gcs_at_loss = cohort[cohort["de_novo_loss"] == 1]["gcs_total"].dropna()
gcs_intact = cohort[cohort["de_novo_loss"] == 0]["gcs_total"].dropna()
print(f"GCS at admission (de novo group): median {gcs_at_loss.median():.0f} (IQR {gcs_at_loss.quantile(0.25):.0f}-{gcs_at_loss.quantile(0.75):.0f})")
print(f"GCS at admission (intact group): median {gcs_intact.median():.0f} (IQR {gcs_intact.quantile(0.25):.0f}-{gcs_intact.quantile(0.75):.0f})")

# ============================================================
# SAVE UPDATED DIGEST
# ============================================================
print("\n=== UPDATING RESULTS DIGEST ===")
with open(OUT / "stats_digest.json") as f:
    digest = json.load(f)

digest["cox_tv_or"] = round(or_cox, 2)
digest["cox_tv_ci_low"] = round(ci_cox[0], 2)
digest["cox_tv_ci_high"] = round(ci_cox[1], 2)
digest["auroc_base"] = round(auroc_base, 3)
digest["auroc_full"] = round(auroc_full, 3)
digest["delta_auroc"] = round(delta_auroc, 3)
digest["delta_auroc_ci_low"] = round(delta_ci[0], 3)
digest["delta_auroc_ci_high"] = round(delta_ci[1], 3)
digest["gcs_missing_n"] = int(cohort["gcs_total"].isna().sum())
digest["gcs_missing_pct"] = round(100 * cohort["gcs_total"].isna().mean(), 1)
digest["assess_freq_denovo_median"] = round(float(cohort[cohort["de_novo_loss"]==1]["n_late_assessments"].median()), 0)
digest["assess_freq_intact_median"] = round(float(cohort[cohort["de_novo_loss"]==0]["n_late_assessments"].median()), 0)

with open(OUT / "stats_digest.json", "w") as f:
    json.dump(digest, f, indent=2)

with open(OUT / "results_digest.json") as f:
    rd = json.load(f)
rd.update(digest)
with open(OUT / "results_digest.json", "w") as f:
    json.dump(rd, f, indent=2)

print("Digest updated.")
print("\n=== REVISION ANALYSES COMPLETE ===")

con.close()

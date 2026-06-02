"""
03_analysis.py
Full statistical analysis for de novo corneal reflex loss study.
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss
import json
from pathlib import Path

OUT = Path(r"C:\Claude projects\Alon\corneal_icu\output")
TABLES = OUT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

cohort = pd.read_parquet(OUT / "intermediate" / "cohort_features.parquet")
print(f"Loaded cohort: {len(cohort):,} stays")

# ============================================================
# TABLE 1: Baseline characteristics
# ============================================================
print("\n=== TABLE 1: Baseline Characteristics ===")

def table1_row_continuous(df, col, grp_col):
    rows = []
    for grp in [0, 1]:
        sub = df[df[grp_col] == grp][col].dropna()
        med = sub.median()
        q25, q75 = sub.quantile(0.25), sub.quantile(0.75)
        rows.append(f"{med:.1f} ({q25:.1f}-{q75:.1f})")
    overall = df[col].dropna()
    rows.insert(0, f"{overall.median():.1f} ({overall.quantile(0.25):.1f}-{overall.quantile(0.75):.1f})")
    g0 = df[df[grp_col] == 0][col].dropna()
    g1 = df[df[grp_col] == 1][col].dropna()
    stat, pval = stats.mannwhitneyu(g0, g1, alternative="two-sided")
    smd = (g1.mean() - g0.mean()) / np.sqrt((g0.std()**2 + g1.std()**2) / 2) if g0.std() + g1.std() > 0 else 0
    rows.extend([f"{pval:.3f}" if pval >= 0.001 else "<0.001", f"{smd:.3f}"])
    return rows

def table1_row_categorical(df, col, grp_col):
    rows = []
    for grp in [0, 1]:
        sub = df[df[grp_col] == grp]
        n = sub[col].sum()
        pct = 100 * n / len(sub) if len(sub) > 0 else 0
        rows.append(f"{int(n)} ({pct:.1f}%)")
    overall_n = df[col].sum()
    overall_pct = 100 * overall_n / len(df)
    rows.insert(0, f"{int(overall_n)} ({overall_pct:.1f}%)")
    ct = pd.crosstab(df[grp_col], df[col])
    if ct.shape[1] >= 2:
        chi2, pval, _, _ = stats.chi2_contingency(ct)
    else:
        pval = 1.0
    p0 = df[df[grp_col] == 0][col].mean()
    p1 = df[df[grp_col] == 1][col].mean()
    smd = (p1 - p0) / np.sqrt((p0*(1-p0) + p1*(1-p1)) / 2) if (p0*(1-p0) + p1*(1-p1)) > 0 else 0
    rows.extend([f"{pval:.3f}" if pval >= 0.001 else "<0.001", f"{smd:.3f}"])
    return rows

t1_data = {}
t1_data["N"] = [str(len(cohort)), str((cohort["de_novo_loss"]==0).sum()), str(cohort["de_novo_loss"].sum()), "", ""]
t1_data["Age, median (IQR)"] = table1_row_continuous(cohort, "age", "de_novo_loss")
t1_data["Male sex"] = table1_row_categorical(cohort, "male", "de_novo_loss")
t1_data["Emergency admission"] = table1_row_categorical(cohort, "emergency_admit", "de_novo_loss")
t1_data["GCS total, median (IQR)"] = table1_row_continuous(cohort, "gcs_total", "de_novo_loss")
t1_data["GCS Eye, median (IQR)"] = table1_row_continuous(cohort, "gcs_eye", "de_novo_loss")
t1_data["Mechanical ventilation (48h)"] = table1_row_categorical(cohort, "vent_48h", "de_novo_loss")
t1_data["Vasopressor use (48h)"] = table1_row_categorical(cohort, "vasopressor_48h", "de_novo_loss")
t1_data["Propofol"] = table1_row_categorical(cohort, "sed_propofol", "de_novo_loss")
t1_data["Benzodiazepines"] = table1_row_categorical(cohort, "sed_any_benzo", "de_novo_loss")
t1_data["Dexmedetomidine"] = table1_row_categorical(cohort, "sed_dexmedetomidine", "de_novo_loss")
t1_data["Any sedation"] = table1_row_categorical(cohort, "sed_any", "de_novo_loss")
t1_data["NMB use (any)"] = table1_row_categorical(cohort, "nmb_any", "de_novo_loss")
t1_data["Neurological comorbidity"] = table1_row_categorical(cohort, "neuro_comorbidity", "de_novo_loss")
t1_data["Neurological primary dx"] = table1_row_categorical(cohort, "neuro_primary", "de_novo_loss")
t1_data["Diabetes"] = table1_row_categorical(cohort, "diabetes", "de_novo_loss")
t1_data["No. diagnoses, median (IQR)"] = table1_row_continuous(cohort, "n_diagnoses", "de_novo_loss")
t1_data["ICU LOS (days), median (IQR)"] = table1_row_continuous(cohort, "icu_los", "de_novo_loss")

t1 = pd.DataFrame(t1_data, index=["Overall", "Intact", "De novo loss", "P-value", "SMD"]).T
t1.to_csv(TABLES / "table1.csv")
print(t1.to_string())

# ============================================================
# PRIMARY ANALYSIS: Logistic regression
# ============================================================
print("\n=== PRIMARY ANALYSIS: Adjusted Logistic Regression ===")

features = ["de_novo_loss", "age", "male", "gcs_total", "vent_48h",
            "vasopressor_48h", "sed_propofol", "sed_any_benzo",
            "sed_dexmedetomidine", "nmb_any", "neuro_comorbidity",
            "diabetes", "n_diagnoses", "emergency_admit"]

analysis_df = cohort[features + ["hospital_expire_flag"]].dropna()
print(f"Analysis N (complete cases): {len(analysis_df):,}")

X = analysis_df[features].values
y = analysis_df["hospital_expire_flag"].values

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
model.fit(X, y)

lr = model.named_steps["logisticregression"]
scaler = model.named_steps["standardscaler"]

coefs = lr.coef_[0]
intercept = lr.intercept_[0]

scaled_means = scaler.mean_
scaled_sds = scaler.scale_

original_coefs = coefs / scaled_sds
original_intercept = intercept - np.sum(coefs * scaled_means / scaled_sds)

ors = np.exp(original_coefs)

n_boot = 2000
rng = np.random.RandomState(42)
boot_coefs = []
for _ in range(n_boot):
    idx = rng.choice(len(X), len(X), replace=True)
    Xb, yb = X[idx], y[idx]
    mb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    try:
        mb.fit(Xb, yb)
        bc = mb.named_steps["logisticregression"].coef_[0] / mb.named_steps["standardscaler"].scale_
        boot_coefs.append(bc)
    except Exception:
        continue

boot_coefs = np.array(boot_coefs)
or_ci_low = np.exp(np.percentile(boot_coefs, 2.5, axis=0))
or_ci_high = np.exp(np.percentile(boot_coefs, 97.5, axis=0))

boot_pvals = []
for i in range(len(features)):
    bc = boot_coefs[:, i]
    prop_cross = np.mean(bc * original_coefs[i] < 0)
    boot_pvals.append(2 * min(prop_cross, 1 - prop_cross))

results_table = pd.DataFrame({
    "Variable": features,
    "OR": [f"{o:.2f}" for o in ors],
    "95% CI": [f"({lo:.2f}-{hi:.2f})" for lo, hi in zip(or_ci_low, or_ci_high)],
    "P-value": [f"{p:.3f}" if p >= 0.001 else "<0.001" for p in boot_pvals]
})
results_table.to_csv(TABLES / "table2_primary.csv", index=False)
print(results_table.to_string(index=False))

# Unadjusted OR for de novo loss
from scipy.stats import fisher_exact
ct = pd.crosstab(analysis_df["de_novo_loss"], analysis_df["hospital_expire_flag"])
unadj_or = (ct.iloc[1,1] * ct.iloc[0,0]) / (ct.iloc[1,0] * ct.iloc[0,1])
se_log_or = np.sqrt(1/ct.iloc[0,0] + 1/ct.iloc[0,1] + 1/ct.iloc[1,0] + 1/ct.iloc[1,1])
unadj_ci = (np.exp(np.log(unadj_or) - 1.96*se_log_or), np.exp(np.log(unadj_or) + 1.96*se_log_or))
print(f"\nUnadjusted OR: {unadj_or:.2f} (95% CI: {unadj_ci[0]:.2f}-{unadj_ci[1]:.2f})")

# Model discrimination
y_pred = model.predict_proba(X)[:, 1]
auroc = roc_auc_score(y, y_pred)
brier = brier_score_loss(y, y_pred)
print(f"Model AUROC: {auroc:.3f}")
print(f"Brier score: {brier:.3f}")

# 5-fold CV AUROC
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_cv = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
cv_auroc = roc_auc_score(y, y_cv)
print(f"5-fold CV AUROC: {cv_auroc:.3f}")

# ============================================================
# SENSITIVITY ANALYSES
# ============================================================
print("\n=== SENSITIVITY ANALYSES ===")

sensitivity_results = []

# SA1: Exclude NMB-exposed patients
sa1 = analysis_df.merge(cohort[["stay_id", "nmb_near_event"]], left_index=True, right_index=True, how="left")
# Can't merge on index like that. Use cohort directly.
sa1_cohort = cohort[(cohort["nmb_any"] == 0)].copy()
sa1_df = sa1_cohort[features + ["hospital_expire_flag"]].dropna()
if len(sa1_df) > 100:
    X_sa1 = sa1_df[features].values
    y_sa1 = sa1_df["hospital_expire_flag"].values
    m_sa1 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m_sa1.fit(X_sa1, y_sa1)
    c_sa1 = m_sa1.named_steps["logisticregression"].coef_[0] / m_sa1.named_steps["standardscaler"].scale_
    or_sa1 = np.exp(c_sa1[0])
    # Bootstrap CI
    boot_sa1 = []
    for _ in range(1000):
        idx = rng.choice(len(X_sa1), len(X_sa1), replace=True)
        try:
            mb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            mb.fit(X_sa1[idx], y_sa1[idx])
            boot_sa1.append(mb.named_steps["logisticregression"].coef_[0][0] / mb.named_steps["standardscaler"].scale_[0])
        except Exception:
            continue
    boot_sa1 = np.array(boot_sa1)
    ci_sa1 = (np.exp(np.percentile(boot_sa1, 2.5)), np.exp(np.percentile(boot_sa1, 97.5)))
    sensitivity_results.append(("Excluding NMB patients", len(sa1_df), f"{or_sa1:.2f}", f"({ci_sa1[0]:.2f}-{ci_sa1[1]:.2f})"))
    print(f"SA1 (no NMB): N={len(sa1_df)}, OR={or_sa1:.2f} ({ci_sa1[0]:.2f}-{ci_sa1[1]:.2f})")

# SA2: Persistent de novo loss (≥2 consecutive absent)
sa2_cohort = cohort[(cohort["de_novo_loss"] == 0) | (cohort["n_absent_late"] >= 2)].copy()
sa2_df = sa2_cohort[features + ["hospital_expire_flag"]].dropna()
if len(sa2_df) > 100:
    X_sa2 = sa2_df[features].values
    y_sa2 = sa2_df["hospital_expire_flag"].values
    m_sa2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m_sa2.fit(X_sa2, y_sa2)
    c_sa2 = m_sa2.named_steps["logisticregression"].coef_[0] / m_sa2.named_steps["standardscaler"].scale_
    or_sa2 = np.exp(c_sa2[0])
    boot_sa2 = []
    for _ in range(1000):
        idx = rng.choice(len(X_sa2), len(X_sa2), replace=True)
        try:
            mb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            mb.fit(X_sa2[idx], y_sa2[idx])
            boot_sa2.append(mb.named_steps["logisticregression"].coef_[0][0] / mb.named_steps["standardscaler"].scale_[0])
        except Exception:
            continue
    boot_sa2 = np.array(boot_sa2)
    ci_sa2 = (np.exp(np.percentile(boot_sa2, 2.5)), np.exp(np.percentile(boot_sa2, 97.5)))
    sensitivity_results.append(("Persistent loss (≥2 absent)", len(sa2_df), f"{or_sa2:.2f}", f"({ci_sa2[0]:.2f}-{ci_sa2[1]:.2f})"))
    print(f"SA2 (persistent): N={len(sa2_df)}, OR={or_sa2:.2f} ({ci_sa2[0]:.2f}-{ci_sa2[1]:.2f})")

# SA3: Excluding neurological primary diagnosis
sa3_cohort = cohort[cohort["neuro_primary"] == 0].copy()
sa3_df = sa3_cohort[features + ["hospital_expire_flag"]].dropna()
if len(sa3_df) > 100:
    X_sa3 = sa3_df[features].values
    y_sa3 = sa3_df["hospital_expire_flag"].values
    m_sa3 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m_sa3.fit(X_sa3, y_sa3)
    c_sa3 = m_sa3.named_steps["logisticregression"].coef_[0] / m_sa3.named_steps["standardscaler"].scale_
    or_sa3 = np.exp(c_sa3[0])
    boot_sa3 = []
    for _ in range(1000):
        idx = rng.choice(len(X_sa3), len(X_sa3), replace=True)
        try:
            mb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            mb.fit(X_sa3[idx], y_sa3[idx])
            boot_sa3.append(mb.named_steps["logisticregression"].coef_[0][0] / mb.named_steps["standardscaler"].scale_[0])
        except Exception:
            continue
    boot_sa3 = np.array(boot_sa3)
    ci_sa3 = (np.exp(np.percentile(boot_sa3, 2.5)), np.exp(np.percentile(boot_sa3, 97.5)))
    sensitivity_results.append(("Excluding neuro primary dx", len(sa3_df), f"{or_sa3:.2f}", f"({ci_sa3[0]:.2f}-{ci_sa3[1]:.2f})"))
    print(f"SA3 (non-neuro): N={len(sa3_df)}, OR={or_sa3:.2f} ({ci_sa3[0]:.2f}-{ci_sa3[1]:.2f})")

sa_df = pd.DataFrame(sensitivity_results, columns=["Analysis", "N", "Adjusted OR", "95% CI"])
sa_df.to_csv(TABLES / "etable2_sensitivity.csv", index=False)

# ============================================================
# SUBGROUP ANALYSES
# ============================================================
print("\n=== SUBGROUP ANALYSES ===")

subgroups = [
    ("Mechanically ventilated", cohort["vent_48h"] == 1),
    ("Not ventilated", cohort["vent_48h"] == 0),
    ("Sedated (any)", cohort["sed_any"] == 1),
    ("Not sedated", cohort["sed_any"] == 0),
    ("Neurological primary dx", cohort["neuro_primary"] == 1),
    ("Non-neurological primary dx", cohort["neuro_primary"] == 0),
    ("Age <=65", cohort["age"] <= 65),
    ("Age >65", cohort["age"] > 65),
]

subgroup_results = []
for name, mask in subgroups:
    sub = cohort[mask][features + ["hospital_expire_flag"]].dropna()
    if len(sub) < 50 or sub["de_novo_loss"].sum() < 10:
        subgroup_results.append((name, len(sub), int(sub["de_novo_loss"].sum()), "N/A", "N/A"))
        continue
    Xs = sub[features].values
    ys = sub["hospital_expire_flag"].values
    ms = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    ms.fit(Xs, ys)
    cs = ms.named_steps["logisticregression"].coef_[0] / ms.named_steps["standardscaler"].scale_
    ors = np.exp(cs[0])
    boot_s = []
    for _ in range(500):
        idx = rng.choice(len(Xs), len(Xs), replace=True)
        try:
            mb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            mb.fit(Xs[idx], ys[idx])
            boot_s.append(mb.named_steps["logisticregression"].coef_[0][0] / mb.named_steps["standardscaler"].scale_[0])
        except Exception:
            continue
    boot_s = np.array(boot_s)
    ci = (np.exp(np.percentile(boot_s, 2.5)), np.exp(np.percentile(boot_s, 97.5)))
    subgroup_results.append((name, len(sub), int(sub["de_novo_loss"].sum()), f"{ors:.2f}", f"({ci[0]:.2f}-{ci[1]:.2f})"))
    print(f"  {name}: N={len(sub)}, de novo={int(sub['de_novo_loss'].sum())}, OR={ors:.2f} ({ci[0]:.2f}-{ci[1]:.2f})")

sg_df = pd.DataFrame(subgroup_results, columns=["Subgroup", "N", "De novo loss", "Adjusted OR", "95% CI"])
sg_df.to_csv(TABLES / "etable3_subgroups.csv", index=False)

# ============================================================
# E-VALUE
# ============================================================
print("\n=== E-VALUE ===")
primary_or = ors  # from primary model
e_value = float(primary_or) + np.sqrt(float(primary_or) * (float(primary_or) - 1)) if float(ors) > 1 else 1/float(primary_or) + np.sqrt(1/float(primary_or) * (1/float(primary_or) - 1))
# Recalculate with the actual primary OR
primary_or_val = np.exp(original_coefs[0])
if primary_or_val >= 1:
    e_val = primary_or_val + np.sqrt(primary_or_val * (primary_or_val - 1))
else:
    inv = 1 / primary_or_val
    e_val = inv + np.sqrt(inv * (inv - 1))
print(f"Primary adjusted OR (de novo loss): {primary_or_val:.2f}")
print(f"E-value: {e_val:.2f}")

# ============================================================
# COMPREHENSIVE RESULTS DIGEST
# ============================================================
print("\n=== SAVING RESULTS DIGEST ===")
stats_digest = {
    "cohort_n": int(len(analysis_df)),
    "de_novo_n": int(analysis_df["de_novo_loss"].sum()),
    "de_novo_pct": round(100 * analysis_df["de_novo_loss"].mean(), 1),
    "intact_n": int((analysis_df["de_novo_loss"] == 0).sum()),
    "mortality_overall_n": int(y.sum()),
    "mortality_overall_pct": round(100 * y.mean(), 1),
    "mortality_denovo_n": int(analysis_df[analysis_df["de_novo_loss"]==1]["hospital_expire_flag"].sum()),
    "mortality_denovo_pct": round(100 * analysis_df[analysis_df["de_novo_loss"]==1]["hospital_expire_flag"].mean(), 1),
    "mortality_intact_n": int(analysis_df[analysis_df["de_novo_loss"]==0]["hospital_expire_flag"].sum()),
    "mortality_intact_pct": round(100 * analysis_df[analysis_df["de_novo_loss"]==0]["hospital_expire_flag"].mean(), 1),
    "unadjusted_or": round(unadj_or, 2),
    "unadjusted_or_ci_low": round(unadj_ci[0], 2),
    "unadjusted_or_ci_high": round(unadj_ci[1], 2),
    "adjusted_or": round(float(np.exp(original_coefs[0])), 2),
    "adjusted_or_ci_low": round(float(or_ci_low[0]), 2),
    "adjusted_or_ci_high": round(float(or_ci_high[0]), 2),
    "model_auroc": round(auroc, 3),
    "model_auroc_cv": round(cv_auroc, 3),
    "model_brier": round(brier, 3),
    "e_value": round(e_val, 2),
    "age_overall_median": round(float(cohort["age"].median()), 1),
    "age_overall_iqr": f"{cohort['age'].quantile(0.25):.0f}-{cohort['age'].quantile(0.75):.0f}",
    "male_overall_pct": round(100 * cohort["male"].mean(), 1),
    "vent_48h_pct": round(100 * cohort["vent_48h"].mean(), 1),
    "sed_any_pct": round(100 * cohort["sed_any"].mean(), 1),
    "nmb_any_pct": round(100 * cohort["nmb_any"].mean(), 1),
    "gcs_median": round(float(cohort["gcs_total"].median()), 1),
    "icu_los_median_days": round(float(cohort["icu_los"].median()), 1),
    "icu_los_denovo_median": round(float(cohort[cohort["de_novo_loss"]==1]["icu_los"].median()), 1),
    "icu_los_intact_median": round(float(cohort[cohort["de_novo_loss"]==0]["icu_los"].median()), 1),
    "first_absent_hours_median": round(float(cohort[cohort["de_novo_loss"]==1]["first_absent_hours"].median()), 1),
    "first_absent_hours_iqr_25": round(float(cohort[cohort["de_novo_loss"]==1]["first_absent_hours"].quantile(0.25)), 1),
    "first_absent_hours_iqr_75": round(float(cohort[cohort["de_novo_loss"]==1]["first_absent_hours"].quantile(0.75)), 1),
}

# Add sensitivity analysis results
for i, (name, n, or_str, ci_str) in enumerate(sensitivity_results):
    key = f"sensitivity_{i+1}"
    stats_digest[f"{key}_name"] = name
    stats_digest[f"{key}_n"] = int(n)
    stats_digest[f"{key}_or"] = or_str
    stats_digest[f"{key}_ci"] = ci_str

# Add subgroup results
for i, (name, n, dn, or_str, ci_str) in enumerate(subgroup_results):
    key = f"subgroup_{i+1}"
    stats_digest[f"{key}_name"] = name
    stats_digest[f"{key}_n"] = int(n)
    stats_digest[f"{key}_denovo"] = int(dn)
    stats_digest[f"{key}_or"] = or_str
    stats_digest[f"{key}_ci"] = ci_str

with open(OUT / "stats_digest.json", "w") as f:
    json.dump(stats_digest, f, indent=2)
print(f"Stats digest saved to {OUT / 'stats_digest.json'}")

# Merge into results_digest.json
with open(OUT / "results_digest.json") as f:
    rd = json.load(f)
rd.update(stats_digest)
with open(OUT / "results_digest.json", "w") as f:
    json.dump(rd, f, indent=2)
print("Results digest updated.")

print("\n=== ANALYSIS COMPLETE ===")

"""
02_feature_engineering.py
Engineer covariates for the de novo corneal reflex loss analysis.
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path(r"C:\Claude projects\Alon\corneal_icu\output\intermediate")

print("Loading cohort and event data...")
cohort = pd.read_parquet(OUT / "cohort.parquet")
nmb = pd.read_parquet(OUT / "nmb_events.parquet")
sedation = pd.read_parquet(OUT / "sedation_events.parquet")
gcs = pd.read_parquet(OUT / "gcs_scores.parquet")
vasopressors = pd.read_parquet(OUT / "vasopressors.parquet")
diagnoses = pd.read_parquet(OUT / "diagnoses.parquet")
vent = pd.read_parquet(OUT / "ventilation.parquet")

cohort["intime"] = pd.to_datetime(cohort["intime"])
cohort["first_absent_time"] = pd.to_datetime(cohort["first_absent_time"])

# --- GCS at admission (first assessment) ---
print("Engineering GCS at admission...")
gcs["charttime"] = pd.to_datetime(gcs["charttime"])
gcs_map = {220739: "gcs_eye", 223901: "gcs_verbal", 223900: "gcs_motor"}
gcs["component"] = gcs["itemid"].map(gcs_map)

cohort_intime = cohort[["stay_id", "intime"]].copy()
gcs_m = gcs.merge(cohort_intime, on="stay_id")
gcs_m["hours"] = (gcs_m["charttime"] - gcs_m["intime"]).dt.total_seconds() / 3600
gcs_early = gcs_m[(gcs_m["hours"] >= 0) & (gcs_m["hours"] <= 24)]
gcs_first = gcs_early.sort_values("charttime").groupby(["stay_id", "component"]).first().reset_index()
gcs_pivot = gcs_first.pivot(index="stay_id", columns="component", values="valuenum")
gcs_pivot["gcs_total"] = gcs_pivot[["gcs_eye", "gcs_motor", "gcs_verbal"]].sum(axis=1)
cohort = cohort.merge(gcs_pivot.reset_index(), on="stay_id", how="left")

# --- Sedation at 48h (any exposure in first 48h) ---
print("Engineering sedation features...")
sedation["starttime"] = pd.to_datetime(sedation["starttime"])
sed_m = sedation.merge(cohort[["stay_id", "intime"]], on="stay_id")
sed_m["hours_start"] = (sed_m["starttime"] - sed_m["intime"]).dt.total_seconds() / 3600
sed_48 = sed_m[sed_m["hours_start"] <= 48]

for drug in ["Propofol", "Midazolam (Versed)", "Dexmedetomidine (Precedex)", "Fentanyl", "Fentanyl (Concentrate)", "Lorazepam (Ativan)"]:
    col = drug.split("(")[0].strip().lower().replace(" ", "_")
    drug_stays = sed_48[sed_48["drug_name"] == drug]["stay_id"].unique()
    cohort[f"sed_{col}"] = cohort["stay_id"].isin(drug_stays).astype(int)

cohort["sed_any_benzo"] = ((cohort["sed_midazolam"] == 1) | (cohort["sed_lorazepam"] == 1)).astype(int)
cohort["sed_any"] = ((cohort["sed_propofol"] == 1) | (cohort["sed_any_benzo"] == 1) | (cohort["sed_dexmedetomidine"] == 1)).astype(int)

# --- NMB exposure ---
print("Engineering NMB features...")
nmb["starttime"] = pd.to_datetime(nmb["starttime"])
nmb_m = nmb.merge(cohort[["stay_id", "intime"]], on="stay_id")
nmb_m["hours_start"] = (nmb_m["starttime"] - nmb_m["intime"]).dt.total_seconds() / 3600
nmb_any = nmb_m[nmb_m["stay_id"].isin(cohort["stay_id"])].groupby("stay_id").size().reset_index(name="nmb_events")
cohort = cohort.merge(nmb_any, on="stay_id", how="left")
cohort["nmb_events"] = cohort["nmb_events"].fillna(0).astype(int)
cohort["nmb_any"] = (cohort["nmb_events"] > 0).astype(int)

# NMB near de novo loss event (within 6h before absent)
nmb_near = []
for _, row in cohort[cohort["de_novo_loss"] == 1].iterrows():
    t = row["first_absent_time"]
    if pd.isna(t):
        continue
    nmb_stay = nmb_m[nmb_m["stay_id"] == row["stay_id"]]
    nmb_stay["endtime"] = pd.to_datetime(nmb_stay["endtime"])
    near = nmb_stay[(nmb_stay["endtime"] >= t - pd.Timedelta(hours=6)) & (nmb_stay["starttime"] <= t)]
    if len(near) > 0:
        nmb_near.append(row["stay_id"])
cohort["nmb_near_event"] = cohort["stay_id"].isin(nmb_near).astype(int)

# --- Vasopressor use in first 48h ---
print("Engineering vasopressor features...")
vasopressors["starttime"] = pd.to_datetime(vasopressors["starttime"])
vp_m = vasopressors.merge(cohort[["stay_id", "intime"]], on="stay_id")
vp_m["hours_start"] = (vp_m["starttime"] - vp_m["intime"]).dt.total_seconds() / 3600
vp_48 = vp_m[vp_m["hours_start"] <= 48]
vp_stays = vp_48["stay_id"].unique()
cohort["vasopressor_48h"] = cohort["stay_id"].isin(vp_stays).astype(int)

# --- Mechanical ventilation in first 48h ---
print("Engineering ventilation features...")
vent["starttime"] = pd.to_datetime(vent["starttime"])
vent_m = vent.merge(cohort[["stay_id", "intime"]], on="stay_id")
vent_m["hours_start"] = (vent_m["starttime"] - vent_m["intime"]).dt.total_seconds() / 3600
vent_48 = vent_m[vent_m["hours_start"] <= 48]
vent_stays = vent_48["stay_id"].unique()
cohort["vent_48h"] = cohort["stay_id"].isin(vent_stays).astype(int)

# --- Elixhauser comorbidities (simplified) ---
print("Engineering comorbidity features...")
neuro_icd9 = ["430", "431", "432", "433", "434", "435", "436", "437",
              "345", "340", "341", "342", "343", "344",
              "3310", "3311", "3312", "332", "3330", "3334"]
neuro_icd10_prefix = ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67",
                      "G40", "G41", "G35", "G36", "G37",
                      "G20", "G21", "G30", "G31",
                      "G80", "G81", "G82", "G83"]
dm_icd9 = ["250"]
dm_icd10_prefix = ["E10", "E11", "E13"]

diag_hadm = cohort[["stay_id", "hadm_id"]].drop_duplicates()
diag_m = diagnoses.merge(diag_hadm, on="hadm_id")

def has_icd(df, icd9_codes, icd10_prefixes, stay_ids):
    icd9_match = df[(df["icd_version"] == 9) & (df["icd_code"].isin(icd9_codes))]["stay_id"].unique()
    icd10_match = set()
    for prefix in icd10_prefixes:
        matches = df[(df["icd_version"] == 10) & (df["icd_code"].str.startswith(prefix))]["stay_id"].unique()
        icd10_match.update(matches)
    return pd.Series(stay_ids).isin(set(icd9_match) | icd10_match).values

cohort["neuro_comorbidity"] = has_icd(diag_m, neuro_icd9, neuro_icd10_prefix, cohort["stay_id"].values).astype(int)
cohort["diabetes"] = has_icd(diag_m, dm_icd9, dm_icd10_prefix, cohort["stay_id"].values).astype(int)

# Neurological primary diagnosis (seq_num = 1)
primary_dx = diag_m[diag_m["seq_num"] == 1].copy()
cohort["neuro_primary"] = has_icd(primary_dx, neuro_icd9, neuro_icd10_prefix, cohort["stay_id"].values).astype(int)

# Total Elixhauser count (simplified: count unique ICD code groups)
elix_count = diag_m.groupby("stay_id")["icd_code"].nunique().reset_index(name="n_diagnoses")
cohort = cohort.merge(elix_count, on="stay_id", how="left")
cohort["n_diagnoses"] = cohort["n_diagnoses"].fillna(0).astype(int)

# --- Admission type ---
cohort["emergency_admit"] = cohort["admission_type"].str.contains("EMERGENCY|URGENT", case=False, na=False).astype(int)
cohort["surgical_admit"] = cohort["admission_type"].str.contains("SURGICAL|ELECTIVE", case=False, na=False).astype(int)

# --- Discharge disposition ---
cohort["discharge_home"] = cohort["discharge_location"].str.contains("HOME", case=False, na=False).astype(int)

# --- Clean up ---
cohort["age_group"] = pd.cut(cohort["age"], bins=[0, 45, 65, 80, 200], labels=["18-45", "46-65", "66-80", ">80"])
cohort["male"] = (cohort["gender"] == "M").astype(int)

print(f"\nFinal cohort shape: {cohort.shape}")
print(f"Columns: {list(cohort.columns)}")

cohort.to_parquet(OUT / "cohort_features.parquet", index=False)
print(f"Saved to {OUT / 'cohort_features.parquet'}")

# Quick summary
print("\n=== FEATURE SUMMARY ===")
for col in ["de_novo_loss", "hospital_expire_flag", "male", "emergency_admit",
            "vent_48h", "vasopressor_48h", "sed_propofol", "sed_any_benzo",
            "sed_dexmedetomidine", "nmb_any", "neuro_comorbidity", "neuro_primary", "diabetes"]:
    if col in cohort.columns:
        print(f"  {col}: {cohort[col].sum():,} ({100*cohort[col].mean():.1f}%)")

print(f"  Age median: {cohort['age'].median():.0f} (IQR {cohort['age'].quantile(0.25):.0f}-{cohort['age'].quantile(0.75):.0f})")
print(f"  GCS total median: {cohort['gcs_total'].median():.0f} (IQR {cohort['gcs_total'].quantile(0.25):.0f}-{cohort['gcs_total'].quantile(0.75):.0f})")

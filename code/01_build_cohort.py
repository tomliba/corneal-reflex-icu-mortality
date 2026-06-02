"""
01_build_cohort.py
Build the study cohort for de novo corneal reflex loss analysis.
Reads MIMIC-IV 3.1 .csv.gz files directly via DuckDB.
"""
import duckdb
import pandas as pd
import json
from pathlib import Path

MIMIC = r"C:\Claude projects\Alon\mimic-iv-3.1"
OUT = Path(r"C:\Claude projects\Alon\corneal_icu\output\intermediate")
OUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

print("Step 1: Loading ICU stays...")
con.execute(f"""
CREATE TABLE icustays AS
SELECT stay_id, subject_id, hadm_id,
       intime, outtime,
       los
FROM read_csv_auto('{MIMIC}/icu/icustays.csv.gz')
""")
n_icu = con.execute("SELECT COUNT(*) FROM icustays").fetchone()[0]
print(f"  {n_icu:,} ICU stays loaded")

print("Step 2: Loading admissions for mortality...")
con.execute(f"""
CREATE TABLE admissions AS
SELECT hadm_id, subject_id, admittime, dischtime,
       admission_type, discharge_location,
       hospital_expire_flag
FROM read_csv_auto('{MIMIC}/hosp/admissions.csv.gz')
""")

print("Step 3: Loading patients for demographics...")
con.execute(f"""
CREATE TABLE patients AS
SELECT subject_id, gender, anchor_age, anchor_year, dod
FROM read_csv_auto('{MIMIC}/hosp/patients.csv.gz')
""")

print("Step 4: Extracting corneal reflex assessments...")
con.execute(f"""
CREATE TABLE corneal_reflex AS
SELECT c.subject_id, c.stay_id, c.hadm_id, c.charttime,
       c.itemid, c.value,
       i.intime,
       EPOCH(c.charttime - i.intime) / 3600.0 AS hours_since_admit
FROM read_csv_auto('{MIMIC}/icu/chartevents.csv.gz') c
JOIN icustays i ON c.stay_id = i.stay_id
WHERE c.itemid IN (228416, 228415, 224730, 224731)
  AND c.charttime >= i.intime
""")
n_cr = con.execute("SELECT COUNT(*) FROM corneal_reflex").fetchone()[0]
print(f"  {n_cr:,} corneal reflex assessments extracted")

print("Step 5: Identifying intact-on-admission cohort...")
con.execute("""
CREATE TABLE intact_early AS
SELECT stay_id, subject_id, COUNT(*) as n_early_assessments
FROM corneal_reflex
WHERE hours_since_admit <= 48
GROUP BY stay_id, subject_id
HAVING SUM(CASE WHEN value = 'Absent' THEN 1 ELSE 0 END) = 0
   AND COUNT(*) >= 2
""")
n_intact = con.execute("SELECT COUNT(*) FROM intact_early").fetchone()[0]
print(f"  {n_intact:,} stays with all-intact reflexes in first 48h")

print("Step 6: Identifying de novo loss events...")
con.execute("""
CREATE TABLE late_assessments AS
SELECT cr.stay_id, cr.subject_id, cr.charttime, cr.value,
       cr.hours_since_admit, cr.itemid
FROM corneal_reflex cr
JOIN intact_early ie ON cr.stay_id = ie.stay_id
WHERE cr.hours_since_admit > 48
""")

con.execute("""
CREATE TABLE de_novo_events AS
SELECT stay_id, subject_id,
       MIN(CASE WHEN value = 'Absent' THEN charttime END) AS first_absent_time,
       MIN(CASE WHEN value = 'Absent' THEN hours_since_admit END) AS first_absent_hours,
       COUNT(*) AS n_late_assessments,
       SUM(CASE WHEN value = 'Absent' THEN 1 ELSE 0 END) AS n_absent_late,
       MAX(CASE WHEN value = 'Absent' THEN 1 ELSE 0 END) AS had_denovo_loss
FROM late_assessments
GROUP BY stay_id, subject_id
""")

print("Step 7: Building the analysis cohort...")
cohort = con.execute("""
SELECT
    ie.stay_id,
    ie.subject_id,
    i.hadm_id,
    i.intime,
    i.outtime,
    i.los AS icu_los,
    p.gender,
    p.anchor_age + (YEAR(i.intime) - p.anchor_year) AS age,
    a.admission_type,
    a.discharge_location,
    a.hospital_expire_flag,
    EPOCH(a.dischtime - a.admittime) / 86400.0 AS hospital_los_days,
    ie.n_early_assessments,
    COALESCE(dn.n_late_assessments, 0) AS n_late_assessments,
    COALESCE(dn.had_denovo_loss, 0) AS de_novo_loss,
    dn.first_absent_time,
    dn.first_absent_hours,
    COALESCE(dn.n_absent_late, 0) AS n_absent_late
FROM intact_early ie
JOIN icustays i ON ie.stay_id = i.stay_id
JOIN patients p ON ie.subject_id = p.subject_id
JOIN admissions a ON i.hadm_id = a.hadm_id
LEFT JOIN de_novo_events dn ON ie.stay_id = dn.stay_id
WHERE COALESCE(dn.n_late_assessments, 0) > 0
""").fetchdf()

print(f"  Analysis cohort: {len(cohort):,} stays")
print(f"  De novo loss: {cohort['de_novo_loss'].sum():,} ({100*cohort['de_novo_loss'].mean():.1f}%)")
print(f"  Hospital mortality: {cohort['hospital_expire_flag'].sum():,} ({100*cohort['hospital_expire_flag'].mean():.1f}%)")

cohort.to_parquet(OUT / "cohort.parquet", index=False)
print(f"  Saved to {OUT / 'cohort.parquet'}")

print("\nStep 8: Extracting NMB exposure windows...")
nmb = con.execute(f"""
SELECT i.stay_id, i.subject_id, i.starttime, i.endtime,
       d.label AS drug_name, i.amount, i.amountuom
FROM read_csv_auto('{MIMIC}/icu/inputevents.csv.gz') i
JOIN read_csv_auto('{MIMIC}/icu/d_items.csv.gz') d ON i.itemid = d.itemid
WHERE d.label IN ('Cisatracurium', 'Vecuronium', 'Rocuronium')
""").fetchdf()
nmb.to_parquet(OUT / "nmb_events.parquet", index=False)
print(f"  {len(nmb):,} NMB events extracted")

print("\nStep 9: Extracting sedation exposure...")
sedation = con.execute(f"""
SELECT i.stay_id, i.subject_id, i.starttime, i.endtime,
       d.label AS drug_name, i.amount, i.amountuom, i.rate, i.rateuom
FROM read_csv_auto('{MIMIC}/icu/inputevents.csv.gz') i
JOIN read_csv_auto('{MIMIC}/icu/d_items.csv.gz') d ON i.itemid = d.itemid
WHERE d.label IN ('Propofol', 'Midazolam (Versed)', 'Dexmedetomidine (Precedex)',
                  'Fentanyl', 'Fentanyl (Concentrate)', 'Lorazepam (Ativan)')
""").fetchdf()
sedation.to_parquet(OUT / "sedation_events.parquet", index=False)
print(f"  {len(sedation):,} sedation events extracted")

print("\nStep 10: Extracting GCS scores...")
gcs = con.execute(f"""
SELECT c.stay_id, c.subject_id, c.charttime, c.itemid,
       d.label, c.valuenum
FROM read_csv_auto('{MIMIC}/icu/chartevents.csv.gz') c
JOIN read_csv_auto('{MIMIC}/icu/d_items.csv.gz') d ON c.itemid = d.itemid
JOIN intact_early ie ON c.stay_id = ie.stay_id
WHERE c.itemid IN (220739, 223901, 223900)
""").fetchdf()
gcs.to_parquet(OUT / "gcs_scores.parquet", index=False)
print(f"  {len(gcs):,} GCS component scores extracted")

print("\nStep 11: Extracting vasopressor use...")
vasopressors = con.execute(f"""
SELECT i.stay_id, i.subject_id, i.starttime, i.endtime,
       d.label AS drug_name, i.rate, i.rateuom
FROM read_csv_auto('{MIMIC}/icu/inputevents.csv.gz') i
JOIN read_csv_auto('{MIMIC}/icu/d_items.csv.gz') d ON i.itemid = d.itemid
JOIN intact_early ie ON i.stay_id = ie.stay_id
WHERE d.label IN ('Norepinephrine', 'Vasopressin', 'Phenylephrine', 'Epinephrine', 'Dopamine')
""").fetchdf()
vasopressors.to_parquet(OUT / "vasopressors.parquet", index=False)
print(f"  {len(vasopressors):,} vasopressor events extracted")

print("\nStep 12: Extracting diagnoses for comorbidities...")
diagnoses = con.execute(f"""
SELECT d.subject_id, d.hadm_id, d.icd_code, d.icd_version, d.seq_num
FROM read_csv_auto('{MIMIC}/hosp/diagnoses_icd.csv.gz') d
JOIN (SELECT DISTINCT hadm_id FROM icustays i JOIN intact_early ie ON i.stay_id = ie.stay_id) h
    ON d.hadm_id = h.hadm_id
""").fetchdf()
diagnoses.to_parquet(OUT / "diagnoses.parquet", index=False)
print(f"  {len(diagnoses):,} diagnosis codes extracted")

print("\nStep 13: Extracting ventilation events...")
vent = con.execute(f"""
SELECT p.stay_id, p.subject_id, p.starttime, p.endtime,
       d.label
FROM read_csv_auto('{MIMIC}/icu/procedureevents.csv.gz') p
JOIN read_csv_auto('{MIMIC}/icu/d_items.csv.gz') d ON p.itemid = d.itemid
JOIN intact_early ie ON p.stay_id = ie.stay_id
WHERE p.itemid IN (225792, 225794, 227194, 224385, 227287)
""").fetchdf()
vent.to_parquet(OUT / "ventilation.parquet", index=False)
print(f"  {len(vent):,} ventilation events extracted")

digest = {
    "cohort_total": int(len(cohort)),
    "de_novo_loss_n": int(cohort["de_novo_loss"].sum()),
    "de_novo_loss_pct": round(100 * cohort["de_novo_loss"].mean(), 1),
    "remained_intact_n": int((cohort["de_novo_loss"] == 0).sum()),
    "mortality_denovo": int(cohort.loc[cohort["de_novo_loss"] == 1, "hospital_expire_flag"].sum()),
    "mortality_intact": int(cohort.loc[cohort["de_novo_loss"] == 0, "hospital_expire_flag"].sum()),
    "mortality_pct_denovo": round(100 * cohort.loc[cohort["de_novo_loss"] == 1, "hospital_expire_flag"].mean(), 1),
    "mortality_pct_intact": round(100 * cohort.loc[cohort["de_novo_loss"] == 0, "hospital_expire_flag"].mean(), 1),
    "age_median": round(float(cohort["age"].median()), 1),
    "age_iqr_25": round(float(cohort["age"].quantile(0.25)), 1),
    "age_iqr_75": round(float(cohort["age"].quantile(0.75)), 1),
    "male_pct": round(100 * (cohort["gender"] == "M").mean(), 1),
    "icu_los_median": round(float(cohort["icu_los"].median()), 1),
}

with open(OUT.parent / "results_digest.json", "w") as f:
    json.dump(digest, f, indent=2)
print(f"\nResults digest saved to {OUT.parent / 'results_digest.json'}")
print("\n=== COHORT BUILD COMPLETE ===")

con.close()

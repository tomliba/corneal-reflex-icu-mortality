# Data Access

This study uses the MIMIC-IV version 3.1 database. The data are publicly available to credentialed researchers through PhysioNet.

## How to Obtain the Data

1. **Create a PhysioNet account** at https://physionet.org/register/
2. **Complete the required training**: CITI "Data or Specimens Only Research" course
3. **Sign the data use agreement** for MIMIC-IV at https://physionet.org/content/mimiciv/3.1/
4. **Download** the `hosp/` and `icu/` directories

## Data Version

This analysis uses MIMIC-IV **version 3.1** (released 2024). Results may differ with other versions due to updated data processing and additional patient records.

## Required Tables

From `hosp/`:
- admissions.csv.gz
- patients.csv.gz
- diagnoses_icd.csv.gz
- d_icd_diagnoses.csv.gz

From `icu/`:
- icustays.csv.gz
- chartevents.csv.gz
- d_items.csv.gz
- inputevents.csv.gz
- procedureevents.csv.gz

## Key Item Identifiers

| Variable | Item ID(s) | Table |
|---|---|---|
| Corneal Reflex Right | 228416, 224730 | chartevents |
| Corneal Reflex Left | 228415, 224731 | chartevents |
| GCS Eye Opening | 220739 | chartevents |
| GCS Verbal | 223901 | chartevents |
| GCS Motor | 223900 | chartevents |

Sedation and NMB agents are identified by drug label string matching in the inputevents table. See code/02_feature_engineering.py for the complete list.

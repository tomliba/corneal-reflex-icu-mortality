"""
04_figures.py
Publication-quality figures for the de novo corneal reflex loss study.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path
import json

OUT = Path(r"C:\Claude projects\Alon\corneal_icu\output")
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

cohort = pd.read_parquet(OUT / "intermediate" / "cohort_features.parquet")
with open(OUT / "stats_digest.json") as f:
    digest = json.load(f)

COLORS = {"intact": "#0072B2", "denovo": "#D55E00", "neutral": "#999999"}

# ============================================================
# FIGURE 1: Cohort flow diagram (text-based, saved as figure)
# ============================================================
print("Generating Figure 1: Cohort flow...")
fig, ax = plt.subplots(figsize=(6, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

boxes = [
    (5, 9.2, f"ICU stays with corneal reflex\nassessments\n(n = 33,353)"),
    (5, 7.4, f"Intact bilateral corneal reflexes\nin first 48 hours (>=2 assessments)\n(n = 21,750)"),
    (5, 5.6, f">=1 corneal reflex assessment\nafter 48 hours\n(n = 7,247)"),
    (2.5, 3.5, f"Remained intact\n(n = 6,147)"),
    (7.5, 3.5, f"De novo loss\n(n = 1,100)"),
]

exclusions = [
    (8.5, 8.3, f"Excluded: any absent\nreflex in first 48h\n(n = 11,603)"),
    (8.5, 6.5, f"Excluded: no assessment\nafter 48h\n(n = 14,503)"),
]

for x, y, text in boxes:
    ax.add_patch(plt.Rectangle((x-1.8, y-0.55), 3.6, 1.1, fill=False, edgecolor="black", linewidth=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=8)

for x, y, text in exclusions:
    ax.text(x, y, text, ha="center", va="center", fontsize=7, style="italic", color="#555555")

ax.annotate("", xy=(5, 7.95), xytext=(5, 8.65), arrowprops=dict(arrowstyle="->", lw=1))
ax.annotate("", xy=(5, 6.15), xytext=(5, 6.85), arrowprops=dict(arrowstyle="->", lw=1))
ax.annotate("", xy=(2.5, 4.05), xytext=(4, 5.05), arrowprops=dict(arrowstyle="->", lw=1))
ax.annotate("", xy=(7.5, 4.05), xytext=(6, 5.05), arrowprops=dict(arrowstyle="->", lw=1))

for fmt in ["pdf", "png"]:
    fig.savefig(FIGS / f"figure1_flow.{fmt}")
plt.close()
print("  Saved figure1_flow.pdf/png")

# ============================================================
# FIGURE 2: Kaplan-Meier-style mortality over time
# ============================================================
print("Generating Figure 2: Survival comparison...")

cohort["intime"] = pd.to_datetime(cohort["intime"])
cohort["outtime"] = pd.to_datetime(cohort["outtime"])

def simple_km(df, time_col_days, event_col, max_days=30):
    times = np.arange(0, max_days + 1, 1)
    survival = []
    at_risk = []
    for t in times:
        alive = ((df[time_col_days] > t) | ((df[time_col_days] <= t) & (df[event_col] == 0))).sum()
        total = (df[time_col_days] >= t).sum()
        surv = alive / len(df) if len(df) > 0 else 1
        survival.append(1 - (df[(df[time_col_days] <= t) & (df[event_col] == 1)].shape[0] / len(df)))
        at_risk.append(total)
    return times, np.array(survival), np.array(at_risk)

cohort["follow_up_days"] = cohort["hospital_los_days"].clip(upper=30)

fig, ax = plt.subplots(figsize=(5.5, 4))

for grp, label, color in [(0, "Remained intact", COLORS["intact"]), (1, "De novo loss", COLORS["denovo"])]:
    sub = cohort[cohort["de_novo_loss"] == grp]
    t, s, ar = simple_km(sub, "follow_up_days", "hospital_expire_flag", 30)
    ax.step(t, s * 100, where="post", color=color, linewidth=1.5, label=label)

ax.set_xlabel("Days from ICU admission")
ax.set_ylabel("Survival (%)")
ax.set_xlim(0, 30)
ax.set_ylim(40, 102)
ax.legend(loc="lower left", frameon=False, fontsize=8)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))

mort_dn = digest["mortality_denovo_pct"]
mort_in = digest["mortality_intact_pct"]
ax.text(15, 90, f"Adjusted OR {digest['adjusted_or']}\n(95% CI {digest['adjusted_or_ci_low']}-{digest['adjusted_or_ci_high']})",
        fontsize=8, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))

for fmt in ["pdf", "png"]:
    fig.savefig(FIGS / f"figure2_survival.{fmt}")
plt.close()
print("  Saved figure2_survival.pdf/png")

# ============================================================
# FIGURE 3: Forest plot
# ============================================================
print("Generating Figure 3: Forest plot...")

forest_data = [
    ("Primary analysis", digest["cohort_n"], digest["adjusted_or"],
     digest["adjusted_or_ci_low"], digest["adjusted_or_ci_high"]),
]

sa_labels = ["Excluding NMB patients", "Persistent loss only", "Excluding neuro primary dx"]
for i, lab in enumerate(sa_labels, 1):
    key = f"sensitivity_{i}"
    n = digest.get(f"{key}_n", 0)
    or_str = digest.get(f"{key}_or", "1.00")
    ci_str = digest.get(f"{key}_ci", "(1.00-1.00)")
    or_val = float(or_str)
    ci_parts = ci_str.strip("()").split("-")
    ci_lo, ci_hi = float(ci_parts[0]), float(ci_parts[1])
    forest_data.append((lab, n, or_val, ci_lo, ci_hi))

sg_names = ["Ventilated", "Not ventilated", "Sedated", "Not sedated",
            "Neuro primary dx", "Non-neuro primary dx", "Age <=65", "Age >65"]
for i, lab in enumerate(sg_names, 1):
    key = f"subgroup_{i}"
    n = digest.get(f"{key}_n", 0)
    or_str = digest.get(f"{key}_or", "N/A")
    ci_str = digest.get(f"{key}_ci", "N/A")
    if or_str == "N/A":
        continue
    or_val = float(or_str)
    ci_parts = ci_str.strip("()").split("-")
    ci_lo, ci_hi = float(ci_parts[0]), float(ci_parts[1])
    forest_data.append((lab, n, or_val, ci_lo, ci_hi))

fig, ax = plt.subplots(figsize=(6, 5.5))
y_positions = list(range(len(forest_data) - 1, -1, -1))

for i, (label, n, or_val, ci_lo, ci_hi) in enumerate(forest_data):
    y = y_positions[i]
    color = COLORS["denovo"] if i == 0 else COLORS["neutral"]
    marker = "D" if i == 0 else "o"
    ms = 8 if i == 0 else 6
    ax.plot(or_val, y, marker, color=color, markersize=ms, zorder=3)
    ax.plot([ci_lo, ci_hi], [y, y], "-", color=color, linewidth=1.5, zorder=2)
    ax.text(-0.3, y, f"{label} (n={n:,})", ha="right", va="center", fontsize=7.5)
    ax.text(max(ci_hi, or_val) + 0.15, y, f"{or_val:.2f} ({ci_lo:.2f}-{ci_hi:.2f})",
            ha="left", va="center", fontsize=7)

ax.axvline(1, color="#cccccc", linewidth=0.8, linestyle="--", zorder=1)
ax.axhline(len(forest_data) - 4.5, color="#eeeeee", linewidth=0.5, zorder=0)
ax.set_xlabel("Adjusted Odds Ratio (95% CI)")
ax.set_yticks([])
ax.set_xlim(0.5, 7)

for fmt in ["pdf", "png"]:
    fig.savefig(FIGS / f"figure3_forest.{fmt}")
plt.close()
print("  Saved figure3_forest.pdf/png")

# ============================================================
# eFIGURE 1: Time-to-de-novo-loss distribution
# ============================================================
print("Generating eFigure 1: Time to de novo loss...")
dn_times = cohort[cohort["de_novo_loss"] == 1]["first_absent_hours"].dropna()

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.hist(dn_times, bins=np.arange(48, 500, 12), color=COLORS["denovo"], alpha=0.7, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Hours since ICU admission")
ax.set_ylabel("Number of patients")
ax.axvline(dn_times.median(), color="black", linewidth=1, linestyle="--", label=f"Median: {dn_times.median():.0f}h")
ax.legend(frameon=False, fontsize=8)

for fmt in ["pdf", "png"]:
    fig.savefig(FIGS / f"efigure1_time_to_loss.{fmt}")
plt.close()
print("  Saved efigure1_time_to_loss.pdf/png")

# ============================================================
# eFIGURE 2: Assessment frequency over ICU days
# ============================================================
print("Generating eFigure 2: Assessment frequency...")

cohort_cr = pd.read_parquet(OUT / "intermediate" / "cohort_features.parquet")
import duckdb
con = duckdb.connect()
MIMIC = r"C:\Claude projects\Alon\mimic-iv-3.1"

assess_freq = con.execute(f"""
WITH cr AS (
    SELECT c.stay_id, c.charttime,
           i.intime,
           CAST(FLOOR(EPOCH(c.charttime - i.intime) / 86400.0) AS INT) AS icu_day
    FROM read_csv_auto('{MIMIC}/icu/chartevents.csv.gz') c
    JOIN read_csv_auto('{MIMIC}/icu/icustays.csv.gz') i ON c.stay_id = i.stay_id
    WHERE c.itemid IN (228416, 228415, 224730, 224731)
      AND c.charttime >= i.intime
      AND EPOCH(c.charttime - i.intime) / 86400.0 < 14
)
SELECT icu_day, COUNT(*) / COUNT(DISTINCT stay_id) AS avg_assessments_per_patient,
       COUNT(DISTINCT stay_id) AS n_patients
FROM cr
GROUP BY icu_day
ORDER BY icu_day
""").fetchdf()
con.close()

fig, ax1 = plt.subplots(figsize=(5, 3.5))
ax1.bar(assess_freq["icu_day"], assess_freq["avg_assessments_per_patient"],
        color=COLORS["intact"], alpha=0.7, edgecolor="white", linewidth=0.5)
ax1.set_xlabel("ICU day")
ax1.set_ylabel("Assessments per patient per day", color=COLORS["intact"])

ax2 = ax1.twinx()
ax2.plot(assess_freq["icu_day"], assess_freq["n_patients"], "o-",
         color=COLORS["denovo"], markersize=4, linewidth=1)
ax2.set_ylabel("Patients with assessments", color=COLORS["denovo"])
ax2.spines["right"].set_visible(True)

for fmt in ["pdf", "png"]:
    fig.savefig(FIGS / f"efigure2_assessment_freq.{fmt}")
plt.close()
print("  Saved efigure2_assessment_freq.pdf/png")

print("\n=== ALL FIGURES GENERATED ===")

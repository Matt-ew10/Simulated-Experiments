# =============================================================================
#  DescriptiveStatistics_violy.py
#  Calculates descriptive statistics and mean & median paired differences
#  for each of the five experimental conditions across 10 participants.
#  Data source: Data/violy.csv (composite scores)
# =============================================================================

import pandas as pd
import numpy as np
from itertools import combinations

# =============================================================================
# LOAD DATA
# =============================================================================

df = pd.read_csv('Data/violy.csv')

# LIST of condition names
conditions : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def print_header(title: str) -> None:
    border = "=" * 65
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")


def print_subheader(title: str) -> None:
    print(f"\n[ {title} ]")
    print("-" * 65)


# =============================================================================
# SECTION 1 — RAW DATA
# =============================================================================

print_header("DESCRIPTIVE STATISTICS — VIOLY COMPOSITE SCORES")

print_subheader("Raw Composite Scores (from violy.csv)")
print(df.to_string(index=False))

# =============================================================================
# SECTION 2 — DESCRIPTIVE STATISTICS PER CONDITION
# =============================================================================

print_subheader("Descriptive Statistics per Condition")
print(f"  {'Statistic':<14}", end="")
for cond in conditions:
    print(f"  {cond:>10}", end="")
print()
print("  " + "-" * 60)

# Compute stats using Pandas Series methods
means = df[conditions].mean()
sds   = df[conditions].std()

stats_map = {
    'Mean'      : means,
    'SD'        : sds,
    'Median'    : df[conditions].median(),
    'Min'       : df[conditions].min(),
    'Max'       : df[conditions].max(),
    'Range'     : df[conditions].max() - df[conditions].min(),
}

for stat_name, values in stats_map.items():         # LOOP over stats
    print(f"  {stat_name:<14}", end="")
    for cond in conditions:                         # LOOP over conditions
        print(f"  {values[cond]:>10.2f}", end="")
    print()

# Print Mean ± SD row
print(f"  {'Mean ± SD':<14}", end="")
for cond in conditions:                             # LOOP — Mean ± SD per condition
    print(f"  {means[cond]:.2f}±{sds[cond]:.2f}".rjust(12), end="")
print()

# =============================================================================
# SECTION 3 — MEAN PAIRED DIFFERENCES
# All 10 pairwise combinations of the five conditions
# Mean difference = mean(condition_A - condition_B) across 10 participants
# =============================================================================

print_subheader("Mean Paired Differences  (Condition A − Condition B)")
print(f"  {'Pair':<26} {'Mean Diff':>10} {'Direction':<20}")
print("  " + "-" * 60)

mean_diff_records : list = []

for c1, c2 in combinations(conditions, 2):             # LOOP — all pairs
    diff        = df[c1] - df[c2]                      # Series subtraction
    mean_diff   = round(float(diff.mean()), 4)         # .mean() — Series method
    direction   = f'{c1} higher' if mean_diff > 0 else \
                  f'{c2} higher' if mean_diff < 0 else 'Equal'

    mean_diff_records.append({
        'Pair'      : f'{c1} vs {c2}',
        'Mean Diff' : mean_diff,
        'Direction' : direction
    })

    print(f"  {c1} vs {c2:<16} {mean_diff:>10.4f}   {direction}")

# =============================================================================
# SECTION 4 — MEDIAN PAIRED DIFFERENCES
# Each experimental condition compared against Standard only
# Median difference = median(Experimental − Standard) across 10 participants
# =============================================================================

print_subheader("Median Paired Differences  (Experimental Condition − Standard)")
print(f"  {'Pair':<28} {'Median Diff':>12} {'Direction':<25}")
print("  " + "-" * 65)

# LIST — the four experimental conditions compared against Standard
experimental_conditions : list = ['Digital', 'Contrast', 'Layout', 'Color']

median_diff_records : list = []

for cond in experimental_conditions:                   # LOOP — each vs Standard
    diff        = df[cond] - df['Standard']            # Series subtraction
    median_diff = round(float(diff.median()), 4)       # .median() — Series method
    direction   = f'{cond} higher'    if median_diff > 0 else \
                  'Standard higher'   if median_diff < 0 else 'Equal'

    median_diff_records.append({
        'Pair'        : f'{cond} vs Standard',
        'Median Diff' : median_diff,
        'Direction'   : direction
    })

    print(f"  {cond} vs Standard{'':<10} {median_diff:>12.4f}   {direction}")

# =============================================================================
# SECTION 5 — COMBINED SUMMARY TABLE
# Mean diff, Median diff, SD of diff, and 95% CI side by side
# =============================================================================

print_subheader("Full Paired Difference Summary Table")
print(f"  {'Pair':<26} {'Mean Diff':>10} {'Median Diff':>12} {'SD Diff':>9} {'CI Lower':>10} {'CI Upper':>10} {'Direction'}")
print("  " + "-" * 95)

summary_records : list = []

for c1, c2 in combinations(conditions, 2):             # LOOP — all pairs
    diff        = df[c1] - df[c2]
    n           = len(diff)                            # int — number of participants
    mean_d      = round(float(diff.mean()),   4)
    median_d    = round(float(diff.median()), 4)
    sd_d        = round(float(diff.std()),    4)
    se          = sd_d / np.sqrt(n)                    # standard error
    t_crit      = float(__import__('scipy').stats.t.ppf(0.975, df=n - 1))
    ci_lower    = round(mean_d - t_crit * se, 4)
    ci_upper    = round(mean_d + t_crit * se, 4)
    direction   = f'{c1} higher' if mean_d > 0 else \
                  f'{c2} higher' if mean_d < 0 else 'Equal'

    summary_records.append({
        'Pair'        : f'{c1} vs {c2}',
        'Mean Diff'   : mean_d,
        'Median Diff' : median_d,
        'SD Diff'     : sd_d,
        'CI Lower 95%': ci_lower,
        'CI Upper 95%': ci_upper,
        'Direction'   : direction
    })

    print(f"  {c1} vs {c2:<16} {mean_d:>10.4f} {median_d:>12.4f} {sd_d:>9.4f} {ci_lower:>10.4f} {ci_upper:>10.4f}   {direction}")

# Build a DataFrame from the summary list
summary_df : pd.DataFrame = pd.DataFrame(summary_records)

# =============================================================================
# SECTION 6 — PER-PARTICIPANT DIFFERENCE SCORES
# Shows each participant's raw difference for every pair
# =============================================================================

print_subheader("Per-Participant Difference Scores (Condition A − Condition B)")
print(f"  {'Pair':<26}", end="")
for pid in df['Participant']:                          # LOOP — participant headers
    print(f"  {pid:>5}", end="")
print(f"  {'Mean':>7}  {'Median':>7}")
print("  " + "-" * 95)

for c1, c2 in combinations(conditions, 2):            # LOOP — all pairs
    diff = df[c1] - df[c2]
    print(f"  {c1} vs {c2:<16}", end="")
    for val in diff:                                   # LOOP — participant values
        print(f"  {val:>5.1f}", end="")
    print(f"  {diff.mean():>7.2f}  {diff.median():>7.2f}")

# =============================================================================
# SECTION 7 — CONDITION MEANS RANKED
# =============================================================================

print_subheader("Condition Means Ranked (highest to lowest)")
means_series = df[conditions].mean().sort_values(ascending=False)
rank = 1
for cond, mean_val in means_series.items():            # LOOP — .items() Series method
    print(f"  {rank}. {cond:<12}  Mean = {mean_val:.2f}")
    rank += 1

# =============================================================================
# SECTION 8 — FINAL SUMMARY
# =============================================================================

print_header("ANALYSIS COMPLETE")
print(f"  Participants : {len(df)}")
print(f"  Conditions   : {conditions}")
print(f"  Pairs tested : {len(summary_records)}")
print(f"\n  Largest mean difference  : {max(summary_records, key=lambda x: abs(x['Mean Diff']))['Pair']}"
      f"  ({max(summary_records, key=lambda x: abs(x['Mean Diff']))['Mean Diff']})")
print(f"  Smallest mean difference : {min(summary_records, key=lambda x: abs(x['Mean Diff']))['Pair']}"
      f"  ({min(summary_records, key=lambda x: abs(x['Mean Diff']))['Mean Diff']})")
print("=" * 65)

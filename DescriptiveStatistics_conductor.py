# =============================================================================
#  DescriptiveStatistics_conductor.py
#  Descriptive statistics and mean & median paired differences for
#  Conductor rubric data across 10 participants and 5 conditions.
#  Includes:
#    - Mean & SD per category (Rhythm, Pitch, Tempo) per condition
#    - Composite score statistics
#    - Median paired differences between each condition and Standard
#  Data source: Data/Conductor.csv
#
#  Python concepts: Variables, Loops, Printing, Lambda Functions,
#                   Libraries (SciPy & Pandas), Data Types, Lists,
#                   Functions, DataFrames, Methods
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import pandas as pd                   # DataFrame operations
import numpy as np                    # numerical computations
from scipy import stats               # SciPy — t critical value for CI
from itertools import combinations    # pairwise combinations

# =============================================================================
# VARIABLES & DATA TYPES
# =============================================================================

FILE_PATH  : str   = 'Data/Conductor.csv'   # str — input file
ALPHA      : float = 0.05                   # float — significance level

# LIST — five experimental conditions
conditions : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# LIST — four experimental conditions compared against Standard
experimental : list = ['Digital', 'Contrast', 'Layout', 'Color']

# LIST — three rubric categories
categories : list = ['Rhythm', 'Pitch', 'Tempo']

# LAMBDA — classify a composite rubric mean into a performance band
#   1.0–1.6 → Needs Improvement
#   1.7–2.3 → Meets Expectation
#   2.4–3.0 → Exceeds Expectation
classify = lambda score: (
    'Exceeds Expectation'  if score >= 2.4 else
    'Meets Expectation'    if score >= 1.7 else
    'Needs Improvement'
)

# LAMBDA — format Mean ± SD as a readable string
mean_sd_str = lambda mean, sd: f"{mean:.2f} ± {sd:.2f}"

# LAMBDA — coefficient of variation (SD / Mean × 100)
cv = lambda mean, sd: round((sd / mean) * 100, 2) if mean != 0 else None

# =============================================================================
# FUNCTIONS
# =============================================================================

def print_header(title: str) -> None:
    """Print a bold section header."""
    border = "=" * 65
    print(f"\n{border}")
    print(f"  {title}")
    print(border)


def print_subheader(title: str) -> None:
    """Print a lighter section divider."""
    print(f"\n[ {title} ]")
    print("-" * 65)


def load_data(filepath: str) -> pd.DataFrame:
    """Load Conductor CSV into a Pandas DataFrame."""
    return pd.read_csv(filepath)       # pd.read_csv() — Pandas method


def build_composite(df: pd.DataFrame, conditions: list) -> pd.DataFrame:
    """
    Compute composite rubric score per participant per condition.
    Composite = mean of Rhythm, Pitch, and Tempo scores.
    Returns a DataFrame indexed by Participant.
    """
    comp_data : dict = {}
    for cond in conditions:            # LOOP — conditions
        comp_data[cond] = list(
            ((df[f'Rhythm_{cond}'] + df[f'Pitch_{cond}'] + df[f'Tempo_{cond}']) / 3).round(2)
        )
    return pd.DataFrame(comp_data, index=df['Participant'])


def compute_category_stats(df         : pd.DataFrame,
                            conditions : list,
                            categories : list) -> pd.DataFrame:
    """
    Compute Mean and SD for each rubric category (Rhythm, Pitch, Tempo)
    across each of the five conditions.
    Returns a summary DataFrame with one row per category per condition.
    """
    records : list = []

    for cond in conditions:            # LOOP — conditions
        for cat in categories:         # LOOP — categories (Rhythm, Pitch, Tempo)
            col      = f'{cat}_{cond}'         # str — column name e.g. 'Rhythm_Standard'
            series   = df[col]                 # Pandas Series for this category+condition
            mean_val = round(float(series.mean()), 4)   # .mean() — Series method
            sd_val   = round(float(series.std()),  4)   # .std()  — Series method

            records.append({
                'Condition'  : cond,
                'Category'   : cat,
                'Mean'       : mean_val,
                'SD'         : sd_val,
                'Mean ± SD'  : mean_sd_str(mean_val, sd_val),   # lambda
                'Min'        : int(series.min()),                # .min() — Series method
                'Max'        : int(series.max()),                # .max() — Series method
            })

    return pd.DataFrame(records)       # DataFrame from list of dicts


def compute_descriptive(comp_df: pd.DataFrame, conditions: list) -> pd.DataFrame:
    """
    Compute descriptive statistics for composite scores per condition.
    Returns a summary DataFrame with Mean, SD, Median, Min, Max, Range, CV.
    """
    records : list = []
    for cond in conditions:            # LOOP — conditions
        series = comp_df[cond]         # Pandas Series for this condition
        mean_val = round(float(series.mean()),   4)
        sd_val   = round(float(series.std()),    4)
        med_val  = round(float(series.median()), 4)
        min_val  = round(float(series.min()),    4)
        max_val  = round(float(series.max()),    4)

        records.append({
            'Condition'  : cond,
            'Mean'       : mean_val,
            'SD'         : sd_val,
            'Mean ± SD'  : mean_sd_str(mean_val, sd_val),   # lambda
            'Median'     : med_val,
            'Min'        : min_val,
            'Max'        : max_val,
            'Range'      : round(max_val - min_val, 4),
            'CV (%)'     : cv(mean_val, sd_val),             # lambda
            'Performance': classify(mean_val)                # lambda
        })

    return pd.DataFrame(records)


def compute_vs_standard(comp_df     : pd.DataFrame,
                        experimental: list) -> pd.DataFrame:
    """
    Compute median paired difference for each experimental condition
    compared against Standard.
    Also includes Mean diff, SD diff, and 95% CI.
    Returns a summary DataFrame.
    """
    records : list = []
    n       : int  = len(comp_df)      # int — number of participants

    for cond in experimental:          # LOOP — experimental conditions
        diff     = comp_df[cond] - comp_df['Standard']   # Series subtraction
        mean_d   = round(float(diff.mean()),   4)         # .mean()
        median_d = round(float(diff.median()), 4)         # .median()
        sd_d     = round(float(diff.std()),    4)         # .std()
        se       = sd_d / np.sqrt(n)                      # standard error
        t_crit   = float(stats.t.ppf(0.975, df=n - 1))   # SciPy t critical value
        ci_lower = round(mean_d - t_crit * se, 4)
        ci_upper = round(mean_d + t_crit * se, 4)
        direction = (f'{cond} higher'  if median_d > 0 else
                     'Standard higher' if median_d < 0 else 'Equal')

        records.append({
            'Pair'         : f'{cond} vs Standard',
            'Mean Diff'    : mean_d,
            'Median Diff'  : median_d,
            'SD Diff'      : sd_d,
            'CI Lower 95%' : ci_lower,
            'CI Upper 95%' : ci_upper,
            'Direction'    : direction
        })

    return pd.DataFrame(records)


def compute_paired_differences(comp_df: pd.DataFrame,
                                conditions: list) -> pd.DataFrame:
    """
    Compute mean and median paired differences for all 10 condition pairs.
    Returns a summary DataFrame.
    """
    records : list = []
    n       : int  = len(comp_df)

    for c1, c2 in combinations(conditions, 2):   # LOOP — all pairs
        diff     = comp_df[c1] - comp_df[c2]
        mean_d   = round(float(diff.mean()),   4)
        median_d = round(float(diff.median()), 4)
        sd_d     = round(float(diff.std()),    4)
        se       = sd_d / np.sqrt(n)
        t_crit   = float(stats.t.ppf(0.975, df=n - 1))
        ci_lower = round(mean_d - t_crit * se, 4)
        ci_upper = round(mean_d + t_crit * se, 4)
        direction = (f'{c1} higher' if mean_d > 0 else
                     f'{c2} higher' if mean_d < 0 else 'Equal')

        records.append({
            'Pair'         : f'{c1} vs {c2}',
            'Mean Diff'    : mean_d,
            'Median Diff'  : median_d,
            'SD Diff'      : sd_d,
            'CI Lower 95%' : ci_lower,
            'CI Upper 95%' : ci_upper,
            'Direction'    : direction
        })

    return pd.DataFrame(records)


# =============================================================================
# MAIN
# =============================================================================

print_header("CONDUCTOR RUBRIC — DESCRIPTIVE STATISTICS")

# Step 1 — Load raw data
df      : pd.DataFrame = load_data(FILE_PATH)

# Step 2 — Build composite scores
comp_df : pd.DataFrame = build_composite(df, conditions)

# ── SECTION 1: Raw rubric scores ─────────────────────────────────────────────
print_subheader("Raw Rubric Scores (from Conductor.csv)")
print(df.to_string(index=False))

# ── SECTION 2: Composite score table ─────────────────────────────────────────
print_subheader("Composite Score Table  (Mean of Rhythm + Pitch + Tempo per cell)")
print(f"  {'Participant':<14}", end="")
for cond in conditions:                # LOOP — headers
    print(f"  {cond:>10}", end="")
print()
print("  " + "-" * 60)
for pid in comp_df.index:              # LOOP — .index DataFrame attribute
    print(f"  {pid:<14}", end="")
    for cond in conditions:            # LOOP — conditions
        print(f"  {comp_df.loc[pid, cond]:>10.2f}", end="")
    print()

# ── SECTION 3: Mean & SD per category per condition ──────────────────────────
print_subheader("Mean & SD per Rubric Category per Condition  (Rhythm, Pitch, Tempo)")
cat_stats_df : pd.DataFrame = compute_category_stats(df, conditions, categories)

# Print one block per condition
for cond in conditions:                # LOOP — conditions
    print(f"\n  {cond.upper()}")
    print(f"  {'Category':<12} {'Mean':>8} {'SD':>8} {'Mean ± SD':>14} {'Min':>6} {'Max':>6}")
    print("  " + "-" * 55)
    # Filter rows for this condition using .loc[]
    cond_rows = cat_stats_df.loc[cat_stats_df['Condition'] == cond]
    for _, row in cond_rows.iterrows():    # LOOP — .iterrows() DataFrame method
        print(f"  {row['Category']:<12} {row['Mean']:>8.4f} {row['SD']:>8.4f} "
              f"{row['Mean ± SD']:>14} {row['Min']:>6} {row['Max']:>6}")

# ── SECTION 4: Category stats across all conditions (pivot view) ─────────────
print_subheader("Mean ± SD Summary — All Categories × All Conditions")
print(f"  {'Category':<10} {'Condition':<12} {'Mean ± SD':>14}")
print("  " + "-" * 40)
for cat in categories:                 # LOOP — categories
    for cond in conditions:            # LOOP — conditions
        row = cat_stats_df.loc[
            (cat_stats_df['Category'] == cat) &
            (cat_stats_df['Condition'] == cond)
        ].iloc[0]                      # .iloc[0] — DataFrame indexer
        print(f"  {cat:<10} {cond:<12} {row['Mean ± SD']:>14}")
    print()

# ── SECTION 5: Composite descriptive statistics ───────────────────────────────
print_subheader("Composite Score Descriptive Statistics per Condition")
desc_df : pd.DataFrame = compute_descriptive(comp_df, conditions)
print(f"  {'Condition':<12} {'Mean':>8} {'SD':>8} {'Mean ± SD':>14} {'Median':>8} "
      f"{'Min':>6} {'Max':>6} {'Range':>7} {'CV (%)':>8}  {'Performance'}")
print("  " + "-" * 100)
for _, row in desc_df.iterrows():      # LOOP — .iterrows()
    print(f"  {row['Condition']:<12} {row['Mean']:>8.4f} {row['SD']:>8.4f} "
          f"{row['Mean ± SD']:>14} {row['Median']:>8.4f} "
          f"{row['Min']:>6} {row['Max']:>6} {row['Range']:>7} "
          f"{row['CV (%)']:>8}  {row['Performance']}")

# ── SECTION 6: Median paired differences — each condition vs Standard ─────────
print_subheader("Median Paired Differences  (Experimental Condition − Standard)")
print(f"  {'Pair':<26} {'Mean Diff':>10} {'Median Diff':>12} {'SD Diff':>9} "
      f"{'CI Lower':>10} {'CI Upper':>10}  {'Direction'}")
print("  " + "-" * 95)
vs_standard_df : pd.DataFrame = compute_vs_standard(comp_df, experimental)
for _, row in vs_standard_df.iterrows():   # LOOP — .iterrows()
    print(f"  {row['Pair']:<26} {row['Mean Diff']:>10.4f} {row['Median Diff']:>12.4f} "
          f"{row['SD Diff']:>9.4f} {row['CI Lower 95%']:>10.4f} "
          f"{row['CI Upper 95%']:>10.4f}  {row['Direction']}")

# ── SECTION 7: Median paired differences — per category vs Standard ───────────
print_subheader("Median Paired Differences per Category  (Experimental Condition − Standard)")
print(f"  {'Category':<10} {'Pair':<26} {'Median Diff':>12} {'Direction':<20}")
print("  " + "-" * 72)

for cat in categories:                 # LOOP — Rhythm, Pitch, Tempo
    print(f"  {cat}")                  # print category label as group header
    for cond in experimental:          # LOOP — Digital, Contrast, Layout, Color
        col_exp   = f'{cat}_{cond}'
        col_std   = f'{cat}_Standard'
        diff      = df[col_exp] - df[col_std]           # Series subtraction
        med_d     = round(float(diff.median()), 4)      # .median() — Series method
        direction = (f'{cond} higher'  if med_d > 0 else
                     'Standard higher' if med_d < 0 else 'Equal')
        print(f"  {'':10} {cond + ' vs Standard':<26} {med_d:>12.4f}   {direction}")
    print("  " + "-" * 72)

# ── SECTION 8: Full paired difference summary (all 10 pairs) ─────────────────
print_subheader("Full Paired Difference Summary Table  (all 10 pairs)")
print(f"  {'Pair':<26} {'Mean Diff':>10} {'Median Diff':>12} {'SD Diff':>9} "
      f"{'CI Lower':>10} {'CI Upper':>10}  {'Direction'}")
print("  " + "-" * 95)
all_pairs_df : pd.DataFrame = compute_paired_differences(comp_df, conditions)
for _, row in all_pairs_df.iterrows():     # LOOP — .iterrows()
    print(f"  {row['Pair']:<26} {row['Mean Diff']:>10.4f} {row['Median Diff']:>12.4f} "
          f"{row['SD Diff']:>9.4f} {row['CI Lower 95%']:>10.4f} "
          f"{row['CI Upper 95%']:>10.4f}  {row['Direction']}")

# ── SECTION 9: Condition means ranked ────────────────────────────────────────
print_subheader("Condition Means Ranked  (highest to lowest)")
means_ranked = comp_df[conditions].mean().sort_values(ascending=False)
rank : int = 1
for cond, mean_val in means_ranked.items():   # LOOP — .items() Series method
    print(f"  {rank}. {cond:<12}  Mean = {mean_val:.4f}  →  {classify(mean_val)}")
    rank += 1

# ── SECTION 10: Final summary ─────────────────────────────────────────────────
print_header("ANALYSIS COMPLETE")
print(f"  File         : {FILE_PATH}")
print(f"  Participants : {len(comp_df)}")
print(f"  Conditions   : {conditions}")
print(f"  Categories   : {categories}")
print(f"  Pairs tested : {len(all_pairs_df)}")
largest  = all_pairs_df.loc[all_pairs_df['Mean Diff'].abs().idxmax()]
smallest = all_pairs_df.loc[all_pairs_df['Mean Diff'].abs().idxmin()]
print(f"\n  Largest mean difference  : {largest['Pair']}  ({largest['Mean Diff']})")
print(f"  Smallest mean difference : {smallest['Pair']}  ({smallest['Mean Diff']})")
print("=" * 65)

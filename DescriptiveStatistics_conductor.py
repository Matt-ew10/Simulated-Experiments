# =============================================================================
#  DescriptiveStatistics_conductor.py
#  Descriptive statistics and paired differences for the Conductor rubric
#  data across 10 participants and 5 conditions.
#  Each rubric category (Rhythm, Pitch, Tempo) is analysed separately.
#  Includes:
#    - Mean, SD, and median per category per condition
#    - Mean and median paired differences between each condition and Standard
#  Data source: Data/Conductor.csv
#
#  Python concepts: Variables, Loops, Printing, Lambda Functions,
#                   Libraries (Pandas), Data Types, Lists,
#                   Functions, DataFrames, Methods
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import pandas as pd                   # DataFrame operations

# =============================================================================
# VARIABLES & DATA TYPES
# =============================================================================

FILE_PATH  : str   = 'Data/Conductor.csv'   # str — input file

# LIST — five experimental conditions
conditions : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# LIST — four experimental conditions compared against Standard
experimental : list = ['Digital', 'Contrast', 'Layout', 'Color']

# LIST — three rubric categories
categories : list = ['Rhythm', 'Pitch', 'Tempo']

# LAMBDA — format Mean ± SD as a readable string
mean_sd_str = lambda mean, sd: f"{mean:.2f} ± {sd:.2f}"

# LAMBDA — direction label from a paired difference (experimental − Standard)
direction_label = lambda d, cond: (f'{cond} higher'  if d > 0 else
                                   'Standard higher' if d < 0 else 'Equal')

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


def compute_category_stats(df         : pd.DataFrame,
                            conditions : list,
                            categories : list) -> pd.DataFrame:
    """
    Compute Mean, SD, and Median for each rubric category
    (Rhythm, Pitch, Tempo) across each of the five conditions.
    Returns a summary DataFrame with one row per category per condition.
    """
    records : list = []

    for cat in categories:             # LOOP — categories (Rhythm, Pitch, Tempo)
        for cond in conditions:        # LOOP — conditions
            series   = df[f'{cat}_{cond}']             # Series for this category+condition
            mean_val = round(float(series.mean()),   4)   # .mean()   — Series method
            sd_val   = round(float(series.std()),    4)   # .std()    — Series method
            med_val  = round(float(series.median()), 4)   # .median() — Series method

            records.append({
                'Category'  : cat,
                'Condition' : cond,
                'Mean'      : mean_val,
                'SD'        : sd_val,
                'Mean ± SD' : mean_sd_str(mean_val, sd_val),   # lambda
                'Median'    : med_val,
                'Min'       : int(series.min()),                # .min() — Series method
                'Max'       : int(series.max()),                # .max() — Series method
            })

    return pd.DataFrame(records)       # DataFrame from list of dicts


def compute_vs_standard(df          : pd.DataFrame,
                        experimental: list,
                        categories  : list) -> pd.DataFrame:
    """
    For each rubric category, compute the mean and median paired difference
    between each experimental condition and Standard
    (difference = experimental − Standard, per participant).
    Returns a summary DataFrame.
    """
    records : list = []

    for cat in categories:             # LOOP — Rhythm, Pitch, Tempo
        for cond in experimental:      # LOOP — Digital, Contrast, Layout, Color
            diff     = df[f'{cat}_{cond}'] - df[f'{cat}_Standard']   # Series subtraction
            mean_d   = round(float(diff.mean()),   4)                # .mean()
            median_d = round(float(diff.median()), 4)                # .median()

            records.append({
                'Category'    : cat,
                'Pair'        : f'{cond} vs Standard',
                'Mean Diff'   : mean_d,
                'Median Diff' : median_d,
                'Direction'   : direction_label(median_d, cond)      # lambda (by median)
            })

    return pd.DataFrame(records)


# =============================================================================
# MAIN
# =============================================================================

print_header("CONDUCTOR RUBRIC — DESCRIPTIVE STATISTICS")

# Step 1 — Load raw data
df : pd.DataFrame = load_data(FILE_PATH)

# ── SECTION 1: Raw rubric scores ─────────────────────────────────────────────
print_subheader("Raw Rubric Scores (from Conductor.csv)")
print(df.to_string(index=False))

# ── SECTION 2: Mean, SD, and median per category per condition ───────────────
cat_stats_df : pd.DataFrame = compute_category_stats(df, conditions, categories)

print_subheader("Mean, SD, and Median per Rubric Category per Condition")
for cat in categories:                 # LOOP — categories
    print(f"\n  {cat.upper()}")
    print(f"  {'Condition':<12} {'Mean':>8} {'SD':>8} {'Mean ± SD':>14} "
          f"{'Median':>8} {'Min':>5} {'Max':>5}")
    print("  " + "-" * 62)
    cat_rows = cat_stats_df.loc[cat_stats_df['Category'] == cat]   # .loc[] filter
    for _, row in cat_rows.iterrows():     # LOOP — .iterrows() DataFrame method
        print(f"  {row['Condition']:<12} {row['Mean']:>8.4f} {row['SD']:>8.4f} "
              f"{row['Mean ± SD']:>14} {row['Median']:>8.2f} "
              f"{row['Min']:>5} {row['Max']:>5}")

# ── SECTION 3: Mean ± SD summary (all categories × all conditions) ───────────
print_subheader("Mean ± SD Summary — Categories × Conditions")
print(f"  {'Category':<10}" + "".join(f"{c:>14}" for c in conditions))
print("  " + "-" * 80)
for cat in categories:                 # LOOP — categories
    cells = cat_stats_df.loc[cat_stats_df['Category'] == cat, 'Mean ± SD']
    print(f"  {cat:<10}" + "".join(f"{v:>14}" for v in cells))

# ── SECTION 4: Paired differences — each condition vs Standard ───────────────
vs_standard_df : pd.DataFrame = compute_vs_standard(df, experimental, categories)

print_subheader("Mean & Median Paired Differences per Category  (Experimental − Standard)")
print(f"  {'Category':<10} {'Pair':<24} {'Mean Diff':>10} {'Median Diff':>12}  {'Direction'}")
print("  " + "-" * 78)
for cat in categories:                 # LOOP — categories
    cat_rows = vs_standard_df.loc[vs_standard_df['Category'] == cat]
    for _, row in cat_rows.iterrows():     # LOOP — .iterrows()
        print(f"  {row['Category']:<10} {row['Pair']:<24} {row['Mean Diff']:>10.4f} "
              f"{row['Median Diff']:>12.4f}  {row['Direction']}")
    print("  " + "-" * 78)

# ── SECTION 5: Final summary ─────────────────────────────────────────────────
print_header("ANALYSIS COMPLETE")
print(f"  File         : {FILE_PATH}")
print(f"  Participants : {len(df)}")
print(f"  Conditions   : {conditions}")
print(f"  Categories   : {categories}")
print("=" * 65)

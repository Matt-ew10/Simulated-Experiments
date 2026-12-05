# =============================================================================
#  Friedman Test Project for Rubric.py
#  Runs the Friedman Test on Conductor.csv data for:
#    1. Each individual rubric category (Rhythm, Pitch, Tempo)
#    2. Composite score (mean of all three categories)
#  After the Friedman tests, applies Holm correction across the
#  four p-values to control family-wise error rate.
#  Wilcoxon post-hoc tests run only for categories that remain
#  significant AFTER Holm correction.
#
#  Holm correction steps:
#    1. Sort p-values from smallest to largest
#    2. For rank k (1-indexed), adjusted threshold = alpha / (m - k + 1)
#       where m = total number of tests
#    3. Starting from the smallest p, compare each to its adjusted threshold
#       Stop as soon as a p-value is NOT significant — all remaining are also
#       considered not significant
#
#  Python concepts: Variables, Loops, Printing, Lambda Functions,
#                   Libraries (SciPy & Pandas), Data Types, Lists,
#                   Functions, DataFrames, Methods
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import pandas as pd                          # DataFrame and CSV loading
from scipy.stats import friedmanchisquare    # SciPy — Friedman Test
from statsmodels.stats.multitest import multipletests  # Holm correction

# =============================================================================
# VARIABLES & DATA TYPES
# =============================================================================

FILE_PATH  : str   = 'Data/Conductor.csv'   # str  — input file
ALPHA      : float = 0.05                   # float — family-wise significance threshold

# LIST — five experimental conditions
conditions : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# LIST — three rubric categories
categories : list = ['Rhythm', 'Pitch', 'Tempo']

# LAMBDA — flag whether a p-value is significant
is_significant = lambda p: p < ALPHA

# LAMBDA — verdict string from p-value
verdict = lambda p: 'YES — p < 0.05' if p < ALPHA else 'NO — p >= 0.05'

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
    return pd.read_csv(filepath)             # pd.read_csv() — Pandas method


def build_category_df(df         : pd.DataFrame,
                      category   : str,
                      conditions : list) -> pd.DataFrame:
    """
    Extract scores for one rubric category across all five conditions.
    Returns a DataFrame indexed by Participant with one column per condition.
    e.g. category='Rhythm' extracts Rhythm_Standard, Rhythm_Digital, ...
    """
    cat_data : dict = {}
    for cond in conditions:                  # LOOP — conditions
        col          = f'{category}_{cond}'  # str — e.g. 'Rhythm_Standard'
        cat_data[cond] = list(df[col])       # list — scores for this column
    return pd.DataFrame(cat_data, index=df['Participant'])


def build_composite_df(df         : pd.DataFrame,
                       conditions : list) -> pd.DataFrame:
    """
    Compute composite rubric score per participant per condition.
    Composite = mean of Rhythm + Pitch + Tempo scores, rounded to 2dp.
    Returns a DataFrame indexed by Participant.
    """
    comp_data : dict = {}
    for cond in conditions:                  # LOOP — conditions
        comp_data[cond] = list(
            ((df[f'Rhythm_{cond}'] +
              df[f'Pitch_{cond}']  +
              df[f'Tempo_{cond}']) / 3).round(2)
        )
    return pd.DataFrame(comp_data, index=df['Participant'])


def run_friedman(data_df    : pd.DataFrame,
                 conditions : list) -> tuple:
    """
    Run the Friedman Test across all five conditions.
    Returns (chi2_statistic, p_value) as a tuple.
    """
    chi2, p = friedmanchisquare(             # SciPy — unpacks each condition
        *[data_df[c] for c in conditions]
    )
    return (round(float(chi2), 4), round(float(p), 4))   # tuple


def print_score_table(data_df    : pd.DataFrame,
                      conditions : list,
                      title      : str) -> None:
    """Print a participant × condition score table."""
    print_subheader(title)
    print(f"  {'Participant':<14}", end="")
    for cond in conditions:                  # LOOP — column headers
        print(f"  {cond:>10}", end="")
    print()
    print("  " + "-" * 65)
    for pid in data_df.index:                # LOOP — .index DataFrame attribute
        print(f"  {pid:<14}", end="")
        for cond in conditions:              # LOOP — conditions
            print(f"  {data_df.loc[pid, cond]:>10.2f}", end="")  # .loc[] indexer
        print()


def run_friedman_analysis(data_df    : pd.DataFrame,
                          conditions : list,
                          label      : str) -> tuple:
    """
    Run and print the full Friedman Test result for one dataset.
    Returns (chi2, p_val) tuple.
    """
    print_subheader(f"Friedman Test — {label}")
    chi2, p_val = run_friedman(data_df, conditions)   # returns tuple

    print(f"  Chi-square statistic : {chi2}")
    print(f"  P-value              : {p_val}")
    print(f"  Alpha                : {ALPHA}")
    print(f"  Significant (p<0.05) : {verdict(p_val)}")   # lambda

    return chi2, p_val


def apply_holm_correction(friedman_results : list,
                          alpha            : float) -> list:
    """
    Apply Holm-Bonferroni correction across all Friedman p-values.

    Steps:
      1. Extract raw p-values from the results list
      2. Use statsmodels multipletests() with method='holm'
      3. Attach corrected p-values and adjusted significance back
         to each result dict

    Returns the same list with added keys:
        'p_adj'    — Holm-corrected p-value
        'sig_holm' — bool — significant after Holm correction
    """
    # Extract raw p-values into a list (preserving order)
    raw_p : list = [r['p_val'] for r in friedman_results]   # list comprehension

    # multipletests returns: (reject array, p_adj array, alphacSidak, alphacBonf)
    # method='holm' applies Holm-Bonferroni step-down correction
    reject, p_adj, _, _ = multipletests(raw_p, alpha=alpha, method='holm')

    for i, r in enumerate(friedman_results):                 # LOOP
        r['p_adj']    = round(float(p_adj[i]), 4)            # float — corrected p
        r['sig_holm'] = bool(reject[i])                      # bool

    return friedman_results


# =============================================================================
# MAIN
# =============================================================================

print_header("CONDUCTOR RUBRIC — FRIEDMAN TEST ANALYSIS")

# Step 1 — Load raw data
df : pd.DataFrame = load_data(FILE_PATH)

# Step 2 — Print raw data
print_subheader("Raw Rubric Scores (from Conductor.csv)")
print(df.to_string(index=False))             # .to_string() — DataFrame method

# Step 3 — Build DataFrames for each category and composite
rhythm_df    : pd.DataFrame = build_category_df(df, 'Rhythm', conditions)
pitch_df     : pd.DataFrame = build_category_df(df, 'Pitch',  conditions)
tempo_df     : pd.DataFrame = build_category_df(df, 'Tempo',  conditions)
comp_df      : pd.DataFrame = build_composite_df(df, conditions)

# Print each score table
print_score_table(rhythm_df, conditions, "Rhythm Accuracy Scores")
print_score_table(pitch_df,  conditions, "Pitch Accuracy Scores")
print_score_table(tempo_df,  conditions, "Tempo Stability Scores")
print_score_table(comp_df,   conditions, "Composite Scores  (Mean of Rhythm + Pitch + Tempo)")

# =============================================================================
# Step 4 — Run Friedman Test for each category and composite
# =============================================================================

print_header("FRIEDMAN TEST RESULTS — ALL CATEGORIES")

# Store results in a list of dicts for the summary
friedman_results : list = []

# dict — maps label to DataFrame for clean looping
test_sets : dict = {
    'Rhythm Accuracy'   : rhythm_df,
    'Pitch Accuracy'    : pitch_df,
    'Tempo Stability'   : tempo_df,
    'Composite Score'   : comp_df
}

# LOOP — run Friedman Test for each category
for label, data_df in test_sets.items():
    chi2, p_val = run_friedman_analysis(data_df, conditions, label)
    friedman_results.append({
        'label' : label,
        'chi2'  : chi2,
        'p_val' : p_val,
        'sig'   : is_significant(p_val)   # bool — lambda
    })

# =============================================================================
# Step 5 — Friedman Test raw summary
# =============================================================================

print_subheader("Friedman Test Raw Results (before Holm correction)")
print(f"  {'Category':<22} {'Chi-square':>12} {'p-value':>10} {'Significant?':>14}")
print("  " + "-" * 62)
for r in friedman_results:                           # LOOP — print summary rows
    print(f"  {r['label']:<22} {r['chi2']:>12.4f} "
          f"{r['p_val']:>10.4f} {'Yes *' if r['sig'] else 'No':>14}")

# =============================================================================
# Step 6 — Apply Holm correction across the four Friedman p-values
# =============================================================================

print_subheader("Holm-Bonferroni Correction (applied across 4 Friedman p-values)")
print("  Procedure: sort p-values smallest to largest, compare each to")
print(f"  alpha / (m - k + 1) where m = {len(friedman_results)} tests.")
print(f"  Stop at first non-significant result — all remaining are NS.\n")

# Apply correction — attaches 'p_adj' and 'sig_holm' to each dict
friedman_results = apply_holm_correction(friedman_results, ALPHA)

print(f"  {'Category':<22} {'Raw p':>10} {'Holm p':>10} {'Sig. after Holm?':>18}")
print("  " + "-" * 65)
for r in friedman_results:                           # LOOP — corrected results
    holm_verdict = 'Yes *' if r['sig_holm'] else 'No'
    print(f"  {r['label']:<22} {r['p_val']:>10.4f} "
          f"{r['p_adj']:>10.4f} {holm_verdict:>18}")

# =============================================================================
# Step 7 — Decision gate: Wilcoxon only for categories significant after Holm
# =============================================================================

# List of categories that survive Holm correction
sig_categories : list = [r['label'] for r in friedman_results if r['sig_holm']]

if sig_categories:
    print(f"\n  → Categories significant after Holm correction:")
    for cat in sig_categories:                       # LOOP
        print(f"      • {cat}")
    print(f"\n    Proceeding to pairwise Wilcoxon post-hoc tests...\n")
    exec(open('Wilcoxon_Test_conductor.py').read())

else:
    print(f"\n  → No categories remain significant after Holm correction.")
    print(f"    Pairwise Wilcoxon post-hoc tests are not warranted.")

print_header("ANALYSIS COMPLETE")

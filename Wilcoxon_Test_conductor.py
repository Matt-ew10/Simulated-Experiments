# =============================================================================
#  Wilcoxon_Test_conductor.py
#  Pairwise Wilcoxon Signed-Rank Tests — Post-hoc follow-up to the
#  Friedman Test on Conductor rubric data.
#  Runs automatically from Friedman Test Project for Rubric.py when
#  p < 0.05, or can be run standalone.
#  Tests are run separately for each significant category and composite.
#
#  Python concepts: Variables, Loops, Printing, Lambda Functions,
#                   Libraries (SciPy & Pandas), Data Types, Lists,
#                   Functions, DataFrames, Methods
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
from scipy.stats import wilcoxon      # SciPy — Wilcoxon Signed-Rank Test
from itertools import combinations    # pairwise combinations
import pandas as pd                   # DataFrame operations

# =============================================================================
# VARIABLES & DATA TYPES
# =============================================================================

ALPHA      : float = 0.05             # float — significance threshold
conditions : list  = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# LAMBDA — flag significance
is_significant = lambda p: p < ALPHA

# LAMBDA — verdict string
sig_label = lambda p: 'Yes *' if p < ALPHA else 'No'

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


def build_category_df(df         : pd.DataFrame,
                      category   : str,
                      conditions : list) -> pd.DataFrame:
    """
    Extract scores for one rubric category across all five conditions.
    Returns a DataFrame indexed by Participant.
    """
    cat_data : dict = {}
    for cond in conditions:            # LOOP — conditions
        cat_data[cond] = list(df[f'{category}_{cond}'])
    return pd.DataFrame(cat_data, index=df['Participant'])


def build_composite_df(df         : pd.DataFrame,
                       conditions : list) -> pd.DataFrame:
    """
    Compute composite score = mean of Rhythm + Pitch + Tempo per cell.
    Returns a DataFrame indexed by Participant.
    """
    comp_data : dict = {}
    for cond in conditions:            # LOOP — conditions
        comp_data[cond] = list(
            ((df[f'Rhythm_{cond}'] +
              df[f'Pitch_{cond}']  +
              df[f'Tempo_{cond}']) / 3).round(2)
        )
    return pd.DataFrame(comp_data, index=df['Participant'])


def run_wilcoxon_tests(data_df    : pd.DataFrame,
                       conditions : list) -> list:
    """
    Run all pairwise Wilcoxon Signed-Rank Tests for one dataset.
    Returns a list of result dicts.
    """
    results : list = []

    for c1, c2 in combinations(conditions, 2):        # LOOP — all pairs
        stat, p = wilcoxon(data_df[c1], data_df[c2])  # SciPy Wilcoxon test
        results.append({                               # list .append() method
            'pair'      : f'{c1} vs {c2}',
            'statistic' : round(float(stat), 4),
            'p_value'   : round(float(p),    4),
            'sig'       : sig_label(p)                 # lambda
        })

    return results                                     # list of dicts


def print_wilcoxon_results(results    : list,
                           label      : str) -> list:
    """
    Print a formatted Wilcoxon results table for one category.
    Returns a list of significant pair names.
    """
    print_subheader(f"Wilcoxon Post-hoc — {label}")
    print(f"  {'Pair':<26} {'Statistic':>10} {'p-value':>10} {'Significant?':>14}")
    print("  " + "-" * 65)

    sig_pairs : list = []

    for r in results:                  # LOOP — print each result row
        print(f"  {r['pair']:<26} {r['statistic']:>10.4f} "
              f"{r['p_value']:>10.4f} {r['sig']:>14}")
        if r['sig'] == 'Yes *':
            sig_pairs.append(r['pair'])   # list .append() method

    print("  " + "-" * 65)
    print(f"\n  Significant pairs : {len(sig_pairs)} out of {len(results)}")

    if sig_pairs:
        print("  Significantly different pairs:")
        for pair in sig_pairs:         # LOOP — significant pairs
            print(f"    • {pair}")

    return sig_pairs


# =============================================================================
# MAIN
# =============================================================================

# If called from Friedman Test Project for Rubric.py via exec(),
# rhythm_df, pitch_df, tempo_df, comp_df, and sig_categories
# are already in scope. If run standalone, build them fresh.
try:
    comp_df
    rhythm_df
    pitch_df
    tempo_df
    sig_categories
except NameError:
    _df          = load_data('Data/Conductor.csv')
    rhythm_df    = build_category_df(_df, 'Rhythm', conditions)
    pitch_df     = build_category_df(_df, 'Pitch',  conditions)
    tempo_df     = build_category_df(_df, 'Tempo',  conditions)
    comp_df      = build_composite_df(_df, conditions)
    # Run Wilcoxon for all categories when standalone
    sig_categories : list = ['Rhythm Accuracy', 'Pitch Accuracy',
                              'Tempo Stability', 'Composite Score']

print_header("CONDUCTOR RUBRIC — PAIRWISE WILCOXON SIGNED-RANK TESTS")

# Map label to its DataFrame
data_map : dict = {
    'Rhythm Accuracy' : rhythm_df,
    'Pitch Accuracy'  : pitch_df,
    'Tempo Stability' : tempo_df,
    'Composite Score' : comp_df
}

# Overall significant pairs collector
all_sig : dict = {}

# LOOP — run Wilcoxon only for categories flagged significant by Friedman
for label in sig_categories:           # LOOP — significant categories
    if label in data_map:
        results   = run_wilcoxon_tests(data_map[label], conditions)
        sig_pairs = print_wilcoxon_results(results, label)
        all_sig[label] = sig_pairs

# =============================================================================
# Overall summary across all tested categories
# =============================================================================

print_subheader("Overall Wilcoxon Summary")
print(f"  {'Category':<22} {'Sig. Pairs'}")
print("  " + "-" * 55)

for label, pairs in all_sig.items():   # LOOP — .items() dict method
    pair_str = ', '.join(pairs) if pairs else 'None'
    print(f"  {label:<22}  {pair_str}")

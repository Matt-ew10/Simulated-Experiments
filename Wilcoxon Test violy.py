# =============================================================================
#  Wilcoxon Test.py
#  Pairwise Wilcoxon Signed-Rank Tests — Post-hoc follow-up to Friedman Test.
#  Uses composite score data passed from Friedman Test Project.py.
#  Only runs when the Friedman Test is significant (p < 0.05).
# =============================================================================

from scipy.stats import wilcoxon
from itertools import combinations

# ── Data ──────────────────────────────────────────────────────────────────────
# If run standalone, load from violy.csv directly.
# If called from Friedman Test Project.py via exec(), the lists
# (standard, digital, contrast, layout, color) are already in scope.

try:
    standard
except NameError:
    import pandas as pd
    df       = pd.read_csv('Data/violy.csv')
    standard = list(df['Standard'])
    digital  = list(df['Digital'])
    contrast = list(df['Contrast'])
    layout   = list(df['Layout'])
    color    = list(df['Color'])

ALPHA = 0.05

# ── Condition dictionary ──────────────────────────────────────────────────────
conditions = {
    'Standard' : standard,
    'Digital'  : digital,
    'Contrast' : contrast,
    'Layout'   : layout,
    'Color'    : color
}

condition_names = list(conditions.keys())

# ── Run all pairwise Wilcoxon tests ───────────────────────────────────────────
print("=" * 65)
print("  PAIRWISE WILCOXON SIGNED-RANK TESTS (Post-hoc)")
print("=" * 65)
print(f"  {'Pair':<26} {'Statistic':>10} {'p-value':>10} {'Significant?':>14}")
print("-" * 65)

results      = []
sig_pairs    = []

for c1, c2 in combinations(condition_names, 2):
    stat, p = wilcoxon(conditions[c1], conditions[c2])
    sig      = 'Yes *' if p < ALPHA else 'No'
    results.append({'pair': f'{c1} vs {c2}', 'stat': stat, 'p': p, 'sig': sig})
    if p < ALPHA:
        sig_pairs.append(f'{c1} vs {c2}')
    print(f"  {c1} vs {c2:<16} {stat:>10.4f} {p:>10.4f} {sig:>14}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("-" * 65)
print(f"\n  Total pairs tested   : {len(results)}")
print(f"  Significant pairs    : {len(sig_pairs)}")

if sig_pairs:
    print("\n  Pairs with significant differences:")
    for pair in sig_pairs:
        print(f"    • {pair}")
else:
    print("\n  No individual pairs reached significance after Wilcoxon test.")

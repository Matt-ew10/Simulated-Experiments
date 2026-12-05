# =============================================================================
#  Friedman Test Project.py
#  Analyzes composite scores from violy.csv using the Friedman Test.
#  If p < 0.05, automatically runs pairwise Wilcoxon Signed-Rank Tests
#  by executing Wilcoxon Test.py with the same data.
# =============================================================================

import pandas as pd
from scipy.stats import friedmanchisquare

# ── Load composite scores from violy.csv ──────────────────────────────────────
df = pd.read_csv('Data/violy.csv')

# ── Extract each condition as a list ─────────────────────────────────────────
standard = list(df['Standard'])
digital  = list(df['Digital'])
contrast = list(df['Contrast'])
layout   = list(df['Layout'])
color    = list(df['Color'])

ALPHA = 0.05

# ── Print the loaded data ─────────────────────────────────────────────────────
print("=" * 55)
print("  COMPOSITE SCORES LOADED FROM violy.csv")
print("=" * 55)
print(f"  {'Participant':<14} {'Standard':>9} {'Digital':>9} {'Contrast':>9} {'Layout':>9} {'Color':>9}")
print("-" * 55)
for i, pid in enumerate(df['Participant']):
    print(f"  {pid:<14} {standard[i]:>9} {digital[i]:>9} {contrast[i]:>9} {layout[i]:>9} {color[i]:>9}")

# ── Run Friedman Test ─────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  FRIEDMAN TEST — Non-parametric Repeated Measures")
print("=" * 55)

result = friedmanchisquare(standard, digital, contrast, layout, color)

print(f"  Friedman statistic : {result.statistic:.4f}")
print(f"  P-value            : {result.pvalue:.4f}")
print(f"  Alpha              : {ALPHA}")
print(f"  Significant?       : {'YES — p < 0.05' if result.pvalue < ALPHA else 'NO — p >= 0.05'}")

# ── Decision gate: run Wilcoxon Test.py if significant ───────────────────────
if result.pvalue < ALPHA:
    print(f"\n  → p = {result.pvalue:.4f} < {ALPHA}.")
    print(f"    At least one condition differs significantly.")
    print(f"    Proceeding to pairwise Wilcoxon Signed-Rank Tests...\n")

    # Pass the data into Wilcoxon Test.py via exec() so it uses the
    # same in-memory lists already loaded from violy.csv
    exec(open('Wilcoxon Test.py').read())

else:
    print(f"\n  → p = {result.pvalue:.4f} >= {ALPHA}.")
    print(f"    No significant overall difference found.")
    print(f"    Pairwise Wilcoxon post-hoc tests are not warranted.")

print("\n" + "=" * 55)
print("  ANALYSIS COMPLETE")
print("=" * 55)

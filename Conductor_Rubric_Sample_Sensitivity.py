# =============================================================================
#  Conductor_Rubric_Sample_Sensitivity.py
#  Sample Size Sensitivity Analysis — Conductor Rubric Model
#
#  Purpose:
#    Determine how statistical power changes as sample size increases
#    for each of the three rubric categories: Rhythm, Pitch, and Tempo.
#    Uses the same parameters as monte_carlo_analysis_conductor.py.
#    Holm correction is applied across the three category p-values per run.
#    Reports the smallest sample size that achieves at least 80% power
#    across ALL nonzero adaptation effects for each category and noise SD.
#
#  Experiment context (mirrors Conductor_simulated experiment (Kiro).py):
#    - Beginners  (baseline 70–80), Intermediates (baseline 81–95)
#    - 5 conditions: Standard, Digital, Contrast, Layout, Color
#    - 3 rubric categories: Rhythm, Pitch, Tempo (scored 1–3)
#    - Baselines mapped: rubric_base = 1 + (baseline / 100) * 2
#    - Noise drawn from Normal(0, noise_sd), clamped to [1, 3]
#    - Standard unchanged; adaptation applied to all other conditions
#
#  Parameters:
#    - Sample sizes      : 10, 20, 30, 40, 50
#    - Adaptation effects: 0.0, 0.1, 0.2, 0.3, 0.4, 0.5  (rubric points)
#    - Noise SDs         : 0.3, 0.6, 0.9, 1.2  (rubric points)
#    - Simulation runs   : 1,000 per combination
#    - Holm correction   : applied across Rhythm, Pitch, Tempo per run
#    - Power threshold   : 80%
#
#  Output:
#    - Terminal: power tables per category per noise SD + 80% report
#    - Data/conductor_rubric_sample_sensitivity.csv
#    - Data/conductor_rubric_sample_sensitivity_plot.png
#
#  NOTE: Does NOT modify any existing datasets or analysis files.
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# STEP 1 — CONFIGURATION
# =============================================================================

SEED       : int   = 42      # fixed seed — same as Conductor Monte Carlo
N_RUNS     : int   = 1000    # runs per combination (±1.5% margin)
ALPHA      : float = 0.05    # significance threshold
POWER_GOAL : float = 80.0    # minimum acceptable power (%)

# Sample sizes to test
sample_sizes       : list = [10, 20, 30, 40, 50]

# Same parameters as monte_carlo_analysis_conductor.py
adaptation_effects : list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # rubric points
noise_sds          : list = [0.3, 0.6, 0.9, 1.2]             # rubric points

# Rubric score boundaries
RUBRIC_MIN : float = 1.0
RUBRIC_MAX : float = 3.0

# Proficiency ranges
BEGINNER_RANGE     : tuple = (70, 80)
INTERMEDIATE_RANGE : tuple = (81, 95)

# Conditions
conditions         : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']
adapted_conditions : list = ['Digital', 'Contrast', 'Layout', 'Color']

# Rubric categories — labeled clearly for printing
categories : list = ['Rhythm', 'Pitch', 'Tempo']

# Output paths
CSV_PATH  : str = 'Data/conductor_rubric_sample_sensitivity.csv'
PLOT_PATH : str = 'Data/conductor_rubric_sample_sensitivity_plot.png'

# =============================================================================
# STEP 2 — LAMBDA FUNCTIONS
# =============================================================================

# Map 0–100 proficiency → 1–3 rubric base
map_to_rubric = lambda score: 1.0 + (score / 100.0) * 2.0

# Clamp to [1, 3]
clamp_rubric = lambda x: round(float(np.clip(x, RUBRIC_MIN, RUBRIC_MAX)), 2)

# Rejection rate from boolean flags
rejection_rate = lambda flags: round(sum(flags) / len(flags) * 100, 2)

# =============================================================================
# STEP 3 — FUNCTIONS
# =============================================================================

def assign_baselines(rng            : np.random.Generator,
                     n              : int,
                     beginner_range : tuple,
                     inter_range    : tuple) -> list:
    """
    Assign one baseline proficiency per participant.
    First half = Beginners (70–80), second half = Intermediates (81–95).
    For N > 10, groups scale proportionally (always half/half).
    """
    baselines : list = []
    for i in range(n):                                 # LOOP — participants
        low, high = beginner_range if i < n // 2 else inter_range
        baselines.append(int(rng.integers(low, high + 1)))
    return baselines


def generate_rubric_scores(baseline   : int,
                            noise_sd  : float,
                            adaptation: float,
                            rng       : np.random.Generator) -> dict:
    """
    Generate Rhythm, Pitch, and Tempo scores for one participant
    in one condition.
    Each = clamp(rubric_base + Normal(0, noise_sd) + adaptation)
    Returns dict: {'Rhythm': v, 'Pitch': v, 'Tempo': v}
    """
    base   = map_to_rubric(baseline)                   # lambda

    rhythm = clamp_rubric(base + rng.normal(0, noise_sd) + adaptation)
    pitch  = clamp_rubric(base + rng.normal(0, noise_sd) + adaptation)
    tempo  = clamp_rubric(base + rng.normal(0, noise_sd) + adaptation)

    return {'Rhythm': rhythm, 'Pitch': pitch, 'Tempo': tempo}


def run_one_simulation(baselines   : list,
                        conditions  : list,
                        adapted     : list,
                        adaptation  : float,
                        noise_sd    : float,
                        rng         : np.random.Generator) -> dict:
    """
    Run one simulation and return Holm-corrected significance
    for Rhythm, Pitch, and Tempo.

    Three Friedman tests are run (one per category).
    Holm correction is applied across the three p-values per run.

    Returns dict: {'Rhythm': bool, 'Pitch': bool, 'Tempo': bool}
    """
    scores : dict = {cat: {c: [] for c in conditions} for cat in categories}

    for baseline in baselines:                         # LOOP — participants
        for cond in conditions:                        # LOOP — conditions
            effect = adaptation if cond in adapted else 0.0
            vals   = generate_rubric_scores(baseline, noise_sd, effect, rng)
            for cat in categories:                     # LOOP — categories
                scores[cat][cond].append(vals[cat])

    # Run one Friedman Test per category
    raw_p : list = []
    for cat in categories:                             # LOOP — categories
        _, p = friedmanchisquare(*[scores[cat][c] for c in conditions])
        raw_p.append(float(p))

    # Apply Holm correction across the 3 category p-values
    reject, _, _, _ = multipletests(raw_p, alpha=ALPHA, method='holm')

    return {cat: bool(reject[i]) for i, cat in enumerate(categories)}


def run_monte_carlo(n_runs     : int,
                    n          : int,
                    adaptation : float,
                    noise_sd   : float,
                    rng        : np.random.Generator) -> dict:
    """
    Run n_runs simulations for one combination of sample size,
    adaptation effect, and noise SD.
    Returns Holm-corrected rejection rate per category.
    Returns dict: {'Rhythm': rate, 'Pitch': rate, 'Tempo': rate}
    """
    flags : dict = {cat: [] for cat in categories}

    for _ in range(n_runs):                            # LOOP — 1,000 runs
        baselines = assign_baselines(rng, n, BEGINNER_RANGE, INTERMEDIATE_RANGE)
        result    = run_one_simulation(
            baselines, conditions, adapted_conditions, adaptation, noise_sd, rng
        )
        for cat in categories:                         # LOOP — categories
            flags[cat].append(result[cat])

    return {cat: rejection_rate(flags[cat]) for cat in categories}

# =============================================================================
# STEP 4 — SET SEED ONCE
# =============================================================================

rng = np.random.default_rng(SEED)

# =============================================================================
# STEP 5 — RUN SAMPLE SENSITIVITY ANALYSIS
# Total: 5 sizes × 6 effects × 4 SDs = 120 combinations
# Each: 1,000 runs × 3 Friedman tests → 360,000 Friedman tests total
# =============================================================================

total = len(sample_sizes) * len(adaptation_effects) * len(noise_sds) * N_RUNS * 3
print("=" * 72)
print("  CONDUCTOR RUBRIC — SAMPLE SIZE SENSITIVITY ANALYSIS")
print("  Categories: Rhythm, Pitch, Tempo  (Holm correction applied)")
print("=" * 72)
print(f"  Seed          : {SEED}")
print(f"  Runs/combo    : {N_RUNS}")
print(f"  Sample sizes  : {sample_sizes}")
print(f"  Effects       : {adaptation_effects}  (rubric points)")
print(f"  Noise SDs     : {noise_sds}  (rubric points)")
print(f"  Power goal    : {POWER_GOAL}%")
print(f"  Total Friedman: {total:,}")
print("=" * 72)
print("\n  Running simulations...\n")

records : list = []

for n in sample_sizes:                                 # LOOP — sample sizes
    for sd in noise_sds:                               # LOOP — noise SDs
        for effect in adaptation_effects:              # LOOP — effects
            rates = run_monte_carlo(N_RUNS, n, effect, sd, rng)
            label = 'FP  ' if effect == 0.0 else 'Pwr '
            print(f"  N={n:>2}  SD={sd:.1f}  Eff={effect:.1f}  [{label}]  "
                  f"Rhythm={rates['Rhythm']:5.1f}%  "
                  f"Pitch={rates['Pitch']:5.1f}%  "
                  f"Tempo={rates['Tempo']:5.1f}%")

            for cat in categories:                     # LOOP — categories
                records.append({
                    'Category'          : cat,
                    'Sample_Size'       : n,
                    'Noise_SD'          : sd,
                    'Adaptation_Effect' : effect,
                    'Rejection_Rate_%'  : rates[cat]
                })

results_df : pd.DataFrame = pd.DataFrame(records)

# =============================================================================
# STEP 6 — PRINT POWER TABLES PER CATEGORY PER NOISE SD
# =============================================================================

for cat in categories:                                 # LOOP — categories
    cat_df = results_df[results_df['Category'] == cat]

    for sd in noise_sds:                               # LOOP — SDs
        sd_df = cat_df[cat_df['Noise_SD'] == sd]

        print(f"\n{'=' * 68}")
        print(f"  {cat.upper()} — Power Table  (Noise SD = {sd}, Holm-corrected)")
        print(f"  (* = meets {POWER_GOAL}% power goal)")
        print(f"{'=' * 68}")
        print(f"  {'Effect':>7}", end="")
        for n in sample_sizes:                         # LOOP — headers
            print(f"  {'N='+str(n):>8}", end="")
        print()
        print("  " + "-" * 55)

        for effect in adaptation_effects:              # LOOP — effects
            if effect == 0.0:
                continue
            print(f"  {effect:>7.1f}", end="")
            for n in sample_sizes:                     # LOOP — sample sizes
                val = sd_df.loc[
                    (sd_df['Adaptation_Effect'] == effect) &
                    (sd_df['Sample_Size'] == n),
                    'Rejection_Rate_%'
                ].values[0]
                marker = ' *' if val >= POWER_GOAL else '  '
                print(f"  {val:>6.1f}%{marker}", end="")
            print()

# =============================================================================
# STEP 7 — REPORT SMALLEST SAMPLE SIZE ACHIEVING 80% POWER
# Criterion: ALL nonzero effects must reach >= 80% for a given category and SD
# =============================================================================

nonzero_effects : list = [e for e in adaptation_effects if e > 0]

print(f"\n{'=' * 72}")
print(f"  SMALLEST SAMPLE SIZE ACHIEVING ≥{POWER_GOAL}% POWER (Holm-corrected)")
print(f"  Criterion: ALL nonzero adaptation effects must reach {POWER_GOAL}%")
print(f"{'=' * 72}")
print(f"  {'Category':<10}  {'Noise SD':>9}  {'Smallest N':>12}  {'Notes'}")
print("  " + "-" * 60)

for cat in categories:                                 # LOOP — categories
    cat_df = results_df[results_df['Category'] == cat]

    for sd in noise_sds:                               # LOOP — SDs
        sd_df   = cat_df[cat_df['Noise_SD'] == sd]
        found_n = None
        found_min = None

        for n in sample_sizes:                         # LOOP — sample sizes
            n_df   = sd_df[sd_df['Sample_Size'] == n]
            powers = []
            for effect in nonzero_effects:             # LOOP — effects
                val = n_df.loc[
                    n_df['Adaptation_Effect'] == effect,
                    'Rejection_Rate_%'
                ].values[0]
                powers.append(val)

            if all(p >= POWER_GOAL for p in powers):
                found_n   = n
                found_min = min(powers)
                break

        if found_n:
            print(f"  {cat:<10}  {sd:>9.1f}  {found_n:>12}  "
                  f"Min power = {found_min:.1f}%")
        else:
            n_df   = sd_df[sd_df['Sample_Size'] == max(sample_sizes)]
            powers = []
            for effect in nonzero_effects:
                val = n_df.loc[
                    n_df['Adaptation_Effect'] == effect,
                    'Rejection_Rate_%'
                ].values[0]
                powers.append(val)
            print(f"  {cat:<10}  {sd:>9.1f}  {'Not achieved':>12}  "
                  f"Best at N={max(sample_sizes)}: min power = {min(powers):.1f}%")

# =============================================================================
# STEP 8 — SAVE CSV
# =============================================================================

results_df.to_csv(CSV_PATH, index=False)
print(f"\n  Results saved → {CSV_PATH}")

# =============================================================================
# STEP 9 — 3-PANEL LINE GRAPH (one per rubric category)
# X = adaptation effect, Y = Holm-corrected rejection rate
# Lines = sample sizes, panels = Rhythm / Pitch / Tempo
# Reference line at 80% power goal
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharex=True, sharey=True)
fig.suptitle(
    'Conductor Rubric — Sample Size Sensitivity Analysis\n'
    'Friedman Test with Holm Correction  (Rhythm, Pitch, Tempo)',
    fontsize=13, fontweight='bold'
)

colors_n    : list = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
markers_n   : list = ['o', 's', '^', 'D', 'v']

# Use SD = 0.6 as the reference panel (matches original Conductor simulation)
SD_REF : float = 0.6

for ax, cat in zip(axes, categories):                  # LOOP — panels
    cat_df = results_df[
        (results_df['Category'] == cat) &
        (results_df['Noise_SD'] == SD_REF) &
        (results_df['Adaptation_Effect'] > 0)
    ]

    for i, n in enumerate(sample_sizes):               # LOOP — lines
        subset = cat_df[cat_df['Sample_Size'] == n]
        ax.plot(subset['Adaptation_Effect'], subset['Rejection_Rate_%'],
                f'-{markers_n[i]}', color=colors_n[i],
                label=f'N = {n}', linewidth=2, markersize=7)

    ax.axhline(y=80, color='black', linestyle='--',
               linewidth=1.2, label='80% goal')
    ax.set_title(f'{cat} Accuracy  (SD = {SD_REF})',
                 fontsize=11, fontweight='bold')
    ax.set_xticks([e for e in adaptation_effects if e > 0])
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=9, title='Sample Size')
    ax.set_xlabel('Adaptation Effect (rubric points)', fontsize=10)

axes[0].set_ylabel('Rejection Rate — After Holm (%)', fontsize=11)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
print(f"  Plot saved    → {PLOT_PATH}")

print(f"\n{'=' * 72}")
print("  SAMPLE SENSITIVITY ANALYSIS COMPLETE")
print(f"{'=' * 72}")

# =============================================================================
#  Violy_Sample_Sensitivity.py
#  Sample Size Sensitivity Analysis — Violy Simulation Model
#
#  Purpose:
#    Determine how statistical power changes as sample size increases,
#    using the same parameters as monte_carlo_analysis_violy.py.
#    Reports the smallest sample size that achieves at least 80%
#    statistical power across ALL nonzero hypothetical adaptation effects
#    for each noise SD level.
#
#  Experiment context (mirrors Violy simulation):
#    - Beginners  (baseline 70–80), Intermediates (baseline 81–95)
#    - 5 conditions: Standard, Digital, Contrast, Layout, Color
#    - Composite score = mean of rhythm and pitch
#    - Noise drawn from Normal(0, noise_sd), clamped to [0, 100]
#    - Standard condition unchanged; adaptation applied to all others
#
#  Parameters:
#    - Sample sizes      : 10, 20, 30, 40, 50
#    - Adaptation effects: 0, 1, 2, 3, 4, 5  (points on 0–100 scale)
#    - Noise SDs         : 2, 4, 6, 8  (points)
#    - Simulation runs   : 1,000 per combination
#    - Power threshold   : 80%
#
#  Output:
#    - Terminal: power tables per noise SD and 80% threshold report
#    - Data/violy_sample_sensitivity.csv
#    - Data/violy_sample_sensitivity_plot.png
#
#  NOTE: Does NOT modify any existing datasets or analysis files.
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# STEP 1 — CONFIGURATION
# All parameters documented in one place.
# =============================================================================

SEED       : int   = 42      # fixed seed — same as Violy Monte Carlo
N_RUNS     : int   = 1000    # runs per combination (±1.5% margin)
ALPHA      : float = 0.05    # significance threshold
POWER_GOAL : float = 80.0    # minimum acceptable power (%)

# Sample sizes to test — each represents a hypothetical study design
sample_sizes       : list = [10, 20, 30, 40, 50, 100, 150, 200, 300, 500]

# Same adaptation effects and noise SDs as monte_carlo_analysis_violy.py
adaptation_effects : list = [0, 1, 2, 3, 4, 5]    # points on 0–100 scale
noise_sds          : list = [2, 4, 6, 8]           # points

# Score boundaries (0–100 scale)
SCORE_MIN : float = 0.0
SCORE_MAX : float = 100.0

# Proficiency ranges — identical to Violy simulation
BEGINNER_RANGE     : tuple = (70, 80)
INTERMEDIATE_RANGE : tuple = (81, 95)

# Conditions — Standard is always the control
conditions         : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']
adapted_conditions : list = ['Digital', 'Contrast', 'Layout', 'Color']

# Output paths
CSV_PATH  : str = 'Data/violy_sample_sensitivity.csv'
PLOT_PATH : str = 'Data/violy_sample_sensitivity_plot.png'

# =============================================================================
# STEP 2 — LAMBDA FUNCTIONS
# =============================================================================

# Clamp a score to [0, 100] and round to 1 decimal place
clamp = lambda x: round(float(np.clip(x, SCORE_MIN, SCORE_MAX)), 1)

# Rejection rate = % of boolean flags that are True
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
    Sample sizes above 10 extend each group proportionally (half/half).
    """
    baselines : list = []
    for i in range(n):                                 # LOOP — participants
        low, high = beginner_range if i < n // 2 else inter_range
        baselines.append(int(rng.integers(low, high + 1)))
    return baselines


def generate_composite(baseline   : int,
                        noise_sd  : float,
                        adaptation: float,
                        rng       : np.random.Generator) -> float:
    """
    Generate one composite score (mean of rhythm and pitch).
    rhythm = clamp(baseline + Normal(0, noise_sd) + adaptation)
    pitch  = clamp(baseline + Normal(0, noise_sd) + adaptation)
    composite = (rhythm + pitch) / 2
    """
    rhythm = clamp(baseline + rng.normal(0, noise_sd) + adaptation)
    pitch  = clamp(baseline + rng.normal(0, noise_sd) + adaptation)
    return clamp((rhythm + pitch) / 2)


def run_one_simulation(baselines  : list,
                        conditions : list,
                        adapted    : list,
                        adaptation : float,
                        noise_sd   : float,
                        rng        : np.random.Generator) -> bool:
    """
    Run one simulation and return True if Friedman Test p < alpha.
    Standard always uses adaptation = 0.
    """
    scores : dict = {c: [] for c in conditions}
    for baseline in baselines:                         # LOOP — participants
        for cond in conditions:                        # LOOP — conditions
            effect = adaptation if cond in adapted else 0.0
            scores[cond].append(generate_composite(baseline, noise_sd, effect, rng))
    _, p = friedmanchisquare(*[scores[c] for c in conditions])
    return float(p) < ALPHA


def run_monte_carlo(n_runs     : int,
                    n          : int,
                    adaptation : float,
                    noise_sd   : float,
                    rng        : np.random.Generator) -> float:
    """
    Run n_runs simulations for one combination of sample size,
    adaptation effect, and noise SD.
    Returns the rejection rate (% of runs where p < alpha).
    """
    flags : list = []
    for _ in range(n_runs):                            # LOOP — 1,000 runs
        baselines = assign_baselines(rng, n, BEGINNER_RANGE, INTERMEDIATE_RANGE)
        flags.append(run_one_simulation(
            baselines, conditions, adapted_conditions, adaptation, noise_sd, rng
        ))
    return rejection_rate(flags)                       # lambda

# =============================================================================
# STEP 4 — SET SEED ONCE
# One generator for all runs ensures full reproducibility.
# =============================================================================

rng = np.random.default_rng(SEED)

# =============================================================================
# STEP 5 — RUN SAMPLE SENSITIVITY ANALYSIS
# Total combinations: 5 sample sizes × 6 effects × 4 SDs = 120
# Each combination: 1,000 runs → 120,000 Friedman tests total
# =============================================================================

total = len(sample_sizes) * len(adaptation_effects) * len(noise_sds) * N_RUNS
print("=" * 68)
print("  VIOLY — SAMPLE SIZE SENSITIVITY ANALYSIS")
print("=" * 68)
print(f"  Seed          : {SEED}")
print(f"  Runs/combo    : {N_RUNS}")
print(f"  Sample sizes  : {sample_sizes}")
print(f"  Effects       : {adaptation_effects}  (points, 0–100 scale)")
print(f"  Noise SDs     : {noise_sds}")
print(f"  Power goal    : {POWER_GOAL}%")
print(f"  Total Friedman: {total:,}")
print("=" * 68)
print("\n  Running simulations...\n")

records : list = []

for n in sample_sizes:                                 # LOOP — sample sizes
    for sd in noise_sds:                               # LOOP — noise SDs
        for effect in adaptation_effects:              # LOOP — effects
            rate = run_monte_carlo(N_RUNS, n, effect, sd, rng)
            label = 'FP  ' if effect == 0 else 'Pwr '
            print(f"  N={n:>2}  SD={sd}  Eff={effect}  [{label}] {rate:>6.2f}%")
            records.append({
                'Sample_Size'       : n,
                'Noise_SD'          : sd,
                'Adaptation_Effect' : effect,
                'Rejection_Rate_%'  : rate
            })

results_df : pd.DataFrame = pd.DataFrame(records)

# =============================================================================
# STEP 6 — PRINT POWER TABLES PER NOISE SD
# =============================================================================

for sd in noise_sds:                                   # LOOP — SDs
    sd_df = results_df[results_df['Noise_SD'] == sd]

    print(f"\n{'=' * 68}")
    print(f"  POWER TABLE — Noise SD = {sd}")
    print(f"  (rows = adaptation effects, cols = sample sizes)")
    print(f"{'=' * 68}")
    print(f"  {'Effect':>7}", end="")
    for n in sample_sizes:                             # LOOP — header
        print(f"  {'N='+str(n):>8}", end="")
    print()
    print("  " + "-" * 50)

    for effect in adaptation_effects:                  # LOOP — effects
        if effect == 0:
            continue
        print(f"  {effect:>7}", end="")
        for n in sample_sizes:                        # LOOP — sample sizes
            val = sd_df.loc[
                (sd_df['Adaptation_Effect'] == effect) &
                (sd_df['Sample_Size'] == n),
                'Rejection_Rate_%'
            ].values[0]
            marker = ' *' if val >= POWER_GOAL else '  '
            print(f"  {val:>6.1f}%{marker}", end="")
        print()
    print(f"  (* = meets {POWER_GOAL}% power goal)")

# =============================================================================
# STEP 7 — REPORT SMALLEST SAMPLE SIZE ACHIEVING 80% POWER
# A sample size qualifies if ALL nonzero effects achieve >= 80% power.
# =============================================================================

print(f"\n{'=' * 68}")
print(f"  SMALLEST SAMPLE SIZE ACHIEVING ≥{POWER_GOAL}% POWER")
print(f"  Criterion: ALL nonzero adaptation effects must reach {POWER_GOAL}%")
print(f"{'=' * 68}")
print(f"  {'Noise SD':>10}  {'Smallest N':>12}  {'Notes'}")
print("  " + "-" * 55)

nonzero_effects : list = [e for e in adaptation_effects if e > 0]

for sd in noise_sds:                                   # LOOP — SDs
    sd_df     = results_df[results_df['Noise_SD'] == sd]
    found_n   = None
    found_min = None

    for n in sample_sizes:                             # LOOP — sample sizes
        n_df   = sd_df[sd_df['Sample_Size'] == n]
        powers = []
        for effect in nonzero_effects:                 # LOOP — effects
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
        print(f"  {sd:>10}  {found_n:>12}  "
              f"Minimum power across effects = {found_min:.1f}%")
    else:
        worst = []
        n_df  = sd_df[sd_df['Sample_Size'] == max(sample_sizes)]
        for effect in nonzero_effects:
            val = n_df.loc[
                n_df['Adaptation_Effect'] == effect,
                'Rejection_Rate_%'
            ].values[0]
            worst.append(val)
        print(f"  {sd:>10}  {'Not achieved':>12}  "
              f"Best at N={max(sample_sizes)}: min power = {min(worst):.1f}%")

# =============================================================================
# STEP 8 — SAVE CSV
# =============================================================================

results_df.to_csv(CSV_PATH, index=False)
print(f"\n  Results saved → {CSV_PATH}")

# =============================================================================
# STEP 9 — LINE GRAPH
# One panel per noise SD. X = adaptation effect, Y = rejection rate.
# Lines = sample sizes. Reference line at 80% power goal.
# =============================================================================

fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharex=True, sharey=True)
fig.suptitle(
    'Violy — Sample Size Sensitivity Analysis\n'
    'Statistical Power by Sample Size and Noise SD',
    fontsize=13, fontweight='bold'
)

colors_n    : list = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
markers_n   : list = ['o', 's', '^', 'D', 'v']
nonzero_eff : list = [e for e in adaptation_effects if e > 0]

for ax, sd in zip(axes, noise_sds):                    # LOOP — panels
    sd_df = results_df[
        (results_df['Noise_SD'] == sd) &
        (results_df['Adaptation_Effect'] > 0)
    ]
    for i, n in enumerate(sample_sizes):               # LOOP — lines
        subset = sd_df[sd_df['Sample_Size'] == n]
        ax.plot(subset['Adaptation_Effect'], subset['Rejection_Rate_%'],
                f'-{markers_n[i]}', color=colors_n[i],
                label=f'N = {n}', linewidth=2, markersize=7)

    ax.axhline(y=80, color='black', linestyle='--',
               linewidth=1.2, label='80% goal')
    ax.set_title(f'Noise SD = {sd}', fontsize=11, fontweight='bold')
    ax.set_xticks(nonzero_eff)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8, title='Sample Size')
    ax.set_xlabel('Adaptation Effect (points)', fontsize=10)

axes[0].set_ylabel('Rejection Rate (%)', fontsize=11)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
print(f"  Plot saved    → {PLOT_PATH}")

print(f"\n{'=' * 68}")
print("  SAMPLE SENSITIVITY ANALYSIS COMPLETE")
print(f"{'=' * 68}")

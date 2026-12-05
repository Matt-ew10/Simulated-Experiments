# =============================================================================
#  monte_carlo_analysis_violy.py
#  Monte Carlo Sensitivity Analysis — Violy Simulation Model
#
#  Purpose:
#    Assess how sensitive the Friedman Test is to hypothetical adaptation
#    effects and noise levels in the Violy musical performance model.
#
#  Experiment context (mirrors Violy simulation):
#    - 10 virtual musicians: P01–P05 Beginner (baseline 70–80),
#                            P06–P10 Intermediate (baseline 81–95)
#    - 5 conditions: Standard, Digital, Contrast, Layout, Color
#    - Composite score = mean of rhythm and pitch (both drawn from
#      Normal(baseline, noise_sd), clamped to [0, 100])
#
#  Monte Carlo parameters:
#    - Adaptation effects : 0, 1, 2, 3, 4, 5 points
#      Applied equally to Digital, Contrast, Layout, Color only.
#      Standard is always unchanged (adaptation = 0).
#      Effect = 0 → no treatment difference → measures false-positive rate.
#      Effect > 0 → real treatment difference → measures statistical power.
#    - Noise SDs          : 2, 4, 6, 8 points
#      Controls how much random variation there is around each baseline.
#    - Simulation runs    : 1,000 per parameter combination
#    - Friedman Test run  on each synthetic dataset (SciPy)
#    - Rejection rate (%) : proportion of runs where p < 0.05
#
#  Output:
#    - Terminal: full results table
#    - Data/monte_carlo_results.csv
#    - Data/monte_carlo_plot.png  (line graph)
#
#  NOTE: This file does NOT modify any existing datasets or analysis files.
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import numpy as np                           # random number generation, clipping
import pandas as pd                          # DataFrames and CSV output
from scipy.stats import friedmanchisquare    # SciPy — Friedman Test
import matplotlib                            # plotting
matplotlib.use('Agg')                        # non-interactive backend (save to file)
import matplotlib.pyplot as plt

# =============================================================================
# STEP 1 — CONFIGURATION VARIABLES
# All numerical assumptions are documented here in one place.
# =============================================================================

# int — single seed set once before all simulation loops
# Using one seed ensures the entire Monte Carlo run is reproducible.
SEED : int = 42

# int — number of independent simulation runs per parameter combination
# 1,000 runs gives stable rejection rate estimates (±~1.5% margin)
N_RUNS : int = 1000

# int — number of participants per simulation (fixed, matches Violy model)
N_PARTICIPANTS : int = 10

# float — significance threshold for the Friedman Test
ALPHA : float = 0.05

# list — hypothetical adaptation effects added to experimental conditions
# 0 = no effect (measures false-positive rate / Type I error)
# 1–5 = increasing effect sizes (measures statistical power)
adaptation_effects : list = [0, 1, 2, 3, 4, 5]   # int values, in points

# list — noise standard deviations (random variation around baseline)
# Smaller SD = tighter scores; larger SD = more spread
noise_sds : list = [2, 4, 6, 8]                   # int values, in points

# tuple — baseline proficiency ranges (identical to Violy simulation)
BEGINNER_RANGE     : tuple = (70, 80)   # P01–P05
INTERMEDIATE_RANGE : tuple = (81, 95)   # P06–P10

# float — score boundaries
SCORE_MIN : float = 0.0
SCORE_MAX : float = 100.0

# list — experimental conditions (Standard is the control)
conditions : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# list — conditions that receive the adaptation effect (all except Standard)
adapted_conditions : list = ['Digital', 'Contrast', 'Layout', 'Color']

# Output file paths
CSV_PATH  : str = 'Data/monte_carlo_results.csv'
PLOT_PATH : str = 'Data/monte_carlo_plot.png'

# =============================================================================
# STEP 2 — LAMBDA FUNCTIONS
# =============================================================================

# Clamp a score to [0, 100] and round to 1 decimal place
clamp = lambda x: round(float(np.clip(x, SCORE_MIN, SCORE_MAX)), 1)

# Compute rejection rate as a percentage from a list of p-values
rejection_rate = lambda p_values: round(
    sum(1 for p in p_values if p < ALPHA) / len(p_values) * 100, 2
)

# =============================================================================
# STEP 3 — FUNCTIONS
# =============================================================================

def assign_baselines(rng               : np.random.Generator,
                     n_participants    : int,
                     beginner_range    : tuple,
                     intermediate_range: tuple) -> list:
    """
    Randomly assign one baseline proficiency score per participant.
    First half = Beginners, second half = Intermediates.
    Returns a list of int baselines.

    This mirrors the Violy simulation baseline assignment.
    """
    baselines : list = []

    for i in range(n_participants):                    # LOOP — participants
        if i < n_participants // 2:                    # first 5 = Beginner
            low, high = beginner_range
        else:                                          # last 5 = Intermediate
            low, high = intermediate_range
        baselines.append(int(rng.integers(low, high + 1)))   # list .append()

    return baselines


def generate_composite(baseline       : int,
                       noise_sd       : float,
                       adaptation     : float,
                       rng            : np.random.Generator) -> float:
    """
    Generate one composite score for a participant in one condition.

    Steps:
      1. Draw rhythm score = clamp(baseline + Normal(0, noise_sd))
      2. Draw pitch  score = clamp(baseline + Normal(0, noise_sd))
      3. Add adaptation effect to both scores (0 for Standard condition)
      4. Composite = mean of rhythm and pitch, clamped to [0, 100]

    Parameters
    ----------
    baseline   : participant's fixed proficiency score
    noise_sd   : standard deviation of random variation
    adaptation : points added to the score (0 = no effect)
    rng        : seeded NumPy random generator

    Returns a float composite score.
    """
    rhythm = clamp(baseline + rng.normal(0, noise_sd) + adaptation)
    pitch  = clamp(baseline + rng.normal(0, noise_sd) + adaptation)
    return clamp((rhythm + pitch) / 2)


def run_one_simulation(baselines   : list,
                       conditions  : list,
                       adapted     : list,
                       adaptation  : float,
                       noise_sd    : float,
                       rng         : np.random.Generator) -> float:
    """
    Run one simulation and return the Friedman Test p-value.

    For each participant × condition cell:
      - Standard condition: adaptation = 0 (control, unchanged)
      - Other conditions  : adaptation = adaptation parameter

    Returns p-value (float).
    """
    # dict — one list of composite scores per condition
    scores : dict = {c: [] for c in conditions}

    for baseline in baselines:                         # LOOP — participants
        for cond in conditions:                        # LOOP — conditions
            # Apply adaptation only to non-Standard conditions
            effect = adaptation if cond in adapted else 0.0
            composite = generate_composite(baseline, noise_sd, effect, rng)
            scores[cond].append(composite)             # list .append()

    # Run Friedman Test — unpack condition lists into friedmanchisquare()
    _, p = friedmanchisquare(*[scores[c] for c in conditions])  # SciPy
    return float(p)


def run_monte_carlo(n_runs         : int,
                    adaptation     : float,
                    noise_sd       : float,
                    rng            : np.random.Generator,
                    n_participants : int,
                    beginner_range : tuple,
                    intermediate_range : tuple,
                    conditions     : list,
                    adapted        : list) -> float:
    """
    Run n_runs independent simulations for one parameter combination.
    Each run:
      1. Draws fresh baselines for all 10 participants
      2. Generates composite scores for all 5 conditions
      3. Runs Friedman Test and records p-value

    Returns the rejection rate (% of runs with p < ALPHA).
    """
    p_values : list = []

    for _ in range(n_runs):                            # LOOP — 1,000 runs
        # Fresh baselines each run — independent simulation
        baselines = assign_baselines(rng, n_participants,
                                     beginner_range, intermediate_range)
        p = run_one_simulation(baselines, conditions, adapted,
                               adaptation, noise_sd, rng)
        p_values.append(p)                             # list .append()

    return rejection_rate(p_values)                    # lambda


# =============================================================================
# STEP 4 — SET SEED ONCE BEFORE ALL SIMULATION LOOPS
# One global generator is shared across all runs and parameter combinations.
# This ensures the entire Monte Carlo analysis is reproducible from one seed.
# =============================================================================

rng = np.random.default_rng(SEED)

# =============================================================================
# STEP 5 — RUN MONTE CARLO ACROSS ALL PARAMETER COMBINATIONS
# Total combinations = 6 adaptation effects × 4 noise SDs = 24
# Each combination runs 1,000 simulations → 24,000 Friedman tests total
# =============================================================================

print("=" * 65)
print("  MONTE CARLO SENSITIVITY ANALYSIS — VIOLY SIMULATION MODEL")
print("=" * 65)
print(f"  Seed            : {SEED}")
print(f"  Runs per combo  : {N_RUNS}")
print(f"  Participants    : {N_PARTICIPANTS}  (5 Beginner, 5 Intermediate)")
print(f"  Adaptation effs : {adaptation_effects}")
print(f"  Noise SDs       : {noise_sds}")
print(f"  Alpha           : {ALPHA}")
print(f"  Total Friedman  : {len(adaptation_effects) * len(noise_sds) * N_RUNS:,}")
print("=" * 65)
print("\n  Running simulations...\n")

# list — will collect one dict per parameter combination
results_records : list = []

for sd in noise_sds:                                   # LOOP — noise SDs
    for effect in adaptation_effects:                  # LOOP — adaptation effects
        rate = run_monte_carlo(
            n_runs             = N_RUNS,
            adaptation         = effect,
            noise_sd           = sd,
            rng                = rng,
            n_participants     = N_PARTICIPANTS,
            beginner_range     = BEGINNER_RANGE,
            intermediate_range = INTERMEDIATE_RANGE,
            conditions         = conditions,
            adapted            = adapted_conditions
        )

        results_records.append({
            'Noise_SD'          : sd,
            'Adaptation_Effect' : effect,
            'Rejection_Rate_%'  : rate
        })

        # Progress print for each combination
        label = 'False-positive rate' if effect == 0 else 'Power estimate'
        print(f"  SD={sd:>2}  Effect={effect}  →  {label}: {rate:.2f}%")

# =============================================================================
# STEP 6 — BUILD RESULTS DATAFRAME AND PRINT SUMMARY TABLE
# =============================================================================

results_df : pd.DataFrame = pd.DataFrame(results_records)   # DataFrame from list

print("\n" + "=" * 65)
print("  RESULTS SUMMARY TABLE")
print("=" * 65)
print(f"  {'Noise SD':>9} {'Adaptation Effect':>18} {'Rejection Rate (%)':>20}")
print("  " + "-" * 52)

for _, row in results_df.iterrows():                   # LOOP — .iterrows() method
    label = '← false-positive rate' if row['Adaptation_Effect'] == 0 else ''
    print(f"  {int(row['Noise_SD']):>9} {int(row['Adaptation_Effect']):>18} "
          f"{row['Rejection_Rate_%']:>20.2f}%  {label}")

# =============================================================================
# STEP 7 — FALSE-POSITIVE AND POWER REPORT
# =============================================================================

print("\n" + "=" * 65)
print("  FALSE-POSITIVE RATE  (Adaptation Effect = 0)")
print("=" * 65)
fp_rows = results_df[results_df['Adaptation_Effect'] == 0]   # filter DataFrame
for _, row in fp_rows.iterrows():
    print(f"  SD = {int(row['Noise_SD']):>2}  →  "
          f"False-positive rate = {row['Rejection_Rate_%']:.2f}%  "
          f"(expected ≈ 5.00%)")

print("\n" + "=" * 65)
print("  STATISTICAL POWER  (Adaptation Effect > 0)")
print("=" * 65)
print(f"  {'Effect':>7} {'SD=2':>8} {'SD=4':>8} {'SD=6':>8} {'SD=8':>8}")
print("  " + "-" * 42)

for effect in adaptation_effects:                      # LOOP — effects
    if effect == 0:
        continue
    row_vals = []
    for sd in noise_sds:                               # LOOP — SDs
        val = results_df.loc[
            (results_df['Adaptation_Effect'] == effect) &
            (results_df['Noise_SD'] == sd),
            'Rejection_Rate_%'
        ].values[0]
        row_vals.append(f"{val:>7.2f}%")
    print(f"  {effect:>7}  {'  '.join(row_vals)}")

# =============================================================================
# STEP 8 — SAVE RESULTS TO CSV
# =============================================================================

results_df.to_csv(CSV_PATH, index=False)               # .to_csv() — DataFrame method
print(f"\n  Results saved → {CSV_PATH}")

# =============================================================================
# STEP 9 — LINE GRAPH
# X-axis : Adaptation Effect (0–5 points)
# Y-axis : Rejection Rate (%)
# Lines  : one per noise SD (SD=2, 4, 6, 8)
# A dashed horizontal reference line at 5% marks the nominal alpha level.
# =============================================================================

fig, ax = plt.subplots(figsize=(9, 6))

# One line style per SD for clarity
line_styles : list = ['-o', '-s', '-^', '-D']
colors      : list = ['steelblue', 'darkorange', 'green', 'crimson']

for i, sd in enumerate(noise_sds):                    # LOOP — one line per SD
    subset = results_df[results_df['Noise_SD'] == sd]  # filter rows for this SD
    ax.plot(
        subset['Adaptation_Effect'],     # x values
        subset['Rejection_Rate_%'],      # y values
        line_styles[i],
        color  = colors[i],
        label  = f'SD = {sd}',
        linewidth = 2,
        markersize = 7
    )

# Reference line at alpha = 5% (expected false-positive rate)
ax.axhline(y = 5, color = 'black', linestyle = '--',
           linewidth = 1.2, label = 'α = 5% (reference)')

# Labels and formatting
ax.set_xlabel('Hypothetical Adaptation Effect (points)', fontsize=12)
ax.set_ylabel('Rejection Rate (%)', fontsize=12)
ax.set_title('Monte Carlo Sensitivity Analysis\nVioly Simulation Model — Friedman Test',
             fontsize=13, fontweight='bold')
ax.set_xticks(adaptation_effects)
ax.set_ylim(0, 105)
ax.legend(title='Noise SD', fontsize=10)
ax.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
print(f"  Plot saved    → {PLOT_PATH}")

print("\n" + "=" * 65)
print("  MONTE CARLO ANALYSIS COMPLETE")
print("=" * 65)

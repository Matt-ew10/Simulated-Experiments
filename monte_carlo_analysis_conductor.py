# =============================================================================
#  monte_carlo_analysis_conductor.py
#  Monte Carlo Sensitivity Analysis — Conductor Rubric Simulation Model
#
#  Purpose:
#    Assess how sensitive the Friedman Test is to hypothetical adaptation
#    effects and noise levels in the Conductor rubric assessment model,
#    separately for Rhythm, Pitch, Tempo, and Composite.
#
#    After running the four Friedman tests per simulation, Holm-Bonferroni
#    correction is applied across the four p-values within each run.
#    Rejection rates are reported both BEFORE and AFTER Holm correction.
#
#  Experiment context (mirrors Conductor_simulated experiment (Kiro).py):
#    - 10 virtual musicians: P01–P05 Beginner  (baseline 70–80)
#                            P06–P10 Intermediate (baseline 81–95)
#    - 5 conditions: Standard, Digital, Contrast, Layout, Color
#    - 3 rubric categories: Rhythm, Pitch, Tempo (each scored 1–3)
#    - Baselines mapped: rubric_base = 1 + (baseline / 100) * 2
#    - Composite = mean of Rhythm + Pitch + Tempo per cell
#    - Noise drawn from Normal(0, noise_sd), clamped to [1, 3]
#
#  Monte Carlo parameters:
#    - Adaptation effects : 0.0, 0.1, 0.2, 0.3, 0.4, 0.5  (rubric points)
#      Applied to Digital, Contrast, Layout, Color. Standard unchanged.
#    - Noise SDs          : 0.3, 0.6, 0.9, 1.2  (rubric points)
#    - Simulation runs    : 1,000 per parameter combination
#
#  Holm correction:
#    Within each simulation run, the four Friedman p-values
#    (Rhythm, Pitch, Tempo, Composite) are corrected together using
#    the Holm-Bonferroni step-down method (m = 4 tests).
#    Rejection rates after Holm = proportion of runs where the
#    Holm-corrected result was still significant.
#
#  Output:
#    - Terminal: before and after Holm correction per category
#    - Data/monte_carlo_conductor_results.csv
#    - Data/monte_carlo_conductor_plot.png  (4-panel line graph,
#      solid lines = raw, dashed lines = after Holm)
#
#  NOTE: This file does NOT modify any existing datasets or analysis files.
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import numpy as np                                     # random numbers, clipping
import pandas as pd                                    # DataFrames and CSV
from scipy.stats import friedmanchisquare              # SciPy — Friedman Test
from statsmodels.stats.multitest import multipletests  # Holm correction
import matplotlib                                      # plotting
matplotlib.use('Agg')                                  # save to file
import matplotlib.pyplot as plt

# =============================================================================
# STEP 1 — CONFIGURATION VARIABLES
# All parameters in one place. Change here and everything updates.
# =============================================================================

SEED           : int   = 42      # fixed seed — reproducible results
N_RUNS         : int   = 1000    # simulations per parameter combo (±1.5% margin)
N_PARTICIPANTS : int   = 10      # 5 Beginner + 5 Intermediate
ALPHA          : float = 0.05    # significance threshold

# Adaptation effects on the 1–3 rubric scale
# 0.0 = no effect → measures false-positive rate (Type I error)
# 0.1–0.5 = increasing real effects → measures statistical power
adaptation_effects : list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# Noise standard deviations (rubric points)
# SD = 0.3 → tight; SD = 0.6 → matches original Conductor simulation
# SD = 0.9 → moderate; SD = 1.2 → high noise on 1–3 scale
noise_sds : list = [0.3, 0.6, 0.9, 1.2]

# Proficiency ranges — identical to both Violy and Conductor simulations
BEGINNER_RANGE     : tuple = (70, 80)    # P01–P05
INTERMEDIATE_RANGE : tuple = (81, 95)    # P06–P10

RUBRIC_MIN : float = 1.0    # minimum rubric score
RUBRIC_MAX : float = 3.0    # maximum rubric score

conditions         : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']
adapted_conditions : list = ['Digital', 'Contrast', 'Layout', 'Color']  # receive effect
categories_list    : list = ['Rhythm', 'Pitch', 'Tempo', 'Composite']

# Output files — do NOT overwrite existing files
CSV_PATH  : str = 'Data/monte_carlo_conductor_results.csv'
PLOT_PATH : str = 'Data/monte_carlo_conductor_plot.png'

# =============================================================================
# STEP 2 — LAMBDA FUNCTIONS
# =============================================================================

# Map 0–100 proficiency → 1–3 rubric base value
# Same formula as Conductor_simulated experiment (Kiro).py
map_to_rubric = lambda score: 1.0 + (score / 100.0) * 2.0

# Clamp any value to [1.0, 3.0] rounded to 2 decimal places
clamp_rubric = lambda x: round(float(np.clip(x, RUBRIC_MIN, RUBRIC_MAX)), 2)

# Rejection rate = % of boolean flags that are True (significant)
rejection_rate = lambda flag_list: round(
    sum(1 for f in flag_list if f) / len(flag_list) * 100, 2
)

# =============================================================================
# STEP 3 — FUNCTIONS
# =============================================================================

def assign_baselines(rng                : np.random.Generator,
                     n_participants     : int,
                     beginner_range     : tuple,
                     intermediate_range : tuple) -> list:
    """
    Assign one fixed baseline proficiency per participant.
    First 5 = Beginners (70–80), last 5 = Intermediates (81–95).
    Returns a list of 10 integer baselines.
    """
    baselines : list = []
    for i in range(n_participants):                    # LOOP — participants
        low, high = beginner_range if i < n_participants // 2 else intermediate_range
        baselines.append(int(rng.integers(low, high + 1)))
    return baselines


def generate_rubric_scores(baseline   : int,
                            noise_sd  : float,
                            adaptation: float,
                            rng       : np.random.Generator) -> dict:
    """
    Generate Rhythm, Pitch, Tempo, and Composite scores for one participant
    in one condition.

    Why: We need all four values per cell so we can run separate Friedman
    tests per category and apply Holm correction across them in each run.

    Steps:
      1. Map baseline (0–100) → rubric_base (1–3)
      2. Draw Rhythm, Pitch, Tempo independently:
         score = clamp(rubric_base + Normal(0, noise_sd) + adaptation)
      3. Composite = mean of three, clamped to [1, 3]

    Returns dict: {'Rhythm': v, 'Pitch': v, 'Tempo': v, 'Composite': v}
    """
    base   : float = map_to_rubric(baseline)           # lambda

    rhythm    = clamp_rubric(base + rng.normal(0, noise_sd) + adaptation)
    pitch     = clamp_rubric(base + rng.normal(0, noise_sd) + adaptation)
    tempo     = clamp_rubric(base + rng.normal(0, noise_sd) + adaptation)
    composite = clamp_rubric((rhythm + pitch + tempo) / 3)

    return {'Rhythm': rhythm, 'Pitch': pitch,
            'Tempo': tempo,   'Composite': composite}


def run_one_simulation(baselines   : list,
                       conditions  : list,
                       adapted     : list,
                       adaptation  : float,
                       noise_sd    : float,
                       rng         : np.random.Generator) -> dict:
    """
    Run one simulation and return raw and Holm-corrected significance
    for each of the four categories.

    Why: Running four Friedman tests per simulation inflates the
    family-wise error rate. Holm correction is applied across the four
    p-values within each run to control that inflation.

    Holm procedure (m = 4 tests):
      Sort p-values smallest → largest.
      Rank k threshold = alpha / (m - k + 1).
      Step down: once a test fails, all remaining are non-significant.

    Returns dict:
      {category: {'p': raw_p, 'sig_raw': bool, 'sig_holm': bool}}
    """
    # Build score tables — one list per category per condition
    scores : dict = {
        cat: {c: [] for c in conditions}
        for cat in categories_list
    }

    for baseline in baselines:                         # LOOP — participants
        for cond in conditions:                        # LOOP — conditions
            effect = adaptation if cond in adapted else 0.0
            vals   = generate_rubric_scores(baseline, noise_sd, effect, rng)
            for cat in categories_list:                # LOOP — categories
                scores[cat][cond].append(vals[cat])

    # Run one Friedman Test per category, collect raw p-values
    raw_p : dict = {}
    for cat in categories_list:                        # LOOP — categories
        _, p = friedmanchisquare(*[scores[cat][c] for c in conditions])
        raw_p[cat] = float(p)

    # Apply Holm correction across the 4 p-values within this single run
    # multipletests expects a list in a consistent order
    p_list    : list = [raw_p[cat] for cat in categories_list]
    reject, _, _, _ = multipletests(p_list, alpha=ALPHA, method='holm')

    # Package results per category
    results : dict = {}
    for i, cat in enumerate(categories_list):          # LOOP — categories
        results[cat] = {
            'p'        : raw_p[cat],
            'sig_raw'  : raw_p[cat] < ALPHA,           # bool — raw significance
            'sig_holm' : bool(reject[i])               # bool — after Holm
        }

    return results


def run_monte_carlo(n_runs             : int,
                    adaptation         : float,
                    noise_sd           : float,
                    rng                : np.random.Generator,
                    n_participants     : int,
                    beginner_range     : tuple,
                    intermediate_range : tuple,
                    conditions         : list,
                    adapted            : list) -> dict:
    """
    Run n_runs independent simulations for one parameter combination.
    Returns rejection rates before and after Holm correction per category.

    Why: 1,000 runs estimates both the raw detection probability and the
    corrected detection probability for each rubric category separately.

    Returns dict:
      {category: {'raw': rejection_rate, 'holm': rejection_rate}}
    """
    # Accumulate sig flags across runs for each category
    raw_flags  : dict = {cat: [] for cat in categories_list}
    holm_flags : dict = {cat: [] for cat in categories_list}

    for _ in range(n_runs):                            # LOOP — 1,000 runs
        baselines = assign_baselines(rng, n_participants,
                                     beginner_range, intermediate_range)
        sim_results = run_one_simulation(baselines, conditions, adapted,
                                         adaptation, noise_sd, rng)
        for cat in categories_list:                    # LOOP — categories
            raw_flags[cat].append(sim_results[cat]['sig_raw'])
            holm_flags[cat].append(sim_results[cat]['sig_holm'])

    # Compute rejection rates using lambda
    return {
        cat: {
            'raw' : rejection_rate(raw_flags[cat]),    # lambda
            'holm': rejection_rate(holm_flags[cat])    # lambda
        }
        for cat in categories_list
    }


# =============================================================================
# STEP 4 — SET SEED ONCE
# One generator shared across all 96,000 simulations for reproducibility.
# =============================================================================

rng = np.random.default_rng(SEED)

# =============================================================================
# STEP 5 — RUN MONTE CARLO
# 6 effects × 4 SDs = 24 combinations × 1,000 runs × 4 Friedman tests
# = 96,000 total Friedman tests
# =============================================================================

print("=" * 72)
print("  MONTE CARLO — CONDUCTOR RUBRIC  (with Holm Correction)")
print("  Categories: Rhythm, Pitch, Tempo, Composite")
print("=" * 72)
print(f"  Seed            : {SEED}")
print(f"  Runs per combo  : {N_RUNS}")
print(f"  Participants    : {N_PARTICIPANTS}  (5 Beginner, 5 Intermediate)")
print(f"  Rubric scale    : 1 = Needs Improvement → 3 = Exceeds Expectation")
print(f"  Adaptation effs : {adaptation_effects}  (rubric points)")
print(f"  Noise SDs       : {noise_sds}  (rubric points)")
print(f"  Alpha           : {ALPHA}")
print(f"  Total Friedman  : {len(adaptation_effects)*len(noise_sds)*N_RUNS*4:,}")
print(f"  Holm tests/run  : 4  (Rhythm, Pitch, Tempo, Composite)")
print("=" * 72)
print("\n  Running simulations...\n")

results_records : list = []    # will hold one dict per category per combination

for sd in noise_sds:                                   # OUTER LOOP — noise SDs
    for effect in adaptation_effects:                  # INNER LOOP — effects

        rates = run_monte_carlo(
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

        # Print one progress line per combination showing all categories
        label = 'FP  ' if effect == 0.0 else 'Pwr '
        print(f"  SD={sd:.1f}  Eff={effect:.1f}  [{label}]  ", end="")
        for cat in categories_list:                    # LOOP — inline print
            print(f"{cat[:3]}:{rates[cat]['raw']:4.1f}%→{rates[cat]['holm']:4.1f}%  ",
                  end="")
        print()

        # Save one row per category for CSV
        for cat in categories_list:                    # LOOP — categories
            results_records.append({
                'Category'          : cat,
                'Noise_SD'          : sd,
                'Adaptation_Effect' : effect,
                'RawRejection_%'    : rates[cat]['raw'],
                'HolmRejection_%'   : rates[cat]['holm']
            })

# =============================================================================
# STEP 6 — BUILD DATAFRAME AND PRINT SUMMARY TABLES
# One table per category showing raw vs Holm rejection rates side by side.
# =============================================================================

results_df : pd.DataFrame = pd.DataFrame(results_records)

for cat in categories_list:                            # LOOP — categories
    cat_df = results_df[results_df['Category'] == cat]

    print(f"\n{'=' * 72}")
    print(f"  {cat.upper()} — Raw vs Holm-Corrected Rejection Rates")
    print(f"{'=' * 72}")
    print(f"  {'Noise SD':>9} {'Effect':>8} {'Raw Rate':>10} {'Holm Rate':>11}  {'Note'}")
    print("  " + "-" * 60)

    for _, row in cat_df.iterrows():                   # LOOP — .iterrows()
        note = '← false-positive' if row['Adaptation_Effect'] == 0.0 else ''
        print(f"  {row['Noise_SD']:>9.1f} {row['Adaptation_Effect']:>8.1f} "
              f"{row['RawRejection_%']:>9.2f}% {row['HolmRejection_%']:>10.2f}%  {note}")

# =============================================================================
# STEP 7 — FALSE-POSITIVE RATE AND POWER COMPARISON TABLES
# =============================================================================

print(f"\n{'=' * 72}")
print("  FALSE-POSITIVE RATE  (Effect = 0.0)  Raw vs Holm")
print(f"{'=' * 72}")
print(f"  {'Category':<12}  {'SD':>5}  {'Raw':>8}  {'Holm':>8}")
print("  " + "-" * 40)

fp_df = results_df[results_df['Adaptation_Effect'] == 0.0]
for cat in categories_list:                            # LOOP
    for sd in noise_sds:                               # LOOP
        row = fp_df.loc[(fp_df['Category']==cat) &
                        (fp_df['Noise_SD']==sd)].iloc[0]
        print(f"  {cat:<12}  {sd:>5.1f}  "
              f"{row['RawRejection_%']:>7.2f}%  {row['HolmRejection_%']:>7.2f}%")

print(f"\n{'=' * 72}")
print("  STATISTICAL POWER  (Effect > 0.0)  Raw vs Holm at SD = 0.6")
print("  SD = 0.6 matches the original Conductor simulation noise level")
print(f"{'=' * 72}")
print(f"  {'Category':<12}  {'Effect':>7}  {'Raw':>8}  {'Holm':>8}")
print("  " + "-" * 44)

sd_ref = 0.6
pwr_df = results_df[(results_df['Noise_SD']==sd_ref) &
                    (results_df['Adaptation_Effect'] > 0.0)]

for cat in categories_list:                            # LOOP
    for effect in [e for e in adaptation_effects if e > 0.0]:   # LOOP
        row = pwr_df.loc[(pwr_df['Category']==cat) &
                         (pwr_df['Adaptation_Effect']==effect)].iloc[0]
        print(f"  {cat:<12}  {effect:>7.1f}  "
              f"{row['RawRejection_%']:>7.2f}%  {row['HolmRejection_%']:>7.2f}%")
    print()

# =============================================================================
# STEP 8 — SAVE CSV
# Columns: Category, Noise_SD, Adaptation_Effect, RawRejection_%, HolmRejection_%
# =============================================================================

results_df.to_csv(CSV_PATH, index=False)
print(f"  Results saved → {CSV_PATH}")

# =============================================================================
# STEP 9 — 4-PANEL LINE GRAPH
# One subplot per category. Each subplot shows two sets of lines:
#   Solid lines   = raw rejection rates (before Holm)
#   Dashed lines  = Holm-corrected rejection rates (after Holm)
# Four line colours = four noise SD levels.
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
fig.suptitle(
    'Monte Carlo Sensitivity Analysis — Conductor Rubric Model\n'
    'Friedman Test per Category  (solid = raw, dashed = Holm-corrected)',
    fontsize=13, fontweight='bold'
)

colors      : list = ['steelblue', 'darkorange', 'green', 'crimson']
markers     : list = ['o', 's', '^', 'D']
axes_flat   : list = [axes[0,0], axes[0,1], axes[1,0], axes[1,1]]

for ax, cat in zip(axes_flat, categories_list):        # LOOP — subplots
    cat_df = results_df[results_df['Category'] == cat]

    for i, sd in enumerate(noise_sds):                 # LOOP — one colour per SD
        subset = cat_df[cat_df['Noise_SD'] == sd]

        # Solid line = raw rejection rate
        ax.plot(subset['Adaptation_Effect'], subset['RawRejection_%'],
                f'-{markers[i]}', color=colors[i],
                label=f'SD={sd} raw', linewidth=2, markersize=6)

        # Dashed line = Holm-corrected rejection rate
        ax.plot(subset['Adaptation_Effect'], subset['HolmRejection_%'],
                f'--{markers[i]}', color=colors[i],
                label=f'SD={sd} Holm', linewidth=1.5, markersize=5, alpha=0.7)

    # Reference line at alpha = 5%
    ax.axhline(y=5, color='black', linestyle=':', linewidth=1.2, label='α = 5%')

    title_map = {'Composite': 'Composite Score'}
    ax.set_title(title_map.get(cat, f'{cat} Accuracy'),
                 fontsize=11, fontweight='bold')
    ax.set_xticks(adaptation_effects)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.35)

    # Compact legend — only show SD labels once per panel
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=7, ncol=2, title='SD / correction')

# Shared axis labels
fig.text(0.5, 0.02,
         'Hypothetical Adaptation Effect (rubric points)',
         ha='center', fontsize=12)
fig.text(0.02, 0.5,
         'Rejection Rate (%)',
         va='center', rotation='vertical', fontsize=12)

plt.tight_layout(rect=[0.04, 0.04, 1, 1])
plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
print(f"  Plot saved    → {PLOT_PATH}")

print(f"\n{'=' * 72}")
print("  MONTE CARLO ANALYSIS COMPLETE")
print(f"{'=' * 72}")

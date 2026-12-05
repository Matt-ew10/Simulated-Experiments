# =============================================================================
#  Initial
#  Conductor_simulate.py
#  Conductor Rubric Assessment Simulation
#
#  Context:
#    - Same 10 virtual musicians and 5 conditions as the Violy assessment
#    - P01–P05  : Beginner      (baseline proficiency 70–80)
#    - P06–P10  : Intermediate  (baseline proficiency 81–95)
#    - Baselines are REUSED from the Violy simulation (seed = 42)
#      so rhythm and pitch ability are consistent across both studies
#    - Three rubric categories assessed per cell:
#        1. Rhythm Accuracy   (1–3)
#        2. Pitch Accuracy    (1–3)
#        3. Tempo Stability   (1–3)
#    - Rubric scale:  1 = Needs Improvement
#                     2 = Meets Expectation
#                     3 = Exceeds Expectation
#    - Rubric scores are derived by mapping the 0–100 violy baseline
#      onto the 1–3 scale, then adding small random noise (Normal, SD=0.3)
#    - No systematic adaptation effects — every condition draws
#      independently from the same baseline (no order/learning effect)
#    - Fixed random seed of 42 for full reproducibility
#    - Composite rubric score = mean of the three rubric categories
#    - Results saved to Data/Conductor.csv
# =============================================================================

# ── LIBRARIES ─────────────────────────────────────────────────────────────────
import pandas as pd       # DataFrames and CSV output
import numpy as np        # random number generation and clipping

# =============================================================================
# VARIABLES & CONFIGURATION
# =============================================================================

FILE_PATH  : str   = 'Data/Conductor.csv'  # output CSV path
SEED       : int   = 42                    # fixed seed — matches Violy simulation

# Rubric noise: wider variation so all three rubric values (1, 2, 3)
# can appear across conditions. SD = 0.6 gives enough spread to push
# scores near the mapped boundary down to 1 or up to 3 occasionally,
# while still centering around the participant's true ability level.
NOISE_MEAN : float = 0.0
NOISE_SD   : float = 0.6

RUBRIC_MIN : int   = 1    # lowest rubric score (Needs Improvement)
RUBRIC_MAX : int   = 3    # highest rubric score (Exceeds Expectation)

# Proficiency ranges — identical to violy_simulate.py so baselines match
BEGINNER_RANGE     : tuple = (70, 80)   # P01–P05
INTERMEDIATE_RANGE : tuple = (81, 95)   # P06–P10

# Lists
participants : list = [f'P{i:02d}' for i in range(1, 11)]
conditions   : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']
skill_levels : list = ['Beginner'] * 5 + ['Intermediate'] * 5

# Rubric category labels
categories   : list = ['Rhythm', 'Pitch', 'Tempo']

# Rubric label lookup — used in printed output
rubric_label = {1: 'Needs Improvement',
                2: 'Meets Expectation',
                3: 'Exceeds Expectation'}

# =============================================================================
# LAMBDA FUNCTIONS
# =============================================================================

# Map a 0–100 proficiency score onto the 1–3 rubric scale
# 0–59  → approaching 1   (Needs Improvement)
# 60–79 → approaching 2   (Meets Expectation)
# 80–100→ approaching 3   (Exceeds Expectation)
# Formula: scale linearly from [0,100] to [1,3]
map_to_rubric = lambda score: 1 + (score / 100) * 2

# Clamp a rubric value to the integer range [1, 3]
clamp_rubric  = lambda x: int(np.clip(round(x), RUBRIC_MIN, RUBRIC_MAX))

# Return skill level label from participant index (0-based)
get_level     = lambda idx: 'Beginner' if idx < 5 else 'Intermediate'


# =============================================================================
# FUNCTIONS
# =============================================================================

def assign_baselines(participants    : list,
                     beginner_range  : tuple,
                     intermediate_range : tuple,
                     rng             : np.random.Generator) -> dict:
    """
    Assign one fixed baseline proficiency per participant.
    Uses the same seed and ranges as violy_simulate.py so the
    underlying ability of each musician is identical across both studies.

    Returns dict {participant_id: baseline_int}
    """
    baselines : dict = {}
    for i, pid in enumerate(participants):              # LOOP — one per participant
        low, high = beginner_range if i < 5 else intermediate_range
        baselines[pid] = int(rng.integers(low, high + 1))  # random int in range
    return baselines


def generate_rubric_score(baseline   : int,
                           noise_mean : float,
                           noise_sd   : float,
                           rng        : np.random.Generator) -> int:
    """
    Convert a 0–100 baseline into a 1–3 rubric score.

    Steps:
      1. Map baseline (0–100) → rubric scale (1–3) using map_to_rubric lambda
      2. Add Normal noise (mean=0, SD=0.3) — small variation, no drift
      3. Clamp and round to nearest integer in [1, 3]

    No condition-index adjustment → no adaptation effect.
    Returns an integer: 1, 2, or 3.
    """
    rubric_base = map_to_rubric(baseline)               # lambda: 0–100 → 1–3
    noise       = rng.normal(noise_mean, noise_sd)      # random variation
    return clamp_rubric(rubric_base + noise)            # lambda: clamp to [1,3]


def simulate_conductor(participants : list,
                       conditions   : list,
                       baselines    : dict,
                       noise_mean   : float,
                       noise_sd     : float,
                       rng          : np.random.Generator) -> tuple:
    """
    Simulate rubric scores for all three categories across every
    participant × condition cell (10 × 5 = 50 cells per category).

    Each category draws independently — no order/adaptation effect.

    Returns three DataFrames (rows = participants, cols = conditions):
        rhythm_df  — Rhythm Accuracy rubric scores
        pitch_df   — Pitch Accuracy rubric scores
        tempo_df   — Tempo Stability rubric scores
    """
    # One empty list per condition for each category
    rhythm_data : dict = {c: [] for c in conditions}
    pitch_data  : dict = {c: [] for c in conditions}
    tempo_data  : dict = {c: [] for c in conditions}

    for pid in participants:                            # OUTER LOOP — participants
        baseline = baselines[pid]                      # fixed ability for this musician

        for cond in conditions:                        # INNER LOOP — 5 conditions
            # Each score drawn independently → no adaptation effect
            rhythm = generate_rubric_score(baseline, noise_mean, noise_sd, rng)
            pitch  = generate_rubric_score(baseline, noise_mean, noise_sd, rng)
            tempo  = generate_rubric_score(baseline, noise_mean, noise_sd, rng)

            rhythm_data[cond].append(rhythm)           # list .append() method
            pitch_data[cond].append(pitch)
            tempo_data[cond].append(tempo)

    # Build DataFrames from populated dicts
    rhythm_df = pd.DataFrame(rhythm_data, index=participants)
    pitch_df  = pd.DataFrame(pitch_data,  index=participants)
    tempo_df  = pd.DataFrame(tempo_data,  index=participants)

    return rhythm_df, pitch_df, tempo_df               # returned as tuple


def print_grid_table(title        : str,
                     participants : list,
                     conditions   : list,
                     skill_levels : list,
                     data_df      : pd.DataFrame) -> None:
    """
    Print a 10 × 5 grid table (participants × conditions) for one category.
    B = Beginner, I = Intermediate shown next to each participant ID.
    """
    col_w   : int = 12     # width of each condition column
    id_w    : int = 14     # width of participant ID column
    total_w : int = id_w + col_w * len(conditions) + 2
    border  : str = "=" * total_w
    divider : str = "-" * total_w

    print(f"\n{border}")
    print(f"  {title}")
    print(border)

    # Header row
    header = f"  {'Participant':<{id_w}}"
    for cond in conditions:                            # LOOP — column headers
        header += f"{cond:^{col_w}}"
    print(header)
    print(divider)

    # Data rows — one per participant
    for i, pid in enumerate(participants):             # LOOP — participants
        level = skill_levels[i]
        row   = f"  {pid + ' (' + level[0] + ')':<{id_w}}"   # B/I label
        for cond in conditions:                        # LOOP — conditions
            score = data_df.loc[pid, cond]             # .loc[] DataFrame indexer
            row  += f"{score:^{col_w}}"
        print(row)

    print(border)


def print_detailed_scores(participants : list,
                          conditions   : list,
                          skill_levels : list,
                          baselines    : dict,
                          rhythm_df    : pd.DataFrame,
                          pitch_df     : pd.DataFrame,
                          tempo_df     : pd.DataFrame) -> None:
    """
    Print the full per-participant, per-condition breakdown showing
    all three rubric scores and their label for each cell.
    """
    border    : str = "=" * 72
    thin_line : str = "-" * 72

    print(f"\n{border}")
    print("  DETAILED RUBRIC SCORES PER PARTICIPANT")
    print(f"  Scale: 1 = Needs Improvement  |  2 = Meets Expectation  |  3 = Exceeds Expectation")
    print(border)

    for i, pid in enumerate(participants):             # LOOP — participants
        level    = skill_levels[i]
        baseline = baselines[pid]
        print(f"\n  Participant : {pid}  |  Level : {level}  |  Baseline : {baseline}")
        print(f"  {thin_line}")
        print(f"  {'Condition':<12} {'Rhythm':>8} {'Pitch':>8} {'Tempo':>8}  {'Composite':>10}")
        print(f"  {thin_line}")

        for cond in conditions:                        # LOOP — conditions
            r   = rhythm_df.loc[pid, cond]
            p   = pitch_df.loc[pid, cond]
            t   = tempo_df.loc[pid, cond]
            # Composite = mean of three rubric scores, rounded to 1 decimal
            comp = round((r + p + t) / 3, 1)
            print(f"  {cond:<12} {r:>8} {p:>8} {t:>8}  {comp:>10.1f}")

    print(f"\n{border}\n")


def save_conductor_csv(rhythm_df    : pd.DataFrame,
                       pitch_df     : pd.DataFrame,
                       tempo_df     : pd.DataFrame,
                       participants : list,
                       filepath     : str) -> None:
    """
    Save all three rubric score tables to a single CSV.
    Each table is prefixed with its category label in the column headers.
    Format: Participant, Rhythm_Standard, ..., Pitch_Standard, ..., Tempo_Standard, ...
    """
    out = pd.DataFrame({'Participant': participants})  # start with ID column

    # Rename and join each DataFrame — .add_prefix() is a DataFrame method
    out = pd.concat([
        out,
        rhythm_df.add_prefix('Rhythm_').reset_index(drop=True),
        pitch_df.add_prefix('Pitch_').reset_index(drop=True),
        tempo_df.add_prefix('Tempo_').reset_index(drop=True)
    ], axis=1)                                         # axis=1 = join columns

    out.to_csv(filepath, index=False)                  # .to_csv() — DataFrame method
    print(f"\n  Conductor rubric scores saved → {filepath}")


# =============================================================================
# MAIN — Run Simulation
# =============================================================================

# Single seeded generator — same seed as Violy simulation for consistency
rng = np.random.default_rng(SEED)

# Step 1 — Assign baselines (identical to violy_simulate.py)
# Reusing the same seed + same ranges reproduces the exact same baselines
baselines : dict = assign_baselines(
    participants, BEGINNER_RANGE, INTERMEDIATE_RANGE, rng
)

# Step 2 — Simulate all rubric scores
rhythm_df, pitch_df, tempo_df = simulate_conductor(
    participants, conditions, baselines, NOISE_MEAN, NOISE_SD, rng
)

# Step 3 — Compute composite rubric score DataFrame
# Composite = mean of Rhythm + Pitch + Tempo per cell, rounded to 1 decimal
composite_data : dict = {}
for cond in conditions:                                # LOOP — conditions
    composite_data[cond] = [
        round((rhythm_df.loc[pid, cond] +
               pitch_df.loc[pid, cond] +
               tempo_df.loc[pid, cond]) / 3, 1)
        for pid in participants                        # list comprehension
    ]
composite_df = pd.DataFrame(composite_data, index=participants)

# ── PRINT: Baselines ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  CONDUCTOR ASSESSMENT — PARTICIPANT BASELINES")
print("  (Reused from Violy simulation, seed = 42)")
print("=" * 60)
print(f"  {'Participant':<14} {'Level':<14} {'Baseline':>8}  {'Mapped Rubric':>14}")
print("-" * 60)
for i, pid in enumerate(participants):                 # LOOP
    base        = baselines[pid]
    mapped      = round(map_to_rubric(base), 2)        # lambda: show mapped value
    print(f"  {pid:<14} {skill_levels[i]:<14} {base:>8}  {mapped:>14.2f}")

# ── PRINT: Detailed per-participant scores ────────────────────────────────────
print_detailed_scores(
    participants, conditions, skill_levels,
    baselines, rhythm_df, pitch_df, tempo_df
)

# ── PRINT: Rhythm Accuracy grid table ────────────────────────────────────────
print_grid_table(
    title        = 'RHYTHM ACCURACY  (Rubric: 1 = Needs Improvement, 2 = Meets Expectation, 3 = Exceeds Expectation)',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = rhythm_df
)

# ── PRINT: Pitch Accuracy grid table ─────────────────────────────────────────
print_grid_table(
    title        = 'PITCH ACCURACY  (Rubric: 1 = Needs Improvement, 2 = Meets Expectation, 3 = Exceeds Expectation)',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = pitch_df
)

# ── PRINT: Tempo Stability grid table ────────────────────────────────────────
print_grid_table(
    title        = 'TEMPO STABILITY  (Rubric: 1 = Needs Improvement, 2 = Meets Expectation, 3 = Exceeds Expectation)',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = tempo_df
)

# ── PRINT: Composite rubric score grid table ──────────────────────────────────
print_grid_table(
    title        = 'COMPOSITE RUBRIC SCORE  (Mean of Rhythm + Pitch + Tempo)',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = composite_df
)

# ── SAVE CSV ──────────────────────────────────────────────────────────────────
save_conductor_csv(rhythm_df, pitch_df, tempo_df, participants, FILE_PATH)
print()

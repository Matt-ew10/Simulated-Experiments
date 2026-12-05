# =============================================================================
#  Violy_Code.py
#  Musical Performance Data Generator
#
#  This file contains the complete code that generated the data stored
#  in Data/violy.csv.
#
#  Experiment Context:
#    - 10 virtual musicians assessed under 5 experimental conditions:
#      Standard, Digital, Contrast, Layout, and Color
#    - P01–P05  : Beginner      (baseline proficiency range: 70–80)
#    - P06–P10  : Intermediate  (baseline proficiency range: 81–95)
#    - Each participant has ONE fixed baseline ability assigned at the
#      start and maintained across all five conditions
#    - No systematic adaptation effects across conditions — every
#      condition draws independently from the same baseline using
#      identical noise parameters, so condition order has no influence
#    - Rhythm accuracy and pitch accuracy scores are generated separately
#      using normally distributed random variation (mean = 0, SD = 4)
#      added to the participant's baseline, then clamped to [0, 100]
#    - Composite score = round((rhythm + pitch) / 2) — integer
#    - Fixed random seed of 42 ensures full reproducibility
#    - Composite scores are saved to Data/violy.csv
# =============================================================================


# =============================================================================
# STEP 1 — LIBRARIES
# =============================================================================

import pandas as pd        # tabular data (DataFrames)
import numpy as np         # numerical operations and random number generation


# =============================================================================
# STEP 2 — VARIABLES & DATA TYPES
# =============================================================================

# str — file path where composite scores are saved
FILE_PATH : str = 'Data/violy.csv'

# int — fixed random seed for reproducibility
SEED : int = 42

# float — noise parameters (mean = 0, SD = 4 → no drift, only random spread)
NOISE_MEAN : float = 0.0
NOISE_SD   : float = 4.0

# float — score boundaries
SCORE_MIN : float = 0.0
SCORE_MAX : float = 100.0

# list — 10 participant IDs generated with a list comprehension
# f'P{i:02d}' formats each number with a leading zero: P01, P02, ... P10
participants : list = [f'P{i:02d}' for i in range(1, 11)]

# list — five experimental conditions
conditions : list = ['Standard', 'Digital', 'Contrast', 'Layout', 'Color']

# list — skill level label for each participant (index 0–4 = Beginner, 5–9 = Intermediate)
skill_levels : list = ['Beginner'] * 5 + ['Intermediate'] * 5

# tuple — proficiency ranges per group (immutable: these boundaries never change)
BEGINNER_RANGE     : tuple = (70, 80)
INTERMEDIATE_RANGE : tuple = (81, 95)


# =============================================================================
# STEP 3 — LAMBDA FUNCTIONS
# =============================================================================

# Clamp a score to [0, 100] and return as integer (rhythm and pitch)
clamp = lambda x: int(round(float(np.clip(x, SCORE_MIN, SCORE_MAX))))

# Return skill level label from a 0-based participant index
get_level = lambda idx: 'Beginner' if idx < 5 else 'Intermediate'


# =============================================================================
# STEP 4 — FUNCTIONS
# =============================================================================

def assign_baselines(participants    : list,
                     beginner_range  : tuple,
                     intermediate_range : tuple,
                     rng             : np.random.Generator) -> dict:
    """
    Randomly assign one baseline proficiency score to each participant.
    This baseline is fixed and carried into every experimental condition
    — it represents the participant's underlying ability before any
    condition-specific variation is applied.

    Parameters
    ----------
    participants       : list of participant ID strings
    beginner_range     : (low, high) int tuple for P01–P05
    intermediate_range : (low, high) int tuple for P06–P10
    rng                : NumPy random generator (seeded)

    Returns
    -------
    dict  {participant_id: baseline_score}
    """
    baselines : dict = {}

    for i, pid in enumerate(participants):              # LOOP — one baseline per participant
        low, high = beginner_range if i < 5 else intermediate_range
        baselines[pid] = int(rng.integers(low, high + 1))   # random int in [low, high]

    return baselines


def generate_score(baseline   : int,
                   noise_mean : float,
                   noise_sd   : float,
                   rng        : np.random.Generator) -> float:
    """
    Generate one performance score (rhythm or pitch accuracy) by adding
    normally distributed noise to the participant's baseline.

    Formula:  score = clamp( baseline + Normal(noise_mean, noise_sd) )

    No condition-index weighting is applied, so there is no systematic
    adaptation or learning effect across conditions.

    Returns a float score (1 decimal place) in [0, 100].
    """
    noise = rng.normal(noise_mean, noise_sd)
    return clamp(baseline + noise)              # integer rhythm/pitch score


def simulate_performance(participants : list,
                         conditions   : list,
                         baselines    : dict,
                         noise_mean   : float,
                         noise_sd     : float,
                         rng          : np.random.Generator) -> tuple:
    """
    Simulate rhythm accuracy, pitch accuracy, and composite scores for
    every participant × condition combination (10 × 5 = 50 cells each).

    Each condition is drawn independently using the same parameters —
    no order effect, no adaptation effect.

    Returns
    -------
    tuple of three Pandas DataFrames (rows = participants, cols = conditions):
        rhythm_df    — rhythm accuracy scores
        pitch_df     — pitch accuracy scores
        composite_df — integer average of rhythm and pitch
    """
    # dict — one list per condition; lists grow as scores are appended
    rhythm_data    : dict = {c: [] for c in conditions}
    pitch_data     : dict = {c: [] for c in conditions}
    composite_data : dict = {c: [] for c in conditions}

    for pid in participants:                     # OUTER LOOP — 10 participants
        baseline = baselines[pid]               # fixed ability for this participant

        for cond in conditions:                 # INNER LOOP — 5 conditions (independent)
            rhythm    = generate_score(baseline, noise_mean, noise_sd, rng)
            pitch     = generate_score(baseline, noise_mean, noise_sd, rng)
            composite = round((rhythm + pitch) / 2, 1)

            rhythm_data[cond].append(rhythm)        # list .append() method
            pitch_data[cond].append(pitch)
            composite_data[cond].append(composite)

    # Build DataFrames from the populated dicts
    rhythm_df    = pd.DataFrame(rhythm_data,    index=participants)
    pitch_df     = pd.DataFrame(pitch_data,     index=participants)
    composite_df = pd.DataFrame(composite_data, index=participants)

    return rhythm_df, pitch_df, composite_df    # return as a tuple


def print_detailed_scores(participants  : list,
                          conditions    : list,
                          skill_levels  : list,
                          baselines     : dict,
                          rhythm_df     : pd.DataFrame,
                          pitch_df      : pd.DataFrame,
                          composite_df  : pd.DataFrame) -> None:
    """
    Print a per-participant breakdown showing rhythm, pitch, and composite
    scores for each of the five conditions.
    """
    border    = "=" * 72
    thin_line = "-" * 72

    print(f"\n{border}")
    print("  DETAILED SCORES PER PARTICIPANT  (Rhythm | Pitch | Composite)")
    print(border)

    for i, pid in enumerate(participants):              # LOOP — participants
        level    = skill_levels[i]
        baseline = baselines[pid]

        print(f"\n  Participant : {pid}  |  Level : {level}  |  Baseline : {baseline}")
        print(f"  {thin_line}")
        print(f"  {'Condition':<12} {'Rhythm':>8} {'Pitch':>8} {'Composite':>10}")
        print(f"  {thin_line}")

        for cond in conditions:                         # LOOP — conditions
            r = rhythm_df.loc[pid, cond]               # .loc[] DataFrame indexer
            p = pitch_df.loc[pid, cond]
            c = composite_df.loc[pid, cond]
            print(f"  {cond:<12} {r:>8} {p:>8} {c:>10}")

    print(f"\n{border}\n")


def print_rhythm_pitch_grid(participants : list,
                             conditions  : list,
                             skill_levels: list,
                             rhythm_df   : pd.DataFrame,
                             pitch_df    : pd.DataFrame) -> None:
    """
    Print a 10 × 5 grid table where each cell contains both the rhythm
    and pitch accuracy scores in the format  R:xx / P:xx.
    Rows = participants, Columns = conditions.
    """
    cell_w  = 14
    id_w    = 16
    total_w = id_w + cell_w * len(conditions) + 2
    border  = "=" * total_w
    divider = "-" * total_w

    print(f"\n{border}")
    print("  RHYTHM & PITCH ACCURACY TABLE  (R = Rhythm, P = Pitch)")
    print(border)

    # Header row
    header = f"  {'Participant':<{id_w}}"
    for cond in conditions:                             # LOOP — column headers
        header += f"{cond:^{cell_w}}"
    print(header)
    print(divider)

    # Data rows
    for i, pid in enumerate(participants):              # LOOP — participants
        level = skill_levels[i]
        row   = f"  {pid + ' (' + level[0] + ')':<{id_w}}"   # B = Beginner, I = Intermediate
        for cond in conditions:                         # LOOP — conditions
            r    = rhythm_df.loc[pid, cond]
            p    = pitch_df.loc[pid, cond]
            cell = f"R:{r} / P:{p}"
            row += f"{cell:^{cell_w}}"
        print(row)

    print(border)


def print_grid_table(title        : str,
                     participants : list,
                     conditions   : list,
                     skill_levels : list,
                     data_df      : pd.DataFrame) -> None:
    """
    Print a generic 10 × 5 grid table for a single score type
    (composite, rhythm-only, or pitch-only).
    """
    col_w   = max(len(c) for c in conditions) + 4
    id_w    = 14
    border  = "=" * (id_w + col_w * len(conditions) + 4)
    divider = "-" * (id_w + col_w * len(conditions) + 4)

    print(f"\n{border}")
    print(f"  {title}")
    print(border)

    # Header row
    header = f"  {'Participant':<{id_w}}"
    for cond in conditions:                             # LOOP — column headers
        header += f"{cond:>{col_w}}"
    print(header)
    print(divider)

    # Data rows
    for i, pid in enumerate(participants):              # LOOP — participants
        level = skill_levels[i]
        row   = f"  {pid + ' (' + level[0] + ')':<{id_w}}"
        for cond in conditions:                         # LOOP — conditions
            row += f"{data_df.loc[pid, cond]:>{col_w}}"
        print(row)

    print(border)


def save_composite_csv(composite_df : pd.DataFrame,
                       participants : list,
                       filepath     : str) -> None:
    """
    Save the composite score DataFrame to a CSV file.
    Inserts a 'Participant' column as the first column before writing.
    """
    out = composite_df.copy()                   # .copy() — DataFrame method
    out.insert(0, 'Participant', participants)   # .insert() — DataFrame method
    out.to_csv(filepath, index=False)           # .to_csv() — DataFrame method
    print(f"\n  Composite scores saved → {filepath}")


# =============================================================================
# STEP 5 — MAIN: RUN THE SIMULATION
# =============================================================================

# Seed the random number generator once — all draws below use this generator
# Using the same seed (42) always produces the exact same dataset
rng = np.random.default_rng(SEED)

# --- Assign baselines --------------------------------------------------------
# Each participant receives one baseline score that does not change across
# conditions. This models a musician's fixed underlying proficiency level.
baselines : dict = assign_baselines(
    participants, BEGINNER_RANGE, INTERMEDIATE_RANGE, rng
)

# --- Simulate all scores -----------------------------------------------------
# Returns three DataFrames: rhythm, pitch, and composite
# No adaptation effect: each of the 50 cells is drawn independently
rhythm_df, pitch_df, composite_df = simulate_performance(
    participants, conditions, baselines, NOISE_MEAN, NOISE_SD, rng
)

# --- Print baseline summary --------------------------------------------------
print("\n" + "=" * 55)
print("  PARTICIPANT BASELINES  (seed = 42, no adaptation effect)")
print("=" * 55)
print(f"  {'Participant':<14} {'Level':<14} {'Baseline':>8}")
print("-" * 55)
for i, pid in enumerate(participants):                  # LOOP
    print(f"  {pid:<14} {skill_levels[i]:<14} {baselines[pid]:>8}")

# --- Print detailed scores (per participant, per condition) ------------------
print_detailed_scores(
    participants, conditions, skill_levels,
    baselines, rhythm_df, pitch_df, composite_df
)

# --- Print Rhythm & Pitch combined grid table --------------------------------
print_rhythm_pitch_grid(
    participants, conditions, skill_levels, rhythm_df, pitch_df
)

# --- Print Composite score grid table ----------------------------------------
print_grid_table(
    title        = 'COMPOSITE SCORE TABLE  (integer averages of Rhythm & Pitch)',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = composite_df
)

# --- Print Rhythm-only grid table --------------------------------------------
print_grid_table(
    title        = 'RHYTHM ACCURACY TABLE',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = rhythm_df
)

# --- Print Pitch-only grid table ---------------------------------------------
print_grid_table(
    title        = 'PITCH ACCURACY TABLE',
    participants = participants,
    conditions   = conditions,
    skill_levels = skill_levels,
    data_df      = pitch_df
)

# --- Save composite scores to CSV --------------------------------------------
save_composite_csv(composite_df, participants, FILE_PATH)
print()

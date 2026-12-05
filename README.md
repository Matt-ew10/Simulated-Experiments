# Musical Performance Simulation & Statistical Analysis

A Python-based research project that simulates musical performance data for virtual musicians across five experimental conditions and analyzes the results using non-parametric statistical tests, descriptive statistics, and Monte Carlo sensitivity analysis.

---

## Project Overview

This project consists of two parallel simulation studies:

### Violy Assessment
Simulates **rhythm accuracy** and **pitch accuracy** scores (0–100 scale) for 10 virtual musicians across 5 experimental conditions. Composite scores are computed as the average of rhythm and pitch.

### Conductor Rubric Assessment
Simulates a **three-category rubric** (Rhythm Accuracy, Pitch Accuracy, Tempo Stability) scored on a 1–3 scale for the same 10 musicians and 5 conditions. Baselines are reused directly from the Violy simulation.

---

## Participants

| Group | Participants | Baseline Proficiency |
|---|---|---|
| Beginner | P01 – P05 | 70 – 80 |
| Intermediate | P06 – P10 | 81 – 95 |

---

## Experimental Conditions

| Condition | Role |
|---|---|
| Standard | Control (unchanged across all analyses) |
| Digital | Experimental |
| Contrast | Experimental |
| Layout | Experimental |
| Color | Experimental |

---

## Key Design Decisions

- **Fixed random seed = 42** — guarantees full reproducibility across every file
- **No systematic adaptation effects** — each condition draws independently from the same baseline; condition order has no influence
- **Normal distribution noise** — Violy uses SD = 4 (0–100 scale); Conductor uses SD = 0.6 (1–3 scale)
- **Composite score** — Violy: mean of rhythm + pitch; Conductor: mean of Rhythm + Pitch + Tempo

---

## File Structure

```
├── Data/
│   ├── violy.csv                              Violy composite scores (10 × 5)
│   ├── Conductor.csv                          Conductor rubric scores (all categories)
│   ├── monte_carlo_results.csv                Violy Monte Carlo results
│   ├── monte_carlo_conductor_results.csv      Conductor Monte Carlo results
│   ├── violy_sample_sensitivity.csv           Violy sample sensitivity results
│   ├── conductor_rubric_sample_sensitivity.csv Conductor sample sensitivity results
│   ├── monte_carlo_plot.png                   Violy Monte Carlo line graph
│   ├── monte_carlo_conductor_plot.png         Conductor Monte Carlo line graph
│   ├── violy_sample_sensitivity_plot.png      Violy sample sensitivity plot
│   └── conductor_rubric_sample_sensitivity_plot.png  Conductor sensitivity plot
│
├── Violy_simulated_assessment_Final_Test.py   Violy data generation (saves violy.csv)
├── Conductor_simulated_experiment.py          Conductor rubric data generation
│
├── Friedman Test Project for Violy.py         Friedman Test on violy.csv
├── Wilcoxon Test violy.py                     Wilcoxon post-hoc for Violy
├── DescriptiveStatistics_violy.py             Descriptive stats & paired differences
│
├── Friedman Test Project for Rubric.py        Friedman Test + Holm correction (Conductor)
├── Wilcoxon_Test_conductor.py                 Wilcoxon post-hoc for Conductor
├── DescriptiveStatistics_conductor.py         Descriptive stats for Conductor rubric
│
├── monte_carlo_analysis_violy.py              Monte Carlo power analysis (Violy)
├── monte_carlo_analysis_conductor.py          Monte Carlo power analysis (Conductor)
│
├── Violy_Sample_Sensitivity.py                Sample size sensitivity (Violy)
└── Conductor_Rubric_Sample_Sensitivity.py     Sample size sensitivity (Conductor)
```

---

## How to Run

### Step 1 — Generate Data
Run the simulations first to populate the CSV files:
```bash
python3 "Violy_simulated_assessment_Final_Test.py"
python3 "Conductor_simulated_experiment.py"
```

### Step 2 — Statistical Analysis
```bash
python3 "Friedman Test Project for Violy.py"     # Runs Wilcoxon automatically if p < 0.05
python3 DescriptiveStatistics_violy.py

python3 "Friedman Test Project for Rubric.py"    # Runs Wilcoxon automatically if significant after Holm
python3 DescriptiveStatistics_conductor.py
```

### Step 3 — Monte Carlo Analysis
```bash
python3 monte_carlo_analysis_violy.py
python3 monte_carlo_analysis_conductor.py
```

### Step 4 — Sample Sensitivity Analysis
```bash
python3 Violy_Sample_Sensitivity.py
python3 Conductor_Rubric_Sample_Sensitivity.py
```

---

## Statistical Methods

| Method | Purpose | File |
|---|---|---|
| **Friedman Test** | Non-parametric repeated measures test across 5 conditions | Friedman Test Project files |
| **Holm-Bonferroni Correction** | Controls family-wise error rate across multiple Friedman tests | Friedman Test Project for Rubric.py |
| **Wilcoxon Signed-Rank Test** | Pairwise post-hoc comparisons after significant Friedman result | Wilcoxon files |
| **Descriptive Statistics** | Mean, SD, median, CV, paired differences, 95% CI | DescriptiveStatistics files |
| **Monte Carlo Analysis** | Estimates statistical power and false-positive rate | monte_carlo files |
| **Sample Sensitivity Analysis** | Finds smallest N achieving ≥80% power across all effects | Sample Sensitivity files |

---

## Key Findings

### Violy Monte Carlo
- False-positive rates: 3.1–4.6% across all noise levels (close to expected 5%)
- At SD = 2: N = 40 is the smallest sample achieving ≥80% power across all effects
- At SD = 4, 6, 8: no sample size up to 50 achieves 80% power for the smallest effect (1 point)

### Conductor Monte Carlo (after Holm correction)
- False-positive rates: 0.4–1.0% (Holm correction is conservative)
- At SD = 0.3: power reaches 83–87% at a 0.5-point effect
- At SD = 0.6 (original simulation noise): power only reaches 13–15% at maximum effect
- Rhythm, Pitch, and Tempo show nearly identical power curves

---

## Requirements

```
numpy
pandas
scipy
statsmodels
matplotlib
seaborn
```

Install with:
```bash
pip install numpy pandas scipy statsmodels matplotlib seaborn
```

---

## Reproducibility

All results are fully reproducible. Every file uses:
```python
rng = np.random.default_rng(42)
```
Running any file multiple times will always produce identical output.

---

## Authors

Research project developed in Python using Kiro IDE.

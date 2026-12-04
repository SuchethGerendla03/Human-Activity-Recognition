# Does smartphone activity recognition survive the real world?

**Robustness of activity classifiers to phone orientation, sampling rate and sensor quality, and whether training on simulated degradations helps.**

> The full write-up, with methods, all results and discussion, is in **[REPORT.md](REPORT.md)**
> (also as a PDF: [REPORT.pdf](REPORT.pdf)).

---

## Contents

1. [What this project is about](#1-what-this-project-is-about)
2. [Key findings](#2-key-findings)
3. [Repository layout](#3-repository-layout)
4. [Setup](#4-setup)
5. [Getting the data](#5-getting-the-data)
6. [Running the pipeline](#6-running-the-pipeline)
7. [How the pipeline works](#7-how-the-pipeline-works)
8. [Output files](#8-output-files)
9. [Results at a glance](#9-results-at-a-glance)
10. [Reproducibility](#10-reproducibility)
11. [Extending the project](#11-extending-the-project)
12. [Limitations](#12-limitations)
13. [References](#13-references)

---

## 1. What this project is about

Smartphone human activity recognition (HAR) models are usually trained and tested on data from a single lab
setup: one phone model, strapped to the waist in a fixed orientation, sampling at 50 Hz. A deployed model sees
something different:

| Lab assumption | What happens in the real world | How we simulate it |
|---|---|---|
| Phone always held in the same orientation | Phone in a pocket, bag or hand, at any angle | **Rotation**: a fixed 3-D rotation of the sensor axes |
| Sensors sampled at 50 Hz | The OS lowers the sampling rate to save battery | **Sampling rate**: anti-alias filter and downsample to 25–5 Hz |
| A good, calibrated sensor | Cheap MEMS sensors with gain/bias errors, noise and limited range | **Cheap sensor**: gain error, bias, white noise, clipping |

We ask two research questions:

- **Q1: How much accuracy do classifiers of increasing complexity lose when deployment conditions differ from the lab?** Which condition hurts most, and why?
- **Q2: Can the loss be recovered by training on *simulated* degradations?** Does that require knowing the condition and its severity in advance, and does it help with a condition that was *not* simulated? The last part is our stand-in, without real deployment data, for "will a model trained on simulated conditions work in the real world?"

Following the corruption-robustness approach from image classification (Hendrycks & Dietterich, 2019), we apply
**3 degradations × 5 severity levels** to the **raw** sensor signals, *before* any filtering or feature extraction,
so every degraded recording goes through the full pipeline exactly as data from a deployed phone would.

We compare three models of increasing complexity:

| Complexity | Model | Why |
|---|---|---|
| Simple | Multinomial **logistic regression** (L2) | Linear decision boundaries |
| Medium | **SVM** with RBF kernel | Non-linear, distance-based |
| Complex | **LightGBM** (gradient-boosted trees) | Strong on tabular data, axis-aligned splits |

Data: the raw recordings of the UCI
[Smartphone-Based Recognition of Human Activities and Postural Transitions](https://archive.ics.uci.edu/dataset/341)
dataset (30 volunteers, Samsung Galaxy S II on the waist, accelerometer and gyroscope at 50 Hz). We build the
clean, windowed feature dataset ourselves from the raw signals.

## 2. Key findings

1. **In the lab, complexity buys little.** All three models reach 94–96 % accuracy on clean data
   (LR 94.2 %, SVM 94.4 %, LightGBM 95.6 %). Almost all errors are sitting vs standing.
2. **Phone orientation is by far the most damaging condition.** A 15° tilt costs 3–5 points, 45° costs
   18–22 points, and at 90–180° accuracy falls to 28–49 %. Static postures are recognised from the direction of
   gravity in the phone's frame, and rotation scrambles exactly that.
3. **The best model in the lab is the least robust.** LightGBM is best on clean data but worst under strong
   rotation (27.6 % at 180°, barely above chance at 16.7 %). The SVM degrades most gracefully.
4. **Lower sampling rates mainly break walking**, which is mistaken for walking upstairs (91 % of walking windows at
   5 Hz for the SVM). Realistic cheap-sensor faults (levels 1–2) are almost harmless.
5. **Training on a random mix of simulated degradations recovers most of the loss** without knowing the
   condition: +8.7 (LR), +8.4 (SVM) and +13.0 (LightGBM) points averaged over all 15 degraded test sets.
   LightGBM at 5 Hz goes from 71.1 % to 94.9 %.
6. **Part of the rotation loss cannot be recovered.** Even training at the exact test angle stalls at 70–80 % for
   90–180°: when the orientation is unknown, a motionless window says little about posture.
7. **Simulating some conditions does not protect against unsimulated ones, and can hurt.** Models trained on the
   other two degradations did *worse* than clean-trained models on the held-out sampling factor (−4 to −7 points,
   worse in all 10 folds) and on sensor faults (−2 to −12 points).

![Accuracy of clean-trained models under each degradation](figures/fig1_degradation_curves.png)

*Clean-trained models tested under each degradation (mean ± sd over 10 subject-grouped folds; dotted line = chance).*

## 3. Repository layout

```
.
├── README.md                 this file
├── REPORT.md                 full project report (methods, results, discussion)
├── REPORT.pdf                the same report as a PDF
├── requirements.txt          pinned package versions used for the reported results
├── .gitignore                keeps data/ and system files out of the repository
│
├── config.py                 shared settings: paths, seed, window size, degradation levels, training sets
├── preprocess.py             raw signals -> filtered signals -> 2.56 s windows -> 111 features
├── degrade.py                the three simulated degradations (rotation, sampling, sensor)
├── build_datasets.py         STEP 1: builds the clean dataset + 15 degraded versions
├── models.py                 the three classifiers and their hyperparameter grids
├── evaluation.py             subject-grouped CV splits, grid search, metrics (written from scratch)
├── run_experiments.py        STEP 2: 300 nested cross-validation runs
├── make_tables.py            STEP 3: summary tables
├── make_figures.py           STEP 4: figures 1-5
├── pilot_grids.py            optional: the pilot study used to choose the hyperparameter grids
│
├── results/                  raw experiment outputs (provided, regenerated by step 2)
│   ├── results.csv           one row per (model, training set, fold, test version): 4,800 rows
│   ├── confusion.csv         confusion-matrix counts for the same 4,800 combinations
│   ├── folds.csv             which subjects are in which outer fold
│   └── pilot_scores.csv      inner-CV scores of the wide pilot grids
├── tables/                   summary tables (provided, regenerated by step 3)
├── figures/                  figures as .png and .pdf (provided, regenerated by step 4)
│
└── data/                     NOT in the repository (see "Getting the data")
    ├── raw/                  the UCI raw recordings (you download these)
    └── datasets/             the 16 generated feature tables (created by step 1, ~340 MB)
```

The `data/` folder is excluded from version control (`.gitignore`): the raw data belongs to UCI, and the generated
feature tables are ~22 MB each and can be rebuilt in seconds.

## 4. Setup

Python **3.11** with these packages (the versions used for the reported results are pinned in
`requirements.txt`):

| Package | Version | Used for |
|---|---|---|
| numpy | 2.4.6 | arrays, random numbers |
| scipy | 1.17.1 | filtering, decimation, rotations, skewness/kurtosis |
| pandas | 3.0.6 | tables and CSV files |
| scikit-learn | 1.9.1 | logistic regression and SVM models only |
| lightgbm | 4.7.0 | gradient-boosted trees |
| matplotlib | 3.11.2 | figures |

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## 5. Getting the data

The raw data is not included in this repository.

1. Download the **Smartphone-Based Recognition of Human Activities and Postural Transitions** dataset from
   <https://archive.ics.uci.edu/dataset/341> and unzip it.
2. Inside this repository, create the folder `data/raw/`.
3. Copy the **contents** of the dataset's `RawData` folder into `data/raw/`, so that these files exist:

```
data/raw/labels.txt
data/raw/acc_exp01_user01.txt
data/raw/gyro_exp01_user01.txt
...                                  (122 acc_/gyro_ files in total: 61 experiments x 2 sensors)
```

What the raw files contain:

- `acc_expXX_userYY.txt`: total acceleration in **g**, 3 columns (X, Y, Z), one row per reading at 50 Hz.
- `gyro_expXX_userYY.txt`: angular velocity in **rad/s**, 3 columns, same timing.
- `labels.txt`: one row per labelled segment: `experiment, user, activity, start_row, end_row`. Activities 1–6
  are the basic activities we use (walking, upstairs, downstairs, sitting, standing, laying); 7–12 are postural
  transitions (e.g. sit-to-stand), which we leave out.

## 6. Running the pipeline

Run these from the repository root, in this order:

| Step | Command | What it does | Time* |
|---|---|---|---|
| 1 | `python build_datasets.py` | Raw data → 16 feature tables in `data/datasets/` | ~15 s |
| 2 | `python run_experiments.py` | 300 nested-CV runs → `results/` | ~15 min |
| 3 | `python make_tables.py` | `results/` → `tables/` | ~30 s |
| 4 | `python make_figures.py` | `results/` → `figures/` | ~5 s |
| (opt.) | `python pilot_grids.py` | Re-runs the pilot that chose the hyperparameter grids | ~12 min |

\*On a 12-core laptop. All scripts use every available core.

```bash
python build_datasets.py
```

```bash
python run_experiments.py
```

```bash
python make_tables.py
```

```bash
python make_figures.py
```

Dependencies between steps:

- `make_figures.py` needs only `results/`, which is already in the repository, so you can regenerate the figures
  without downloading any data.
- `make_tables.py` also needs `data/datasets/` (step 1), because the feature-importance table retrains one
  LightGBM model per training set.
- `run_experiments.py` and `pilot_grids.py` need `data/datasets/`.

`build_datasets.py` prints a sanity check when it finishes:

```
16 datasets x 10411 windows x 111 features, 30 subjects, missing values: 0
```

## 7. How the pipeline works

```mermaid
flowchart LR
    A["Raw acc + gyro<br/>50 Hz, per recording"] --> B["Degradation<br/>(none / rotation /<br/>sampling / sensor)"]
    B --> C["Noise filter<br/>median(3) + Butterworth 20 Hz"]
    C --> D["Gravity split<br/>Butterworth 0.3 Hz"]
    D --> E["Windows<br/>128 readings, 50% overlap"]
    E --> F["111 features<br/>per window"]
    F --> G["16 dataset versions<br/>(identical rows)"]
    G --> H["Training sets<br/>clean / mixed / without-X / rotation-k"]
    H --> I["Nested subject-grouped CV<br/>LR, SVM, LightGBM"]
    I --> J["Test on all 16 versions<br/>of held-out subjects"]
```

### 7.1 Preprocessing (`preprocess.py`)

A re-implementation of the pipeline of Anguita et al. (2013), applied to each recording separately:

1. **Noise removal**: median filter of size 3, then a 3rd-order Butterworth low-pass at 20 Hz.
2. **Gravity separation**: a 3rd-order Butterworth low-pass at 0.3 Hz of the accelerometer gives the *gravity*
   component; *body acceleration* = total acceleration − gravity.
   All filters are zero-phase (`sosfiltfilt`), so they do not shift the signal in time.
3. **Windowing**: windows of 128 readings (2.56 s) with a step of 64 (50 % overlap). A window is kept only if it
   lies completely inside one labelled segment of one of the 6 basic activities.

This gives **10,411 windows from 30 subjects** (61 recordings; 284–413 windows per subject):

| Walking | Upstairs | Downstairs | Sitting | Standing | Laying |
|---|---|---|---|---|---|
| 1,722 | 1,544 | 1,407 | 1,801 | 1,979 | 1,958 |

### 7.2 Features (`preprocess.py`)

From each window we derive **11 signals**: body acceleration X/Y/Z, gravity X/Y/Z, angular velocity X/Y/Z, and
the orientation-free magnitudes of body acceleration and angular velocity. From these we compute **111 features**:

| Group | Statistics | Count |
|---|---|---|
| Time domain | mean, standard deviation, min, max, median, IQR, energy, skewness, kurtosis, mean-crossing rate | 81 |
| Axis correlations | X-Y, X-Z, Y-Z correlation of body acceleration and of angular velocity | 6 |
| Frequency domain (FFT) | dominant frequency, spectral centroid (mean frequency), normalised spectral entropy, for the 8 non-gravity signals | 24 |

Not every statistic is computed for every signal. The 111 features are what remains after a **label-free pruning**
step that removed features uninformative by construction (e.g. the mean of body acceleration, which is ≈ 0 after
gravity removal; skewness, kurtosis and crossing rate of the near-constant gravity signal) and near-duplicates
(|r| > 0.98). The exact list is in `TIME_FEATURES` in `preprocess.py`. Features are stored **unscaled**;
standardisation is fit on each training split only.

### 7.3 Simulated degradations (`degrade.py`, `config.py`)

Each degradation acts on the raw 50 Hz accelerometer and gyroscope signals of a **whole recording**:

- **Rotation (phone orientation).** One fixed 3-D rotation per recording, by the level's angle about a random
  axis, applied to both sensors with the same matrix: `acc' = R·acc`, `gyro' = R·gyro`.
- **Sampling rate.** `scipy.signal.decimate` (zero-phase IIR anti-alias filter, then keep every k-th reading),
  which is what a sensor run at a lower output rate does. The signal is then linearly interpolated back onto the
  50 Hz grid, so windows and features stay identical in shape.
- **Cheap sensor.** Per axis: `y = x·(1 + σ_gain·g) + σ_bias·b + σ_noise·ε`, then clipping to ±c, where the gain
  error `g` and bias `b` are drawn once per recording and the noise `ε` on every reading.

| Level | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **Rotation** angle | 15° | 30° | 45° | 90° | 180° |
| **Sampling** rate (keep every k-th) | 25 Hz (k=2) | 16.7 Hz (k=3) | 12.5 Hz (k=4) | 10 Hz (k=5) | 5 Hz (k=10) |
| **Sensor** noise sd (acc g / gyro rad/s) | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 |
| **Sensor** bias sd (acc g / gyro rad/s) | 0.02 | 0.05 | 0.10 | 0.20 | 0.40 |
| **Sensor** gain-error sd | 1 % | 2 % | 5 % | 10 % | 20 % |
| **Sensor** clipping (acc / gyro) | none | none | none | ±1.5 g / ±4.36 rad/s | ±1.25 g / ±2.18 rad/s |

Sensor levels 1–2 are of the order of consumer MEMS tolerances; levels 3–5 are stress tests. (The original phone
already saturates at ±2 g.)

Random draws (rotation axis, gain, bias, noise) are **seeded per recording and shared by all levels**, so two
levels of the same factor differ only in severity. Window positions depend only on the labels, so **all 16
versions have identical rows**: row *i* is the same 2.56 s of the same person in every file. This lets training
sets mix versions window by window.

### 7.4 Training sets (`config.py`)

Each model is trained on one of 10 training sets and **always tested on all 16 versions** of the held-out subjects.

| Name | Training windows drawn from | Used for |
|---|---|---|
| `clean` | clean version only | S1 (clean test) and S2 (degraded tests) |
| `mixed` | all 16 versions, one chosen uniformly at random per window | S3a: recover the loss without knowing the condition |
| `without_rotation` | clean + sampling + sensor versions | S3b: is robustness to an *unsimulated* factor gained? |
| `without_sampling` | clean + rotation + sensor versions | S3b |
| `without_sensor` | clean + rotation + sampling versions | S3b |
| `rotation_1` … `rotation_5` | the rotation version of that level only | S3c: train at one rotation strength, test at all |

Mixed training sets take each window in **one** version (no duplicates), so they are the same size as the clean
set: any difference comes from *what* the model sees, not *how much*.

### 7.5 Models (`models.py`)

| Model | Library | Fixed settings | Tuned grid |
|---|---|---|---|
| Logistic regression | scikit-learn `LogisticRegression` | L2 penalty, `max_iter=5000` | C ∈ {0.01, 10, 10⁴} |
| SVM | scikit-learn `SVC` | RBF kernel, one-vs-one | C ∈ {1, 10, 100} × γ ∈ {0.001, 0.003, 0.01} |
| LightGBM | `LGBMClassifier` | 300 rounds, 16 leaves (300 × 6 classes = 1,800 trees) | learning rate ∈ {0.1, 0.3, 1.0} |

The grids were chosen by a pilot study (`pilot_grids.py`) on **inner-CV scores only** (never test subjects): wide
grids were scored on outer folds 0–1 for every training set, and the 3-value grids are centred on the settings that
usually won. For LightGBM the number of leaves made little difference, so it is fixed at 16 and the learning rate
is tuned instead.

### 7.6 Evaluation (`evaluation.py`, `run_experiments.py`)

Cross-validation, tuning and all metrics are **our own code**; libraries only provide the models.

- **Subject-grouped splits.** Every window of a subject is on the same side of every split. Overlapping windows
  from one person are near-duplicates, so a random split would leak test information and inflate accuracy.
- **Outer loop:** 10 folds of 3 test subjects (27 training subjects). Fold assignments (`results/folds.csv`) are
  fixed and shared by all models and training sets, so results can be compared fold by fold.
- **Inner loop:** grid search with 3 folds of 9 validation subjects inside the 27 training subjects; the
  setting with the best mean validation accuracy is refit on all 27 (ties go to the first combination).
- **Scaling:** z-scores are fit on each training split only; validation and all 16 test versions are scaled with
  the *training* mean and sd (exactly what a deployed model would do).
- **Metrics:** accuracy, per-class precision/recall/F1, macro-F1 and confusion matrix.
- **Uncertainty:** error bars are standard deviations over the 10 outer folds. Comparisons between training
  regimes use paired per-fold differences with t-based 95 % confidence intervals (t₉ = 2.262).

In total: **3 models × 10 training sets × 10 outer folds = 300 nested runs**, each tested on 16 versions
(4,800 evaluations).

## 8. Output files

### `results/results.csv` (4,800 rows)

| Column | Meaning |
|---|---|
| `model` | `LR`, `SVM` or `LightGBM` |
| `train_set` | one of the 10 training sets (Section 7.4) |
| `fold` | outer fold 0–9 |
| `test_factor`, `test_level` | test version: `clean`/0 or `rotation`/`sampling`/`sensor` with level 1–5 |
| `best_params` | hyperparameters chosen by the inner grid search |
| `accuracy`, `macro_f1` | overall metrics on the 3 test subjects |
| `precision_<ACT>`, `recall_<ACT>`, `f1_<ACT>` | per-class metrics for the 6 activities |

### `results/confusion.csv`

Same key columns, plus 36 count columns named `TRUE->PREDICTED` (e.g. `SITTING->STANDING`).

### `tables/`

| File | Contents | Report section |
|---|---|---|
| `clean_performance.csv` | S1: accuracy (mean, sd, 95 % CI), macro-F1, per-class F1 | Table 2 |
| `training_strategies.csv` | accuracy on clean data and averaged over each factor's 5 levels, per training set | S3a / S3b |
| `hyperparameter_counts.csv` | how often each grid value was selected over the 100 tuning runs per model | Hyperparameters |
| `feature_importance.csv` | LightGBM split-gain share of gravity / dynamic / frequency features, per training set (fold 0) | S3b |

### `figures/`

| Figure | Shows |
|---|---|
| `fig1_degradation_curves` | S2: accuracy of clean-trained models vs severity, per factor |
| `fig2_per_activity` | S2: per-activity F1 of the clean-trained SVM vs severity |
| `fig3_confusion` | Confusion matrices of the clean-trained SVM: clean, 90° rotation, 5 Hz |
| `fig4_training_strategies` | S3a/S3b: clean vs mixed vs "without this factor" training, all models |
| `fig5_rotation_grid` | S3c: accuracy by training rotation (rows) × test rotation (columns) |

## 9. Results at a glance

**Clean training, clean test (S1)**, mean ± sd over 10 folds:

| Model | Accuracy (%) | Macro-F1 | Walk | Up | Down | Sit | Stand | Lay |
|---|---|---|---|---|---|---|---|---|
| LR | 94.2 ± 2.4 | 0.943 | 0.95 | 0.95 | 0.96 | 0.90 | 0.91 | 0.99 |
| SVM | 94.4 ± 2.1 | 0.946 | 0.96 | 0.95 | 0.97 | 0.89 | 0.91 | 1.00 |
| LightGBM | 95.6 ± 2.2 | 0.957 | 0.96 | 0.97 | 0.97 | 0.92 | 0.93 | 0.99 |

**Accuracy (%) by training strategy**: clean test, and mean over the 5 levels of each degradation:

| Model | Training set | Clean | Rotation | Sampling | Sensor |
|---|---|---|---|---|---|
| LR | clean | 94.2 | 65.8 | 80.6 | 81.8 |
| LR | mixed | 92.5 | **75.9** | **90.9** | **87.5** |
| LR | without this factor | – | 67.9 | 76.4 | 69.9 |
| SVM | clean | 94.4 | 69.6 | 81.5 | 83.9 |
| SVM | mixed | 92.6 | **79.5** | **92.5** | **88.3** |
| SVM | without this factor | – | 70.0 | 74.4 | 77.7 |
| LightGBM | clean | 95.6 | 63.8 | 83.2 | 86.5 |
| LightGBM | mixed | **96.7** | **84.4** | **96.2** | **91.8** |
| LightGBM | without this factor | – | 69.3 | 79.2 | 84.5 |

"Without this factor" = trained on clean data plus the *other two* degradations, tested on the held-out one.
See [REPORT.md](REPORT.md) for per-level results, confusion matrices, the rotation train/test grid and the
discussion of *why* each effect happens.

## 10. Reproducibility

- **All randomness is seeded** (`SEED = 90051` in `config.py`): degradation draws (per factor and recording), the
  window-to-version assignment of mixed training sets (per training-set name), CV fold assignment and LightGBM.
- **Threads:** `run_experiments.py` sets BLAS/OpenMP threads to 1 per process and parallelises across runs, and
  LightGBM uses `n_jobs=1`; parallelism is across runs, not inside a model.
- With the package versions in `requirements.txt`, re-running steps 1–4 reproduces the provided `results/`,
  `tables/` and `figures/` exactly. Other versions (especially of LightGBM or scikit-learn) may change numbers
  in the last decimal places.
- Feature tables are written at full floating-point precision and read back with `float_precision="round_trip"`.

## 11. Extending the project

- **A new degradation:** add a function to `degrade.py`, register it in `degrade()`, add its name to `FACTORS`
  and its levels to `config.py`. `VERSIONS` and the `mixed`/`without_*` training sets update automatically.
- **A new model:** add an entry `name: (builder, grid)` to `MODELS` in `models.py`, and its colour/marker to
  `MODEL_STYLE` in `make_figures.py`.
- **A new training set:** add an entry to `TRAINING_SETS` in `config.py`: a list of `(factor, level)` versions
  from which each training window is drawn.
- **Different windowing:** change `WIN` and `STEP` in `config.py` (frequency features assume 128-sample windows in
  `freq_stats`).

## 12. Limitations

- Degradations are **simulated** for one phone model and one placement (waist). Real devices differ in ways a
  simulator may not capture, and our S3b result shows that simulator-reality mismatch matters. Testing on real
  heterogeneous devices (Stisen et al., 2015) is the natural next step.
- One rotation is applied per recording; real phones also move *during* a recording (in a pocket or a hand).
- We use handcrafted window features. A CNN on raw windows could learn some invariances itself, and
  orientation-invariant features (e.g. signals expressed relative to gravity) are an alternative to augmentation.
- Only the six basic activities are used; postural transitions are excluded.

## 13. References

- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. *ESANN 2013*.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *NeurIPS 34*.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 35 (Datasets and Benchmarks)*.
- Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR 2019*.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 30*.
- Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., & Anguita, D. (2016). Transition-aware human activity recognition using smartphones. *Neurocomputing, 171*, 754–767.
- Stisen, A., et al. (2015). Smart devices are different: Assessing and mitigating mobile sensing heterogeneities for activity recognition. *SenSys 2015*, 127–140.
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. *IROS 2017*.
- Um, T. T., et al. (2017). Data augmentation of wearable sensor data for Parkinson's disease monitoring using convolutional neural networks. *ICMI 2017*, 216–220.

Dataset: Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. *Smartphone-Based Recognition of Human Activities and
Postural Transitions*. UCI Machine Learning Repository, <https://archive.ics.uci.edu/dataset/341>. See the UCI page
for the dataset's license and citation requirements.

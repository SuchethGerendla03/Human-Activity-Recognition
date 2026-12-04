# Does smartphone activity recognition survive the real world?

**Robustness to orientation, sampling-rate and sensor-quality shifts, and training on simulated degradations**

*Code and instructions for reproducing every number in this report are in [README.md](README.md).*

---

## Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. Background and related work](#2-background-and-related-work)
- [3. Data](#3-data)
- [4. Methods](#4-methods)
- [5. Results](#5-results)
- [6. Discussion](#6-discussion)
- [7. Limitations and future work](#7-limitations-and-future-work)
- [8. Conclusion](#8-conclusion)
- [References](#references)
- [Appendix A. Reproducing each table and figure](#appendix-a-reproducing-each-table-and-figure)
- [Appendix B. Hyperparameter pilot](#appendix-b-hyperparameter-pilot)

---

## Abstract

Smartphone activity recognisers are typically developed on data from a single lab setup and evaluated on held-out
data from the same setup. We ask how well they survive three realistic deployment shifts: the phone held at a
different **orientation**, a lower **sampling rate**, and a **cheaper, uncalibrated sensor**. Starting from the raw
accelerometer and gyroscope recordings of the UCI HAPT dataset (30 subjects, 6 activities), we simulate each shift
at five severities *before* any preprocessing, re-implement the standard filtering and feature pipeline, and
evaluate a logistic regression, an RBF-kernel SVM and LightGBM with nested, subject-grouped cross-validation
(300 nested runs, each tested on 16 dataset versions).

On clean data all models reach 94–96 % accuracy. Orientation is by far the most damaging shift (28–49 % accuracy at
90–180°), because static postures are recognised from the direction of gravity in the phone's frame; the most
accurate clean model, LightGBM, is the least robust to rotation. Lower sampling rates mainly break walking, and
realistic sensor faults are nearly harmless. Training on a random mix of simulated degradations recovers most of the
loss (+8.4 to +13.0 points averaged over all degraded test sets) without knowing which condition will occur, and
benefits the most complex model most. However, strong rotations destroy posture information that no training scheme
on window features can recover, and training on some simulated conditions does *not* protect against conditions
that were not simulated: it often makes things worse. Simulation helps in the real world only to the extent that it
anticipates the real world.

---

## 1. Introduction

### 1.1 Motivation

Human activity recognition (HAR) from smartphone inertial sensors underpins fitness tracking, fall detection,
elderly care and context-aware apps. The standard benchmark setting is a single phone model, strapped to the waist
in a fixed orientation, sampling at a constant 50 Hz, with training and test data recorded in the same lab
(Anguita et al., 2013). Under these conditions, classical classifiers on handcrafted features already reach
accuracies in the mid-90s.

Deployed models meet a different world:

- **Orientation.** A phone in a pocket, bag or hand sits at an arbitrary angle. Every sensor axis then measures a
  different mixture of the body's motion and of gravity.
- **Sampling rate.** Mobile operating systems batch or throttle sensor readings to save battery, and different
  devices support different output rates. Real devices also show unstable sampling (Stisen et al., 2015).
- **Sensor quality.** Cheaper MEMS sensors have gain (scale) errors, constant biases, more noise and a smaller
  measurement range, and they are often uncalibrated.

High accuracy in the lab therefore says little about accuracy in deployment. Collecting labelled data under every
possible deployment condition is expensive, so a popular remedy is to **simulate** the conditions and train on
the simulated data (data augmentation, or "domain randomisation"). Whether that works, and when, is the second half
of our study.

### 1.2 Research questions

- **Q1. How much accuracy do classifiers of increasing complexity lose when deployment conditions differ from the
  lab, which condition hurts most, and why?**
- **Q2. Can the loss be recovered by training on simulated degradations?** In particular:
  - Does recovery require knowing the condition and its severity in advance?
  - Does training on simulated conditions help with a condition that was **not** simulated?

The last sub-question is our proxy, without access to real deployment data, for the practical question "will a
model trained on simulated conditions work in the real world?". Real deployment conditions will never be simulated
perfectly, so a model is only useful if what it learns from simulation transfers to conditions the simulator did
not anticipate.

### 1.3 Approach

Following the corruption-robustness methodology of image classification (Hendrycks & Dietterich, 2019), we define
**three degradation factors** (rotation, sampling rate, cheap sensor), each at **five severity levels**, and apply
them to the **raw** sensor signals. Because the degradation happens before filtering, gravity separation,
windowing and feature extraction, each degraded recording passes through the entire pipeline exactly as data from a
deployed phone would. This matters: degrading the final features directly (e.g. adding noise to them) would not
reproduce how a rotation or a lower sampling rate propagates through filters and nonlinear features.

We compare a simple, a medium and a complex model (logistic regression, RBF-SVM, LightGBM) under four experimental
settings (S1–S3c, Section 4.4), with all splits grouped by subject.

### 1.4 Contributions

1. A fully reproducible pipeline that turns the raw HAPT recordings into 16 aligned versions of a windowed feature
   dataset (clean + 3 factors × 5 levels), where row *i* is the same 2.56 s of the same person in every version.
2. A controlled measurement of how three model classes degrade under each factor and severity, with a mechanistic
   explanation per activity class (Q1).
3. A comparison of four training strategies (clean, mixed, leave-one-factor-out, single-level rotation) that
   separates *recoverable distribution shift* from *irrecoverable information loss* and tests transfer to
   unsimulated conditions (Q2).
4. All cross-validation, tuning and metrics implemented from scratch; libraries supply only the model fitting.

---

## 2. Background and related work

**The smartphone HAR pipeline.** Anguita et al. (2013) established the pipeline we re-implement: noise filtering,
separation of gravity from body acceleration with a low-pass filter, fixed-length windows of 2.56 s with 50 %
overlap, a large set of handcrafted time- and frequency-domain features, and a multiclass SVM. Their data come from
30 volunteers wearing a Samsung Galaxy S II on the waist. Reyes-Ortiz et al. (2016) released the extended version
we use (HAPT), which includes the **raw** recordings and the postural transitions between activities. Access to
raw signals is essential for us: it lets us inject degradations *before* any filtering.

**Device heterogeneity.** Stisen et al. (2015) measured real heterogeneity across 13 device models (phones and
smartwatches) and showed that differences in sensor hardware and sensor handling, such as unstable sampling rates,
sampling-rate differences between devices and sensor biases, significantly degrade activity recognition. This
motivates our sampling-rate and cheap-sensor factors.

**Data augmentation and domain randomisation.** Um et al. (2017) improved the classification of wearable-sensor
data with augmentations such as rotation, jittering (added noise) and scaling, which is the data-level remedy we
test in Q2. Tobin et al. (2017) showed that training on randomised simulations ("domain randomisation") can transfer
to the real world without real training data; our *mixed* training set (each window in a randomly chosen
degradation) mirrors that idea.

**Corruption robustness.** Hendrycks & Dietterich (2019) benchmarked image classifiers on common corruptions
(noise, blur, weather, digital artefacts) at five severities, and showed that clean accuracy is a poor predictor of
corruption robustness. We transfer this protocol (factors × five severities, a model trained on clean data and
tested on corrupted data) to inertial sensing.

**Model choice.** Our complex model is LightGBM (Ke et al., 2017), a gradient-boosted decision tree library.
Grinsztajn et al. (2022) found that tree ensembles still outperform deep models on medium-sized tabular data, and
our data (about 10,000 windows × 111 features) is exactly that. This informed our choice of LightGBM over a deep
tabular model such as FT-Transformer (Gorishniy et al., 2021), which would also have been far more expensive to
train in a nested-CV design (Section 7).

---

## 3. Data

**Source.** *Smartphone-Based Recognition of Human Activities and Postural Transitions* (HAPT), UCI Machine
Learning Repository, dataset 341 (Reyes-Ortiz et al., 2016). 30 volunteers performed a protocol of activities
while wearing a Samsung Galaxy S II on the waist. The phone's tri-axial accelerometer (in g) and gyroscope (in
rad/s) were recorded at 50 Hz. The raw data consist of 61 recordings ("experiments") and a label file that marks the
start and end of each activity segment.

**What we use.** We use the six basic activities (walking, walking upstairs, walking downstairs, sitting, standing,
laying) and leave out the six postural transitions (e.g. sit-to-stand), which are short and rare. We do **not** use
the pre-computed 561-feature dataset that UCI also distributes: we build our own features from the raw signals so
that the degradations can be applied before preprocessing.

**Windows.** After windowing (Section 4.1) the dataset has **10,411 windows** from **30 subjects** (284–413 windows
per subject). The classes are reasonably balanced:

| Activity | Walking | Upstairs | Downstairs | Sitting | Standing | Laying | Total |
|---|---|---|---|---|---|---|---|
| Windows | 1,722 | 1,544 | 1,407 | 1,801 | 1,979 | 1,958 | 10,411 |

Because the classes are roughly balanced, accuracy is a meaningful headline metric; we also report macro-F1 and
per-class F1. Chance accuracy for six classes is 16.7 %.

---

## 4. Methods

### 4.1 Preprocessing

We re-implement the pipeline of Anguita et al. (2013). For every recording separately:

1. **Noise removal.** A median filter of size 3 removes isolated spikes; a 3rd-order Butterworth low-pass filter
   with a 20 Hz cut-off removes high-frequency noise. Human motion is essentially below 20 Hz.
2. **Gravity separation.** The accelerometer measures the sum of gravity and the body's own acceleration. A
   3rd-order Butterworth low-pass filter at 0.3 Hz of the (denoised) total acceleration gives the slowly varying
   **gravity** component $g(t)$; **body acceleration** is the rest, $b(t) = a(t) - g(t)$.
3. **Zero-phase filtering.** All filters are applied forwards and backwards (`sosfiltfilt`), so they do not shift
   signals in time relative to the labels.
4. **Windowing.** Signals are cut into windows of 128 readings (2.56 s) with a step of 64 readings (50 %
   overlap). A window is kept only if it lies completely inside one labelled segment of a basic activity, so every
   window has an unambiguous label.

Window positions depend only on the labels, never on the signal values. This is why every degraded version of the
dataset has exactly the same rows as the clean version.

### 4.2 Features

For each window we derive **11 signals**:

- body acceleration $b_x, b_y, b_z$;
- gravity $g_x, g_y, g_z$;
- angular velocity $\omega_x, \omega_y, \omega_z$;
- the magnitudes $\lVert b \rVert$ and $\lVert \omega \rVert$, which do not depend on the phone's orientation.

From these we compute 131 candidate statistics:

| Family | Statistics |
|---|---|
| Time domain | mean, standard deviation, minimum, maximum, median, interquartile range, energy (mean of squares), skewness, kurtosis, mean-crossing rate |
| Correlation | Pearson correlation between the axis pairs (X-Y, X-Z, Y-Z) of body acceleration and of angular velocity |
| Frequency domain | from the FFT power spectrum (0.39–25 Hz, DC removed): dominant frequency, spectral centroid (mean frequency), normalised spectral entropy, for every non-gravity signal |

**Label-free pruning.** We removed 20 candidates without looking at the labels: 12 that are uninformative by
construction (e.g. the means of body acceleration, which are ≈ 0 after gravity removal; skewness, kurtosis and
crossing rate of the nearly constant gravity signal), and 8 near-duplicates of another feature (|r| > 0.98). This
leaves **111 features**: 81 time-domain, 6 correlation and 24 frequency-domain. Since pruning uses no labels, it
cannot leak information from test subjects.

Features are stored **unscaled**. Standardisation (z-scoring) is fit on each training split only (Section 4.6).

For later analysis we group features into three families: **gravity** (the 9 gravity features, which encode the
phone's orientation relative to the ground and hence posture), **frequency** (the 24 FFT features) and **dynamic**
(all other features, which describe motion intensity and shape).

### 4.3 Simulated degradations

Each degradation acts on the raw 50 Hz accelerometer and gyroscope signals of a **whole recording**, before
preprocessing.

**Orientation (rotation).** For each recording we draw a random unit axis $u$ and build the rotation matrix
$R = \exp(\theta [u]_\times)$ for the level's angle $\theta$ (rotation-vector form). The same matrix is applied to
both sensors at every time step:

$$a'(t) = R\,a(t), \qquad \omega'(t) = R\,\omega(t).$$

This is what happens when a phone is carried at a fixed but different angle. Because the rotation is applied to
the *total* acceleration, the direction of gravity in the phone's frame changes, and the gravity-separation step
then extracts a rotated gravity vector.

**Sampling rate.** To simulate a sensor running at a lower output rate, we apply `scipy.signal.decimate` with
factor $k$: a zero-phase IIR anti-aliasing low-pass filter, then keeping every $k$-th reading. The reduced signal is
then linearly interpolated back onto the original 50 Hz time grid. The interpolation keeps windows and features
identical in shape (128 readings per window), so the same feature code and models apply; the information content is
that of the lower rate. At 5 Hz, for example, nothing above the 2.5 Hz Nyquist frequency survives (the
anti-aliasing filter cuts off slightly below it, at about 2 Hz).

**Cheap sensor.** Per sensor and per axis $j$:

$$y_j(t) = x_j(t)\,(1 + \sigma_{\text{gain}}\,\gamma_j) + \sigma_{\text{bias}}\,\beta_j + \sigma_{\text{noise}}\,\varepsilon_j(t), \quad \text{then clip to } [-c, c],$$

where the gain error $\gamma_j$ and bias $\beta_j$ are standard normal and drawn **once per recording** (a fixed
calibration error), and the white noise $\varepsilon_j(t)$ is drawn independently **for every reading**. Clipping
models a sensor with a smaller measurement range.

**Severity levels.** Table 1 lists all levels. Sensor levels 1–2 are of the order of consumer MEMS tolerances;
levels 3–5 are stress tests. For reference, the original phone already saturates at ±2 g. The gyroscope clipping
ranges correspond to about ±250 °/s and ±125 °/s.

*Table 1. Severity levels.*

| Factor | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
|---|---|---|---|---|---|
| Orientation: rotation angle about a random axis | 15° | 30° | 45° | 90° | 180° |
| Sampling rate (keep every $k$-th reading) | 25 Hz ($k$=2) | 16.7 Hz ($k$=3) | 12.5 Hz ($k$=4) | 10 Hz ($k$=5) | 5 Hz ($k$=10) |
| Sensor: noise sd (acc in g, gyro in rad/s) | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 |
| Sensor: bias sd (acc in g, gyro in rad/s) | 0.02 | 0.05 | 0.10 | 0.20 | 0.40 |
| Sensor: gain-error sd | 1 % | 2 % | 5 % | 10 % | 20 % |
| Sensor: clipping range (acc / gyro) | none | none | none | ±1.5 g / ±4.36 rad/s | ±1.25 g / ±2.18 rad/s |

**Shared random draws.** All random quantities (rotation axis; gain, bias and noise) are seeded per
(factor, recording) and **shared by all levels**: level 3 of a recording uses the same axis or the same
gain/bias/noise pattern as level 1, only scaled. Levels therefore differ only in severity, which makes the
severity curves smooth and directly comparable.

This gives **16 versions** of the dataset (clean + 3 × 5), all with identical rows.

### 4.4 Experimental design

Every model is trained on one **training set** and then tested on **all 16 versions** of the held-out subjects'
windows. The training sets define the experimental settings:

*Table 2. Experimental settings and training sets.*

| Setting | Training set(s) | Question it answers |
|---|---|---|
| **S1** | `clean` | How good are the models in the lab (clean test)? |
| **S2** | `clean` | How much do clean-trained models lose under each degradation (degraded tests)? (Q1) |
| **S3a** mixed | `mixed`: each training window is taken in one of the 16 versions, chosen uniformly at random | Can the loss be recovered **without knowing** the condition or its severity? (Q2) |
| **S3b** leave-one-factor-out | `without_rotation`, `without_sampling`, `without_sensor`: windows drawn from the clean version and the **two other** factors (11 versions) | Does training on simulated conditions help with a condition that was **not** simulated? (Q2) |
| **S3c** single level | `rotation_1` … `rotation_5`: all windows rotated at one level | Does robustness require knowing the **severity**? Is part of the loss irreducible? (Q2) |

That is **10 training sets** per model. Two design choices are important:

- **Same size, no duplicates.** The mixed and leave-one-factor-out training sets take each training window in
  exactly **one** version, drawn at random (seeded). They therefore have the same number of rows as the clean set
  and contain no duplicated windows. Differences between training sets come from *what* the model sees, not from
  *how much* data it sees.
- **Leave-one-factor-out as a proxy for the real world.** In S3b the tested factor plays the role of an
  unanticipated real-world condition: the model has been trained to be robust to *something*, but not to this.

Before running the experiments we hypothesised that sitting vs standing, the hardest pair on clean data, would
also be the first to fail under every degradation. Section 5.2 tests this.

### 4.5 Models

We use one model per complexity level. All are fitted on standardised features.

**Simple: multinomial logistic regression (LR).** The class probabilities are a softmax of linear scores,
$P(y = c \mid x) \propto \exp(w_c^\top x + b_c)$, fitted by maximising the L2-penalised log-likelihood with inverse
regularisation strength $C$. Decision boundaries between classes are linear (6 × 112 parameters). LR is a natural
baseline: if the features make the classes nearly linearly separable, more complex models have little to add.

**Medium: soft-margin SVM with RBF kernel.** The decision function of each binary SVM is
$f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$ with
$K(u, v) = \exp(-\gamma \lVert u - v \rVert^2)$; six classes are handled one-vs-one (15 binary SVMs and a vote).
$C$ trades margin width against training errors; $\gamma$ sets the kernel width. The SVM is non-linear and its
decisions depend on Euclidean distances to support vectors in standardised feature space. As an input moves far
from all training data, all kernel similarities shrink smoothly towards zero.

**Complex: LightGBM.** Gradient-boosted decision trees (Ke et al., 2017): each boosting round adds one regression
tree per class that fits the gradient of the softmax (multi-class log) loss, shrunk by the learning rate. We use 300
rounds × 6 classes = **1,800 trees** of 16 leaves each. LightGBM grows trees leaf-wise on histogram-binned
features, which makes it fast enough for 100 nested-CV runs. (Its other innovations, gradient-based one-side
sampling and exclusive feature bundling, target large sparse data and bring no gain on our dense features.) Two
properties of trees matter for robustness: each split thresholds a **single** feature, so the model is insensitive
to monotone rescaling of features; and a tree **predicts a constant beyond the range seen in training**, so inputs
that move outside the training range are routed to whichever leaf covers the extreme values.

Libraries (scikit-learn, LightGBM) provide only model fitting and prediction.

### 4.6 Evaluation protocol

All cross-validation, tuning and metrics are our own code (`evaluation.py`).

**Grouping by subject.** With 50 % overlap, neighbouring windows of one person share half their readings and are
near-duplicates. A random split would place near-copies of test windows in the training set and inflate accuracy.
All splits therefore keep **every window of a subject on the same side**. This also matches deployment: the model
is always tested on people it has never seen.

**Nested cross-validation.**

- **Outer loop:** the 30 subjects are shuffled (seeded) and dealt into **10 folds of 3 test subjects**. For each
  fold, the other 27 subjects form the training data.
- **Inner loop:** within the 27 training subjects, a grid search is run over **3 folds of 9 validation subjects**
  each. The hyperparameter setting with the best mean validation accuracy is refit on all 27 subjects (ties go to
  the first setting in the grid).
- The refit model is then tested on the 3 outer test subjects in **all 16 versions**.

Outer fold assignments are fixed and shared by all models and training sets, so every comparison can be made
**paired**, fold by fold.

**Scaling without leakage.** Feature means and standard deviations are computed on each training split only
(including inside every inner split). Validation data and all test versions are scaled with the *training*
statistics. A degraded test set is therefore *not* re-centred to look like training data, just as a deployed
model could not re-centre inputs it has never seen.

**Metrics.** From the confusion matrix $M$ (rows = true class, columns = predicted class):
accuracy $= \operatorname{tr}(M)/\sum M$; per-class precision $= M_{cc} / \sum_r M_{rc}$ and recall
$= M_{cc} / \sum_k M_{ck}$; per-class F1 = harmonic mean of precision and recall; macro-F1 = unweighted mean of the
six F1 scores.

**Uncertainty.** We report the mean ± standard deviation over the 10 outer folds. To compare two training
strategies, we compute the per-fold difference $d_f$ and its t-based 95 % confidence interval
$\bar d \pm t_{9,\,0.975}\, s_d / \sqrt{10}$ with $t_{9,\,0.975} = 2.262$. Because both strategies are evaluated
on identical folds, this paired interval is much narrower than the fold-to-fold spread of either strategy.

**Scale.** 3 models × 10 training sets × 10 outer folds = **300 nested runs**; each run performs a grid search with
3 inner folds and is tested on 16 versions, giving 4,800 evaluations.

### 4.7 Hyperparameter grids

The grids were fixed **before** the main experiments by a pilot (`pilot_grids.py`) that used **inner-CV scores
only**, never test subjects. Wide grids were scored for every training set on outer folds 0 and 1, and the final
3-value grids were centred on the settings that usually won (Appendix B):

| Model | Grid | Fixed |
|---|---|---|
| LR | $C \in \{0.01,\ 10,\ 10^4\}$ | L2 penalty |
| SVM | $C \in \{1, 10, 100\}$ × $\gamma \in \{0.001, 0.003, 0.01\}$ | RBF kernel |
| LightGBM | learning rate $\in \{0.1, 0.3, 1\}$ | 300 rounds, 16 leaves |

For LightGBM the number of leaves had little effect in the pilot and no clear best value, so we fixed it at 16 and
tuned the learning rate instead.

---

## 5. Results

### 5.1 S1: in the lab, complexity buys little

*Table 3. S1: clean training, clean test (10 subject-grouped folds).*

| Model | Accuracy (%) mean ± sd [95 % CI] | Macro-F1 | Walk | Up | Down | Sit | Stand | Lay |
|---|---|---|---|---|---|---|---|---|
| LR | 94.2 ± 2.4 [±1.7] | 0.943 | 0.95 | 0.95 | 0.96 | 0.90 | 0.91 | 0.99 |
| SVM | 94.4 ± 2.1 [±1.5] | 0.946 | 0.96 | 0.95 | 0.97 | 0.89 | 0.91 | 1.00 |
| LightGBM | 95.6 ± 2.2 [±1.6] | 0.957 | 0.96 | 0.97 | 0.97 | 0.92 | 0.93 | 0.99 |

All three models reach 94–96 % accuracy, and their confidence intervals overlap. The features make the six
activities close to linearly separable, so the RBF kernel and the tree ensemble add at most about one point over
logistic regression.

Almost all errors are **sitting ↔ standing** (F1 0.89–0.93; Figure 3, left). These two postures differ only by a
slight tilt of the trunk, so the gravity vector seen by a waist-worn phone is very similar. **Laying** is almost
perfect (F1 ≈ 0.99) because gravity lies on a different phone axis when the body is horizontal. The three walking
activities are mostly confused with each other, at low rates (2–5 %).

The fold-to-fold standard deviation (2.1–2.4 points) is larger than the differences between models: some subjects
are simply harder to classify than others.

### 5.2 S2: orientation is by far the most damaging condition (Q1)

![Figure 1](figures/fig1_degradation_curves.png)

*Figure 1. S2: models trained on clean data, tested under each degradation (mean ± sd over 10 folds; dotted
line = chance, 16.7 %).*

*Table 4. S2: accuracy (%) of clean-trained models by degradation level (mean over 10 folds). Level 0 = clean test.*

| Factor | Model | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| **Rotation** (0°/15°/30°/45°/90°/180°) | LR | 94.2 | 90.8 | 82.0 | 72.1 | 45.0 | 39.0 |
| | SVM | 94.4 | 91.6 | 84.2 | 75.1 | **49.2** | **47.8** |
| | LightGBM | **95.6** | 90.9 | 84.1 | **78.1** | 38.2 | 27.6 |
| **Sampling** (50/25/16.7/12.5/10/5 Hz) | LR | 94.2 | 92.1 | 87.3 | 80.8 | 76.3 | 66.4 |
| | SVM | 94.4 | 93.1 | 87.9 | 81.3 | 76.6 | 68.6 |
| | LightGBM | **95.6** | **94.7** | **88.9** | **82.2** | **79.0** | **71.1** |
| **Cheap sensor** (ideal/L1–L5) | LR | 94.2 | 93.5 | 90.6 | 86.8 | 79.4 | 58.9 |
| | SVM | 94.4 | 94.6 | 93.9 | 91.4 | 83.5 | 55.9 |
| | LightGBM | **95.6** | **95.1** | **94.2** | **92.3** | **86.6** | **64.4** |

**Orientation.** A 15° tilt costs 3–5 points, 45° costs 18–22 points, and at 90–180° accuracy falls to 28–49 %.
Strong rotation is the only condition that pushes a model close to chance.

**The ranking of the models reverses under rotation.** LightGBM, the best model on clean data, becomes the
**worst** at 90° and 180° (38.2 % and 27.6 %), and its fold-to-fold spread explodes (at 90°, folds range from
12.7 % to 68.8 %; at 180°, from 15.5 % to 57.7 %). The SVM degrades most gracefully (49.2 % and 47.8 %).

**Why orientation hurts: gravity defines the postures.** Static postures are recognised almost entirely from the
direction of gravity in the phone's frame. Rotating the phone rotates that direction, so a sitting person with a
rotated phone looks like a different posture. Figure 2 and Figure 3 show this per class: after a 90° rotation,
64–69 % of sitting and standing windows are predicted as *laying* by the SVM, and standing F1 drops to 0.13–0.19 for
all models (0.03–0.08 at 180°). The walking activities carry additional *dynamic* evidence (periodic, high-energy
motion visible also in the orientation-free magnitudes) and hold up better.

![Figure 2](figures/fig2_per_activity.png)

*Figure 2. S2: per-activity F1 of the clean-trained SVM. The other models behave alike.*

![Figure 3](figures/fig3_confusion.png)

*Figure 3. Row-normalised confusion matrices (%, clean-trained SVM, summed over folds): clean test vs. the most
damaging orientation and sampling levels.*

**Why LightGBM collapses and the SVM does not.** The confusion matrices of the three models at 90–180° reveal the
mechanism (computed from `results/confusion.csv`):

*Table 5. Share (%) of each true class predicted as **laying**, clean-trained models, rotation 90° / 180°.*

| True class | LR | SVM | LightGBM |
|---|---|---|---|
| Walking | 14 / 34 | 0 / 1 | **60 / 81** |
| Upstairs | 6 / 22 | 3 / 3 | **54 / 75** |
| Downstairs | 6 / 13 | 8 / 5 | **64 / 82** |
| Sitting | 72 / 79 | 69 / 82 | 67 / 83 |
| Standing | 66 / 78 | 64 / 81 | 66 / 84 |

All models send rotated static postures to *laying*. But LightGBM also sends most rotated **walking** windows to
laying, whereas the SVM keeps the walking activities among themselves. LightGBM's trees split on single features,
and its most important splits are on gravity features (they carry 36 % of the split gain; Table 10). Each split
asks "is gravity-Y above or below some threshold?"; after a large rotation the gravity values move into regions
that, in training, contained only laying windows, so the trees route the window there regardless of the motion
evidence in other features. The result is essentially an arbitrary vote that depends on how the random rotation
axis happens to map gravity, which is why fold results vary so much. The SVM's RBF similarities to all support
vectors shrink smoothly as an input moves away; the dynamic features still make a walking window more similar to
walking support vectors than to laying ones, so far-away inputs are not pushed confidently into one class.

The large fold-to-fold spread under rotation has a simple cause: each fold contains only 3 subjects (about 6
recordings), and each recording gets one random rotation axis. Some axes change the gravity components much more
than others (a rotation about the gravity direction itself leaves gravity unchanged), so with few recordings per
fold the outcome depends on luck of the draw.

**Sampling rate.** Lower sampling rates cause a smooth decline that is nearly the **same for every model**, down
to 66–71 % at 5 Hz, with small fold-to-fold spread (sd 2–4 points). Here the hypothesis "sitting vs standing fails
first" is wrong: **walking** fails first. At 5 Hz, walking F1 is 0.00–0.04 for all three models, and 91 % of
walking windows are predicted as *upstairs* by the SVM (85 % by LR; LightGBM splits them between upstairs and
standing). The anti-aliasing cut-off at 5 Hz (about 2 Hz) removes the harmonics of the step frequency, so
walking's intensity and frequency features fall towards those of the slower, less vigorous-looking stair climbing.
Downstairs is also often mistaken for upstairs (49–62 %). Postures are untouched (laying F1 0.98–0.99) because
gravity varies below 0.3 Hz and survives any of our sampling rates.

**Cheap sensor.** Faults of realistic size (levels 1–2) cost about 3.5 points at most (LR at level 2), and at most
1.4 points for the other models. Such noise is small compared to body motion and is averaged out by window
statistics. Accuracy collapses only at level 5 (56–64 %), when a 0.4 g bias tilts the estimated gravity vector
(confusing postures again: sitting/standing F1 0.34–0.58) and clipping at ±1.25 g truncates the acceleration peaks
of walking. LightGBM is the most accurate model under sensor faults at every level; LR is the least accurate at
levels 1–4.

**Answer to the hypothesis.** Our prior hypothesis that sitting vs standing fails first holds for orientation and
sensor faults, but not for sampling, where walking fails first.

### 5.3 S3a: training on a mix of simulated conditions recovers most of the loss (Q2)

![Figure 4](figures/fig4_training_strategies.png)

*Figure 4. S3a/S3b: models trained clean (grey, dashed), on the mix of all versions (purple), or on clean data plus
the other two factors only (red, "without this factor"). Mean ± sd over 10 folds.*

*Table 6. S3a: accuracy (%) of mixed-trained models by degradation level (compare with Table 4).*

| Factor | Model | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| **Rotation** | LR | 92.5 | 90.5 | 86.7 | 81.1 | 62.0 | 59.4 |
| | SVM | 92.6 | 91.2 | 87.8 | 83.3 | 68.4 | 66.7 |
| | LightGBM | **96.7** | **94.9** | **92.2** | **88.8** | **73.1** | **73.3** |
| **Sampling** | LR | 92.5 | 92.6 | 91.7 | 91.1 | 90.9 | 88.2 |
| | SVM | 92.6 | 93.1 | 92.9 | 92.7 | 92.7 | 91.0 |
| | LightGBM | **96.7** | **96.8** | **96.7** | **96.4** | **96.2** | **94.9** |
| **Cheap sensor** | LR | 92.5 | 92.4 | 92.5 | 91.5 | 87.5 | 73.7 |
| | SVM | 92.6 | 92.9 | 93.1 | 92.4 | 88.9 | 74.2 |
| | LightGBM | **96.7** | **96.6** | **96.0** | **94.8** | **91.0** | **80.4** |

*Table 7. S3a: paired gain of mixed over clean training, in accuracy points (mean over folds [95 % CI]; folds
improved out of 10).*

| Test data | LR | SVM | LightGBM |
|---|---|---|---|
| All 15 degraded versions | +8.7 [±1.4] (10/10) | +8.4 [±1.2] (10/10) | **+13.0 [±1.3]** (10/10) |
| Rotation (5 levels) | +10.2 [±3.2] | +9.9 [±2.7] | **+20.7 [±3.7]** |
| Sampling (5 levels) | +10.3 [±1.7] | +11.0 [±1.5] | **+13.0 [±2.1]** |
| Cheap sensor (5 levels) | +5.7 [±1.6] | +4.4 [±2.1] | +5.3 [±1.3] |
| Clean test | −1.7 [±1.0] (2/10) | −1.8 [±1.1] (2/10) | **+1.1 [±0.8]** (8/10) |

Mixed training improves every model under every factor, **without telling the model which condition it is facing
or how severe it is**.

**Sampling damage is almost fully recovered.** LightGBM reaches 94.9 % at 5 Hz instead of 71.1 %, and the SVM
91.0 % instead of 68.6 %. The sampling loss in S2 was therefore a **distribution shift, not a loss of information**:
the remaining ~2 Hz of bandwidth still separates the six activities, once the model has seen what activities look
like at that bandwidth.

**The cost on clean data reveals the role of model capacity.** LR loses 1.7 ± 1.0 points on clean data and the
SVM 1.8 ± 1.1: a single set of linear boundaries, or a single kernel width, must compromise between all 16 versions
of the data. LightGBM *gains* 1.1 ± 0.8 points, because its 1,800 trees can represent each version separately, and
the extra variety in the training data acts as a regulariser.

**With mixed training, LightGBM is the best model under every condition.** Its weakness in S2 came from the
training data, not from the model class: a flexible model trained on narrow data extrapolates badly, but the same
model trained on diverse data generalises best.

### 5.4 S3c: rotation tolerance is level-specific, and part of the loss is irreducible

![Figure 5](figures/fig5_rotation_grid.png)

*Figure 5. S3c: accuracy (%, mean over 10 folds) by training rotation (rows) and test rotation (columns). Row 0° =
clean training. Bold = best row per column.*

**Matched training is best for strong rotations.** From 45° upwards, the best training strength is the matched
one (the bold diagonal). At milder angles, a slightly stronger training rotation does equally well.

**Robustness transfers downwards, not upwards.** Training on milder rotations transfers to *smaller* angles but not
to larger ones: models trained at 15° score only 35–54 % at 90°. Training at 180° gives a flat ~70 % everywhere,
but costs clean accuracy (69–73 % on clean data, vs 94–96 % for clean training). Training at 90° is worse still on
clean data (59–66 %). So training on less degraded data does not protect against more degraded data, and training
on extreme data is not free either.

**The mixed set comes close to the diagonal without knowing the level.** For example, LightGBM trained on the mix
reaches 73.3 % at 180°, against 76.2 % for a model trained at exactly 180°, while keeping 96.7 % on clean data.

**Part of the rotation loss is information lost.** Even matched training stalls at 70–80 % for 90–180°. The
remaining errors are almost all static postures:

*Table 8. Per-activity F1 under matched rotation training (train and test at the same angle).*

| Angle | Model | Walk | Up | Down | Sit | Stand | Lay |
|---|---|---|---|---|---|---|---|
| 90° | LR | 0.90 | 0.84 | 0.87 | 0.53 | 0.67 | 0.70 |
| | SVM | 0.92 | 0.89 | 0.92 | 0.62 | 0.79 | 0.71 |
| | LightGBM | 0.94 | 0.91 | 0.93 | 0.62 | 0.73 | 0.73 |
| 180° | LR | 0.92 | 0.86 | 0.86 | 0.43 | 0.63 | 0.56 |
| | SVM | 0.94 | 0.91 | 0.92 | 0.56 | 0.72 | 0.60 |
| | LightGBM | 0.94 | 0.91 | 0.93 | 0.60 | 0.66 | 0.62 |

The walking activities recover to F1 0.84–0.94, while the static postures stay at 0.43–0.79. When the phone's
orientation is unknown and arbitrary, a motionless window carries **no information about posture beyond the
direction of gravity**, and that direction is exactly what the unknown rotation scrambles. Sitting, standing and
laying with a randomly rotated phone are, to a window-level feature extractor, the same thing: a constant gravity
vector pointing somewhere. This part of the loss cannot be recovered by any training scheme on window-level
features; it would need extra information, such as the orientation during a known reference activity, or context
across windows.

### 5.5 S3b: simulating some conditions does not protect against unsimulated ones, and can hurt

*Table 9. S3b: accuracy (%) on the held-out factor, for models trained on clean data plus the two other factors
("without"), compared with clean training (Table 4).*

| Held-out factor | Model | 0 | 1 | 2 | 3 | 4 | 5 | Mean 1–5 | Change vs clean training [95 % CI] (folds better) |
|---|---|---|---|---|---|---|---|---|---|
| Rotation | LR | 93.1 | 89.7 | 83.4 | 74.4 | 48.0 | 44.0 | 67.9 | +2.1 [±1.9] (8/10) |
| | SVM | 93.8 | 91.0 | 84.8 | 75.9 | 51.3 | 47.2 | 70.0 | +0.5 [±1.5] (5/10) |
| | LightGBM | 96.1 | 93.2 | 87.6 | 81.9 | 46.6 | 37.5 | 69.3 | +5.6 [±1.5] (10/10) |
| Sampling | LR | 91.6 | 89.8 | 83.4 | 76.2 | 71.0 | 61.6 | 76.4 | **−4.2 [±2.3] (0/10)** |
| | SVM | 92.5 | 90.5 | 82.9 | 74.2 | 68.5 | 55.9 | 74.4 | **−7.1 [±2.5] (0/10)** |
| | LightGBM | 96.1 | 94.3 | 88.4 | 78.6 | 72.5 | 62.1 | 79.2 | **−4.0 [±1.9] (0/10)** |
| Cheap sensor | LR | 92.0 | 89.5 | 80.1 | 70.0 | 61.7 | 48.4 | 69.9 | **−11.9 [±2.9] (0/10)** |
| | SVM | 92.7 | 92.2 | 89.6 | 82.9 | 72.3 | 51.4 | 77.7 | **−6.2 [±2.0] (0/10)** |
| | LightGBM | 96.3 | 94.7 | 91.7 | 87.8 | 82.2 | 65.9 | 84.5 | −2.0 [±1.9] (2/10) |

Models trained without the tested factor (red curves in Figure 4) did **worse** than clean-trained ones on sampling
(−4.0 to −7.1 points, worse in all 10 folds for every model) and on sensor faults (−2.0 to −11.9 points). Only an
unseen rotation improved, modestly (+0.5 to +5.6 points), and the gain is not even reliably positive for the SVM.

**Why augmentation can hurt: it shifts which features the model trusts.** Augmentation makes a model invariant to
what it saw by shifting its weight onto evidence that *survives* those degradations. That evidence may be exactly
what an unseen degradation destroys. Table 10 shows how LightGBM's reliance on feature families changes with the
training set (share of total split gain, outer fold 0):

*Table 10. LightGBM split-gain share by feature family (outer fold 0, learning rate 0.3).*

| Training set | Contains rotation? | Gravity | Dynamic | Frequency |
|---|---|---|---|---|
| clean | no | 36.0 % | 50.7 % | 13.3 % |
| without_rotation (clean + sampling + sensor) | no | 36.4 % | 52.1 % | 11.6 % |
| without_sensor (clean + rotation + sampling) | yes | 27.0 % | 61.9 % | 11.1 % |
| without_sampling (clean + rotation + sensor) | yes | **23.1 %** | 58.7 % | **18.1 %** |
| mixed (all) | yes | 28.1 % | 58.5 % | 13.4 % |
| rotation_5 (180° only) | yes | 20.6 % | 59.1 % | 20.3 % |

Every training set that contains rotations cuts the model's reliance on gravity features, which rotations make
unreliable. When sampling is *not* in the training set to counterbalance this, the freed weight moves partly to
**frequency** features (13 % → 18 %), which are exactly the features that a lower sampling rate destroys. The
model trained without sampling has thus become *more* sensitive to sampling than a clean-trained model. For sensor
faults we did not isolate the mechanism; a plausible explanation is the same pattern, with weight moving onto
dynamic features (62 % of the gain without sensor training), some of which (energy, crossing rate, spectral
entropy) are sensitive to added noise and bias.

**Conclusion of S3b.** Training on simulated conditions **trades one sensitivity for another** rather than giving
general robustness. It works for conditions that are anticipated and simulated faithfully, which answers the second
half of Q2 negatively.

### 5.6 Hyperparameters

*Table 11. How often each grid value was selected over the 100 tuning runs per model (10 training sets × 10 outer
folds).*

| Model | Hyperparameter | Low | Middle | High |
|---|---|---|---|---|
| LR | $C$ = 0.01 / 10 / 10⁴ | 3 | **74** | 23 |
| SVM | $C$ = 1 / 10 / 100 | 3 | **51** | 46 |
| SVM | $\gamma$ = 0.001 / 0.003 / 0.01 | 22 | **49** | 29 |
| LightGBM | learning rate = 0.1 / 0.3 / 1 | 29 | **71** | 0 |

The middle value was selected most often for every hyperparameter, which confirms that the grids are centred
sensibly and that the optimum is not at an edge of the grid.

- **LR:** regularisation strength barely matters, because there are far more training windows than features
  ($n \approx 9{,}400 \gg d = 111$).
- **SVM:** $C = 10$ and $C = 100$ are nearly tied (51 vs 46 picks; median inner-CV gap 0.1 points), whereas
  $C = 1$ is 0.8 points worse.
- **LightGBM:** a learning rate of 1.0 (no shrinkage) was never chosen, because boosting then overshoots and
  diverges (inner-CV accuracy around 47 % in the pilot, Appendix B).

---

## 6. Discussion

### 6.1 Answer to Q1: how much is lost, which condition hurts most, and why

Lab-trained activity recognisers are brittle, and **brittle in a condition-specific way**. Each condition breaks
the features that one group of activities depends on:

| Condition | Damage at worst level | Activities that fail | Why |
|---|---|---|---|
| Orientation | to 28–49 % | Static postures (then everything, for LightGBM) | Postures are defined by the direction of gravity in the phone frame, which rotation scrambles |
| Sampling rate | to 66–71 % | Walking (→ upstairs) | The anti-aliasing filter removes step harmonics; walking starts to look like slower stair climbing |
| Cheap sensor | to 56–64 % (realistic levels: ≤ 3.5 points) | Static postures, walking | A large bias tilts the gravity estimate; clipping truncates walking peaks; small noise averages out |

**Clean accuracy is a poor guide to robustness.** The model with the highest clean accuracy (LightGBM) was the least
robust to rotation, because its axis-aligned splits on gravity features extrapolate arbitrarily. This echoes the
finding of Hendrycks & Dietterich (2019) for image classifiers. Model selection by clean held-out accuracy alone
would have picked the model that fails worst in the most likely deployment condition.

### 6.2 Answer to Q2: can simulated training recover the loss?

- **Yes, for anticipated conditions, and without knowing the condition.** A single model trained on a random mix of
  all simulated conditions recovers most of the loss, almost all of it for sampling. It does not need to know which
  condition or severity it will face.
- **The most complex model benefits most.** Mixed training helps LightGBM by +13.0 points on average (vs +8.4 to +8.7
  for the others) and even improves its clean accuracy. Lower-capacity models pay a small price on clean data
  because they must compromise between versions. *Complexity is valuable when the training data are diverse.*
- **Not for information that is truly lost.** Under strong rotation, static postures cannot be distinguished from
  a single window, whatever the training data (Section 5.4).
- **No, for conditions that were not simulated.** Leaving a factor out of the simulation does not give partial
  robustness to it; it typically makes the model *more* sensitive to it (Section 5.5).

### 6.3 Practical implications

1. **Evaluate robustness explicitly.** Report accuracy under plausible deployment shifts, not only on a held-out
   split of the lab data.
2. **Simulate broadly, and mix.** If a condition can be anticipated, include it in a mixed training set at a range
   of severities; there is no need to know the deployment condition in advance.
3. **Prefer flexible models when training on diverse data**, and robust (smooth) models when the training data
   are narrow.
4. **Address orientation at the feature level as well.** Orientation-invariant features, or signals expressed
   relative to the gravity direction, remove the distribution shift caused by rotation, but they cannot create the
   posture information that rotation destroys.
5. **Be careful with partial augmentation.** Augmenting for one condition can increase sensitivity to another.
   Robustness to unanticipated conditions has to be tested, not assumed.

---

## 7. Limitations and future work

**Alternatives considered.**

- *FT-Transformer* (Gorishniy et al., 2021) would have needed hundreds of GPU-hours for 300 nested runs, and tree
  ensembles are typically as accurate on data of this size (Grinsztajn et al., 2022).
- *A CNN on raw windows* could learn invariances itself, but needs more data and would not share the feature
  pipeline that makes our three models directly comparable.
- *Orientation-invariant features* (magnitudes only, or signals projected onto the gravity direction and the
  horizontal plane) are a feature-level alternative to augmentation. They would remove rotation's distribution
  shift, but not the posture ambiguity identified in Section 5.4.

**Limitations.**

- **Simulated, not real, degradations.** All degradations are simulated for one phone model and one placement
  (waist). S3b shows that simulator–reality mismatch matters, so evaluating on real heterogeneous devices
  (Stisen et al., 2015) is the most important next test.
- **One rotation per recording.** Real phones also move *during* a recording (in a loose pocket or in the hand).
  Time-varying orientation would likely be harder still.
- **Idealised sampling.** We simulate a clean, constant lower rate; real devices also show jitter and irregular
  sampling intervals.
- **Single-window classification.** We classify each 2.56 s window independently. Temporal context (e.g. the
  orientation observed during walking, carried forward into the following static period) could recover some of the
  posture information that a single window lacks.
- **Basic activities only.** Postural transitions were excluded.
- **Small number of test subjects per fold.** With 3 subjects (about 6 recordings) per fold, and one random rotation
  axis per recording, rotation results vary strongly between folds; more recordings or several rotation draws per
  recording would give tighter estimates.

---

## 8. Conclusion

Lab-trained activity recognisers are brittle in a condition-specific way. Orientation is the dominant threat,
because it corrupts the gravity cues that define postures. Lower sampling rates mainly break walking, and realistic
sensor noise is harmless. Clean accuracy is a poor guide to robustness: the most accurate model in the lab
(LightGBM) was the least robust to rotation.

Training on a mix of simulated degradations recovers most of the loss without knowing the condition, and the most
complex model benefits most. But strong rotations destroy posture information outright, and simulating some
conditions does not help, and can hurt, robustness to conditions that were not simulated. **Simulation helps in
the real world only to the extent that it anticipates the real world.**

---

## References

- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. In *ESANN 2013*.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. In *NeurIPS 34*.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In *NeurIPS 35 (Datasets and Benchmarks)*.
- Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. In *ICLR 2019*.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *NeurIPS 30*.
- Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., & Anguita, D. (2016). Transition-aware human activity recognition using smartphones. *Neurocomputing, 171*, 754–767.
- Stisen, A., Blunck, H., Bhattacharya, S., Prentow, T. S., Kjærgaard, M. B., Dey, A., Sonne, T., & Jensen, M. M. (2015). Smart devices are different: Assessing and mitigating mobile sensing heterogeneities for activity recognition. In *SenSys 2015* (pp. 127–140).
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. In *IROS 2017*.
- Um, T. T., Pfister, F. M. J., Pichler, D., Endo, S., Lang, M., Hirche, S., Fietzek, U., & Kulić, D. (2017). Data augmentation of wearable sensor data for Parkinson's disease monitoring using convolutional neural networks. In *ICMI 2017* (pp. 216–220).

---

## Appendix A. Reproducing each table and figure

See [README.md](README.md) for setup and data download. Every number in this report comes from
`results/results.csv` and `results/confusion.csv` (written by `run_experiments.py`).

| Item | Produced by | File |
|---|---|---|
| Table 1 (severity levels) | `config.py` | – |
| Table 3 (S1) | `make_tables.py` → `clean_performance()` | `tables/clean_performance.csv` |
| Tables 4, 6, 9 (per-level accuracy) | means of `accuracy` in `results/results.csv` grouped by `model`, `train_set`, `test_factor`, `test_level` | – |
| Tables 7, 9 (paired differences) | per-fold differences of the factor-averaged accuracy between two training sets; CI = 2.262 × sd / √10 | – |
| Factor averages in Tables 7 and 9 | `make_tables.py` → `training_strategies()` | `tables/training_strategies.csv` |
| Tables 5, 8 (per-class) | `results/confusion.csv`, `f1_<ACTIVITY>` columns of `results/results.csv` | – |
| Table 10 (feature importance) | `make_tables.py` → `feature_importance()` | `tables/feature_importance.csv` |
| Table 11 (hyperparameters) | `make_tables.py` → `hyperparameter_counts()` | `tables/hyperparameter_counts.csv` |
| Figures 1–5 | `make_figures.py` | `figures/fig1_…` to `figures/fig5_…` |
| Appendix B | `pilot_grids.py` | `results/pilot_scores.csv` |

## Appendix B. Hyperparameter pilot

The pilot scored wide grids by **inner-CV accuracy only**, for all 10 training sets on outer folds 0 and 1 (20
grid searches per model):

| Model | Wide grid |
|---|---|
| LR | $C \in \{0.01, 0.1, 1, 10, 100, 1000, 10000\}$ |
| SVM | $C \in \{3, 10, 30, 100, 300\}$ × $\gamma \in \{0.001, 0.003, 0.01\}$ |
| LightGBM | learning rate $\in \{0.01, 0.03, 0.1, 0.3, 1.0\}$ × leaves $\in \{4, 16, 64\}$ |

For LR, the winning $C$ was spread almost evenly between 0.1 and 10⁴ (no value won more than 4 of the 20
searches), confirming that regularisation strength barely matters here; the final grid keeps three widely spaced
values. For the SVM, winners were also spread across the whole grid (no setting won more than 4 of 20 searches),
so the final grid keeps the same $\gamma$ range and a coarser range of $C$. For LightGBM,
mean inner-CV accuracy (averaged over all pilot searches) depended on the learning rate but hardly on the number
of leaves:

| Learning rate | 4 leaves | 16 leaves | 64 leaves |
|---|---|---|---|
| 0.01 | 84.1 % | 86.2 % | 86.3 % |
| 0.03 | 86.3 % | 87.2 % | 87.1 % |
| 0.1 | 87.3 % | 87.6 % | 87.6 % |
| 0.3 | 87.5 % | **87.8 %** | 87.5 % |
| 1.0 | 46.6 % | 47.1 % | 47.4 % |

We therefore fixed 16 leaves and tuned the learning rate over {0.1, 0.3, 1}. (These averages include the degraded
training sets, which is why they are lower than the clean-data accuracies in Table 3.)

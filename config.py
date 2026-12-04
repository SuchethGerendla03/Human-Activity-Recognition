"""Settings shared by every script: paths, seed, windows, degradation levels and training sets."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"              # HAPT v2 RawData: acc_/gyro_expXX_userYY.txt, labels.txt
DATASET_DIR = ROOT / "data" / "datasets"     # the 16 generated feature tables
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
SEED = 90051

FS, WIN, STEP = 50, 128, 64                  # 50 Hz; windows of 2.56 s with 50% overlap
ACTIVITIES = {1: "WALKING", 2: "UPSTAIRS", 3: "DOWNSTAIRS", 4: "SITTING", 5: "STANDING", 6: "LAYING"}
LABELS = list(ACTIVITIES)

# Degradations: 3 factors x 5 severity levels (level 0 = clean)
FACTORS = ("rotation", "sampling", "sensor")
LEVELS = (1, 2, 3, 4, 5)
ROTATION_DEG = {1: 15, 2: 30, 3: 45, 4: 90, 5: 180}     # angle about a random axis
SAMPLING_K = {1: 2, 2: 3, 3: 4, 4: 5, 5: 10}            # keep every k-th reading: 25, 16.7, 12.5, 10, 5 Hz
SENSOR = {  # noise sd, bias sd (g for acc, rad/s for gyro), gain-error sd, clipping range (None = no clipping)
    1: dict(noise_acc=0.002, noise_gyro=0.002, bias_acc=0.02, bias_gyro=0.02, gain=0.01, clip_acc=None, clip_gyro=None),
    2: dict(noise_acc=0.005, noise_gyro=0.005, bias_acc=0.05, bias_gyro=0.05, gain=0.02, clip_acc=None, clip_gyro=None),
    3: dict(noise_acc=0.01, noise_gyro=0.01, bias_acc=0.10, bias_gyro=0.10, gain=0.05, clip_acc=None, clip_gyro=None),
    4: dict(noise_acc=0.02, noise_gyro=0.02, bias_acc=0.20, bias_gyro=0.20, gain=0.10, clip_acc=1.5, clip_gyro=4.36),
    5: dict(noise_acc=0.05, noise_gyro=0.05, bias_acc=0.40, bias_gyro=0.40, gain=0.20, clip_acc=1.25, clip_gyro=2.18),
}
VERSIONS = [("clean", 0)] + [(f, lv) for f in FACTORS for lv in LEVELS]     # the 16 dataset versions


def version_name(factor, level):
    return "clean" if factor == "clean" else f"{factor}_{level}"


# Training sets: which versions a training window may be drawn from (one version per window)
TRAINING_SETS = {
    "clean": [("clean", 0)],                                                       # Sections 1-2
    "mixed": VERSIONS,                                                             # Section 3a
    **{f"without_{f}": [v for v in VERSIONS if v[0] != f] for f in FACTORS},       # Section 3b
    **{f"rotation_{lv}": [("rotation", lv)] for lv in LEVELS},                     # Section 3c
}

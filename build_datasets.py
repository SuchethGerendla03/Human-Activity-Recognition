"""Step 1: raw recordings -> the clean dataset + 15 degraded versions in data/datasets/ (~30 s).

Each CSV holds subject, exp, start, activity and the 111 unscaled features; row i is the same 2.56 s window
in every file, so training sets can mix versions window by window.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from config import DATASET_DIR, VERSIONS, version_name
from degrade import degrade
from preprocess import extract_features, load_raw, make_windows


def build(version):
    factor, level = version
    labels, recordings = load_raw()
    ids, total, body, gyro = make_windows(labels, recordings, None if factor == "clean" else degrade(factor, level))
    df = pd.concat([ids, extract_features(total, body, gyro)], axis=1).sort_values(["subject", "exp", "start"])
    df.to_csv(DATASET_DIR / f"{version_name(*version)}.csv", index=False)      # full precision
    return df


if __name__ == "__main__":
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        dfs = list(ex.map(build, VERSIONS))
    ids = ["subject", "exp", "start", "activity"]
    assert all(df[ids].equals(dfs[0][ids]) for df in dfs), "versions must have identical rows"
    print(f"{len(dfs)} datasets x {len(dfs[0])} windows x {dfs[0].shape[1] - 4} features, "
          f"{dfs[0]['subject'].nunique()} subjects, missing values: {sum(int(df.isna().sum().sum()) for df in dfs)}")

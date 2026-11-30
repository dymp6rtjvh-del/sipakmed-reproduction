"""Data loading for the SIPaKMeD reproduction.

Paper: Plissiti et al., "SIPaKMeD: A new dataset for feature and image based
classification of normal and pathological cervical cells in Pap smear images",
ICIP 2018 (Section 3.1: cell features; Section 3.2: cropped RGB cell images).
"""
from pathlib import Path
import numpy as np
import pandas as pd

# Class order used throughout. Abnormal = koilocytotic + dyskeratotic (paper Sec. 2.2).
CLASSES = ["Superficial-Intermediate", "Parabasal", "Koilocytotic", "Dyskeratotic", "Metaplastic"]
FEAT_PREFIX = {
    "Superficial-Intermediate": "SUP_INT",
    "Parabasal": "PARABASAL",
    "Koilocytotic": "KOILOCYTOTIC",
    "Dyskeratotic": "DYSKERATOTIC",
    "Metaplastic": "METAPLASTIC",
}
ABNORMAL = {"Koilocytotic", "Dyskeratotic"}

# 26 features per region, in the column order given in Description_of_Features.pdf
SHAPE = ["area", "major_axis", "minor_axis", "eccentricity", "orientation",
         "equiv_diameter", "solidity", "extent"]
TEXTURE = []
for ch in ["R", "G", "B"]:
    TEXTURE += [f"{ch}_mean_intensity", f"{ch}_avg_contrast", f"{ch}_smoothness",
                f"{ch}_third_moment", f"{ch}_uniformity", f"{ch}_entropy"]
FEATURE_NAMES = SHAPE + TEXTURE  # 8 + 18 = 26


def load_cell_features(feat_dir: str | Path) -> pd.DataFrame:
    """One row per cell: class, image_id, cell_id, group, nuclei (nuc_*) and cytoplasm (cyt_*) features.

    `group` identifies the source cluster image (class + image id). Cells cropped from the same
    cluster image share a group; grouped CV keeps them on the same side of the split.
    """
    feat_dir = Path(feat_dir)
    rows = []
    for cls in CLASSES:
        p = FEAT_PREFIX[cls]
        nuc = pd.read_csv(feat_dir / f"{p}_NUCLEI_FEAT.dat", header=None)
        cyt = pd.read_csv(feat_dir / f"{p}_CYTOPLASM_FEAT.dat", header=None)
        assert nuc.shape[1] == 28 and cyt.shape[1] == 28, "expected 2 id columns + 26 features"
        nuc.columns = ["image_id", "cell_id"] + [f"nuc_{f}" for f in FEATURE_NAMES]
        cyt.columns = ["image_id", "cell_id"] + [f"cyt_{f}" for f in FEATURE_NAMES]
        df = nuc.merge(cyt, on=["image_id", "cell_id"], validate="one_to_one")
        df.insert(0, "label", cls)
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.insert(1, "y", df["label"].map({c: i for i, c in enumerate(CLASSES)}))
    df.insert(2, "group", df["label"] + "_" + df["image_id"].astype(str))
    df.insert(3, "abnormal", df["label"].isin(ABNORMAL).astype(int))
    return df


def feature_columns(df: pd.DataFrame, which: str) -> list[str]:
    if which == "nuclei":
        return [c for c in df.columns if c.startswith("nuc_")]
    if which == "cytoplasm":
        return [c for c in df.columns if c.startswith("cyt_")]
    if which == "both":
        return [c for c in df.columns if c.startswith(("nuc_", "cyt_"))]
    raise ValueError(which)

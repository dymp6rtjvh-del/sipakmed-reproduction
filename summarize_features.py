"""Recompute per-fold accuracies for the feature experiments from saved out-of-fold predictions."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from data import load_cell_features

df = load_cell_features("../data/Features_CELL"); y = df.y.to_numpy(); g = df.group.to_numpy()
rows = []
for f in sorted(Path("../results_feat").glob("preds_*.npy")):
    _, feats, model, split, s = f.stem.split("_"); seed = int(s[1:])
    sp = StratifiedKFold(5, shuffle=True, random_state=seed) if split == "stratified" else StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    p = np.load(f)
    acc = [float((p[te] == y[te]).mean()) for _, te in sp.split(df, y, g)]
    rows.append(dict(features=feats, model=model, split=split, seed=seed, fold_acc=acc,
                     mean=float(np.mean(acc)), sd=float(np.std(acc, ddof=1))))
    print(f"{feats:9s} {model} {split:10s}: {100*np.mean(acc):.2f} +/- {100*np.std(acc, ddof=1):.2f}")
Path("../results_feat/summary.json").write_text(json.dumps(rows, indent=1))

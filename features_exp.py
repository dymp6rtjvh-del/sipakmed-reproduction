"""Reproduce Table 2 rows 'Nuclei' and 'Cytoplasm' (SVM and MLP on hand-crafted cell features).

Paper Sec. 3.1.1 (SVM): RBF kernel, C in {0.05,0.1,0.5,1,2,5,10,15,20,40}, kernel parameter in
{1,2,4,8,10,15,20,30,40,50}, chosen by 5-fold CV; one-vs-one multiclass voting.
Paper Sec. 3.1.2 (MLP): tanh hidden layers (1-10 layers x 10-50 neurons, all same width),
softmax output, 10% of training set for validation, early stopping.
Outer evaluation: 5-fold CV, accuracy mean +/- SD over folds (Table 2).

Usage: python src/features_exp.py --split stratified|grouped --seeds 0 1 2
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from data import load_cell_features, feature_columns

warnings.filterwarnings("ignore", category=ConvergenceWarning)

C_GRID = [0.05, 0.1, 0.5, 1, 2, 5, 10, 15, 20, 40]
# The paper's kernel values (1..50) are too large to be sklearn gamma on standardized data; they match
# MATLAB's KernelScale s, where K = exp(-||x-z||^2 / s^2). So gamma = 1/s^2. (Logged in deviations.md)
S_GRID = [1, 2, 4, 8, 10, 15, 20, 30, 40, 50]
GAMMA_GRID = [1.0 / s**2 for s in S_GRID]
# Reduced MLP architecture grid (paper: 1-10 layers x {10,20,30,40,50}); see deviations.md
MLP_LAYERS = [1, 2, 3, 5]
MLP_WIDTHS = [10, 20, 30, 40, 50]


def outer_splitter(kind, seed):
    if kind == "stratified":
        return StratifiedKFold(5, shuffle=True, random_state=seed)
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed)


def inner_splitter(kind, seed):
    if kind == "stratified":
        return StratifiedKFold(5, shuffle=True, random_state=seed + 1000)
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed + 1000)


def make_model(name, seed):
    if name == "svm":
        pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", decision_function_shape="ovo"))
        grid = {"svc__C": C_GRID, "svc__gamma": GAMMA_GRID}
    else:
        pipe = make_pipeline(StandardScaler(), MLPClassifier(
            activation="tanh", solver="adam", early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=30, max_iter=1000, random_state=seed))
        grid = {"mlpclassifier__hidden_layer_sizes": [(w,) * l for l in MLP_LAYERS for w in MLP_WIDTHS]}
    return pipe, grid


def run(df, which, model, split, seed):
    X = df[feature_columns(df, which)].to_numpy(float)
    y = df["y"].to_numpy()
    g = df["group"].to_numpy()
    accs, preds, chosen = [], np.empty_like(y), []
    for tr, te in outer_splitter(split, seed).split(X, y, g):
        pipe, grid = make_model(model, seed)
        gs = GridSearchCV(pipe, grid, cv=inner_splitter(split, seed), scoring="accuracy", n_jobs=2)
        gs.fit(X[tr], y[tr], groups=g[tr] if split == "grouped" else None)
        p = gs.predict(X[te])
        preds[te] = p
        accs.append(float((p == y[te]).mean()))
        chosen.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in gs.best_params_.items()})
    return accs, preds, chosen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default="data/Features_CELL")
    ap.add_argument("--split", default="stratified", choices=["stratified", "grouped"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--features", nargs="+", default=["nuclei", "cytoplasm", "both"])
    ap.add_argument("--models", nargs="+", default=["svm", "mlp"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = load_cell_features(a.feat_dir)
    assert len(df) == 4049, len(df)
    out = Path(a.out); out.mkdir(exist_ok=True)
    results = []
    for feats in a.features:
        for model in a.models:
            for seed in a.seeds:
                t = time.time()
                accs, preds, chosen = run(df, feats, model, a.split, seed)
                r = dict(features=feats, model=model, split=a.split, seed=seed, fold_acc=accs,
                         mean=float(np.mean(accs)), sd=float(np.std(accs, ddof=1)),
                         best_params=chosen, seconds=round(time.time() - t, 1))
                results.append(r)
                np.save(out / f"preds_{feats}_{model}_{a.split}_s{seed}.npy", preds)
                print(f"{feats:9s} {model} {a.split} seed{seed}: {100*r['mean']:.2f} +/- {100*r['sd']:.2f}  ({r['seconds']}s)", flush=True)
    (out / f"features_{a.split}.json").write_text(json.dumps(results, indent=1))

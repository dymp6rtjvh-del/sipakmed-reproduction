"""Results tables, figures and the screening-triage extension.

Extension (not in the paper): use the 5-class model's out-of-fold probabilities as a
normal-vs-abnormal triage score, P(abnormal) = P(koilocytotic) + P(dyskeratotic), the use case for
screening support at peripheral centres. Evaluate under grouped CV (no source-image leakage):
AUROC, sensitivity/specificity, calibration, with 95% CIs from a cluster bootstrap over source images.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report, brier_score_loss
from cnn_exp import load
from data import CLASSES

R = Path("../results_img"); F = Path("../figures"); F.mkdir(exist_ok=True)
SHORT = ["Sup-Int", "Parabasal", "Koilocytotic", "Dyskeratotic", "Metaplastic"]
ABN = [2, 3]
rng = np.random.default_rng(0)
TARGET_SENS = 0.99  # screening triage: missing an abnormal cell is the costly error


def cluster_boot(fn, y, s, g, n=2000):
    ug = np.unique(g); idx_by_g = {k: np.where(g == k)[0] for k in ug}
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by_g[k] for k in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(fn(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5])


def sens_spec(y, pred):
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    return tp / (tp + fn), tn / (tn + fp)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


if __name__ == "__main__":
    X, y, g, *_ = load("../data/cells_128.npz")
    out = {}
    fig_cm, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, split in zip(axes, ["stratified", "grouped"]):
        f = R / f"probs_finetune_{split}_s0.npy"
        if not f.exists():
            continue
        P = np.load(f)
        assert not np.isnan(P).any(), f"incomplete folds in {f}"
        pred = P.argmax(1)
        rep = classification_report(y, pred, target_names=SHORT, output_dict=True, digits=4)
        cm = confusion_matrix(y, pred)
        out[split] = {"per_class": {k: rep[k] for k in SHORT}, "macro_f1": rep["macro avg"]["f1-score"],
                      "pooled_accuracy": rep["accuracy"], "confusion": cm.tolist()}
        im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] / cm[i].sum() > 0.6 else "black")
        ax.set_xticks(range(5), SHORT, rotation=35, ha="right"); ax.set_yticks(range(5), SHORT)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"ResNet-18, {split} 5-fold CV\naccuracy {100*rep['accuracy']:.1f}%, macro-F1 {rep['macro avg']['f1-score']:.3f}")
    fig_cm.tight_layout(); fig_cm.savefig(F / "confusion_matrices.png", dpi=200)

    # ---- Extension: triage under grouped CV ----
    P = np.load(R / "probs_finetune_grouped_s0.npy")
    yb = np.isin(y, ABN).astype(int)
    s = P[:, ABN].sum(1)
    auc = roc_auc_score(yb, s)
    auc_ci = cluster_boot(roc_auc_score, yb, s, g)
    se, sp = sens_spec(yb, (s >= 0.5).astype(int))
    se_ci = cluster_boot(lambda a, b: sens_spec(a, (b >= 0.5).astype(int))[0], yb, s, g)
    sp_ci = cluster_boot(lambda a, b: sens_spec(a, (b >= 0.5).astype(int))[1], yb, s, g)
    # High-sensitivity operating point: threshold set on the OTHER folds' out-of-fold scores
    # (cross-fitted), so the cell being scored did not choose its own threshold.
    from sklearn.model_selection import StratifiedGroupKFold
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    pred95 = np.zeros_like(yb)
    for tr, te in folds:
        thr = np.quantile(s[tr][yb[tr] == 1], 1 - TARGET_SENS)  # target sensitivity on the other folds
        pred95[te] = (s[te] >= thr).astype(int)
    se95, sp95 = sens_spec(yb, pred95)
    brier = brier_score_loss(yb, s); e = ece(yb, s)
    out["triage_grouped"] = dict(n_abnormal=int(yb.sum()), n_normal_or_benign=int((1 - yb).sum()),
                                 auroc=auc, auroc_ci=auc_ci.tolist(),
                                 sens_at_0p5=se, sens_ci=se_ci.tolist(), spec_at_0p5=sp, spec_ci=sp_ci.tolist(),
                                 target_sens=TARGET_SENS, sens_crossfit=se95, spec_crossfit=sp95, brier=brier, ece=e)
    # stratified comparison for the same triage score
    Ps = np.load(R / "probs_finetune_stratified_s0.npy")
    out["triage_stratified_auroc"] = roc_auc_score(yb, Ps[:, ABN].sum(1))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    fpr, tpr, _ = roc_curve(yb, s)
    ax[0].plot(fpr, tpr, lw=2, label=f"Grouped CV, AUROC {auc:.3f} ({auc_ci[0]:.3f}-{auc_ci[1]:.3f})")
    ax[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax[0].scatter([1 - sp95], [se95], c="k", zorder=3, label=f"Cross-fitted {int(TARGET_SENS*100)}%-sens. threshold:\nsens {se95:.3f}, spec {sp95:.3f}")
    ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("Sensitivity"); ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set_title("Triage: abnormal (koilocytotic/dyskeratotic)\nvs normal/benign cells")
    bins = np.linspace(0, 1, 11); mid = (bins[:-1] + bins[1:]) / 2; obs = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (s >= lo) & (s <= hi if hi == 1 else s < hi)
        obs.append(yb[m].mean() if m.sum() >= 10 else np.nan)
    ax[1].plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax[1].plot(mid, obs, marker="s", lw=2)
    ax[1].set_xlabel("Predicted P(abnormal)"); ax[1].set_ylabel("Observed fraction abnormal")
    ax[1].set_title(f"Calibration (Brier {brier:.3f}, ECE {e:.3f})")
    fig.tight_layout(); fig.savefig(F / "triage_roc_calibration.png", dpi=200)
    Path("../results_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["triage_grouped"], indent=1, default=float))
    for k in ("stratified", "grouped"):
        if k in out:
            print(k, "pooled acc", round(100 * out[k]["pooled_accuracy"], 2), "macro-F1", round(out[k]["macro_f1"], 4),
                  {c: round(out[k]["per_class"][c]["recall"], 3) for c in SHORT})

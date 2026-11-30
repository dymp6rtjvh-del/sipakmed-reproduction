"""Image-based experiments (paper Sec. 3.2 CNN on RGB crops; Sec. 3.3 deep features + SVM).

Deviations from the paper (details in notes/deviations.md):
- Paper trains VGG-19 on SIPaKMeD for 200,000 SGD iterations (GPU). This run is CPU-only, so the CNN
  is an ImageNet-pretrained ResNet-18 fine-tuned for a few epochs.
- Deep features: the paper uses its own SIPaKMeD-trained VGG-19; here an ImageNet-pretrained VGG-19 is
  used frozen (conv5 pre-activations, sum-pooled -> PCA 256 -> RBF SVM), with PCA/scaling/SVM tuning
  fitted inside each training fold only.

Usage:
  python src/cnn_exp.py finetune --split stratified|grouped --seed 0
  python src/cnn_exp.py deepfeat --split stratified|grouped --seed 0
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from data import CLASSES

DEV = "cuda" if torch.cuda.is_available() else "cpu"  # uses a GPU (e.g. Colab) when present
if DEV == "cpu":
    torch.set_num_threads(max(1, torch.get_num_threads()))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(npz):
    d = np.load(npz)
    y = np.array([CLASSES.index(c) for c in d["label"]])
    groups = np.array([f"{c}_{i}" for c, i in zip(d["label"], d["image_id"])])
    return d["X"], y, groups, d["label"], d["image_id"], d["cell_id"]


def splits(kind, seed, X, y, g):
    s = StratifiedKFold(5, shuffle=True, random_state=seed) if kind == "stratified" \
        else StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    return list(s.split(X, y, g))


def to_tensor(X, size):
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    if t.shape[-1] != size:
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return (t - MEAN) / STD


def flip_augment(x):
    """Paper Sec. 3.2: horizontal, vertical or both flips. Applied on the fly (random choice per image)."""
    hf = torch.rand(x.shape[0], device=x.device) < 0.5
    vf = torch.rand(x.shape[0], device=x.device) < 0.5
    x = x.clone()
    x[hf] = x[hf].flip(-1)
    x[vf] = x[vf].flip(-2)
    return x


def finetune_fold(Xtr, ytr, Xte, args, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=5)
    if args.freeze_stem:
        # CPU budget: keep the ImageNet stem + layer1 fixed (generic edge/colour filters), train the rest
        for mod in (model.conv1, model.bn1, model.layer1):
            for p in mod.parameters():
                p.requires_grad = False
    model = model.to(DEV)
    xtr, xte = to_tensor(Xtr, args.size), to_tensor(Xte, args.size)
    ytr_t = torch.from_numpy(ytr).long()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    for ep in range(args.epochs):
        model.train()
        if args.freeze_stem:
            model.bn1.eval(); model.layer1.eval()  # keep frozen BatchNorm statistics fixed too
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), args.bs):
            idx = perm[i:i + args.bs]
            loss = F.cross_entropy(model(flip_augment(xtr[idx].to(DEV))), ytr_t[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        print(f"   epoch {ep+1}/{args.epochs} train loss {tot/len(xtr):.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        # test-time: average over the 4 flip variants (same transforms as training augmentation)
        probs = 0
        for hf in (False, True):
            for vf in (False, True):
                x = xte
                if hf: x = x.flip(-1)
                if vf: x = x.flip(-2)
                probs = probs + torch.cat([F.softmax(model(x[i:i+256].to(DEV)), 1).cpu() for i in range(0, len(x), 256)])
    return (probs / 4).numpy()


def vgg_conv5_features(X, size):
    """ImageNet VGG-19, conv5_4 pre-activation, sum-pooled over space -> 512-d (paper Sec. 3.3)."""
    m = timm.create_model("vgg19.tv_in1k", pretrained=True).eval().to(DEV)
    body = m.features[:-2]  # drop final ReLU and MaxPool -> conv5_4 pre-activation
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            out.append(body(to_tensor(X[i:i+128], size).to(DEV)).sum(dim=(2, 3)).cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["finetune", "deepfeat"])
    ap.add_argument("--npz", default="../data/cells_128.npz")
    ap.add_argument("--split", default="stratified", choices=["stratified", "grouped"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=80)  # paper: 80x80 input
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=50)    # paper: batch size 50
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--freeze_stem", type=int, default=1)
    ap.add_argument("--out", default="../results_img")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    X, y, g, *_ = load(a.npz)
    sp = splits(a.split, a.seed, X, y, g)
    tag = f"{a.mode}_{a.split}_s{a.seed}"
    probs = np.full((len(y), 5), np.nan)
    fold_acc = []
    t0 = time.time()
    feats = vgg_conv5_features(X, a.size) if a.mode == "deepfeat" else None
    if feats is not None:
        print(f"features {feats.shape} in {time.time()-t0:.0f}s", flush=True)
    for k in a.folds:
        tr, te = sp[k]
        t = time.time()
        if a.mode == "finetune":
            p = finetune_fold(X[tr], y[tr], X[te], a, a.seed)
        else:
            pipe = make_pipeline(StandardScaler(), PCA(256, random_state=a.seed),
                                 SVC(kernel="rbf", probability=True, random_state=a.seed))
            inner = StratifiedKFold(3, shuffle=True, random_state=a.seed) if a.split == "stratified" \
                else StratifiedGroupKFold(3, shuffle=True, random_state=a.seed)
            gs = GridSearchCV(pipe, {"svc__C": [1, 5, 10, 40], "svc__gamma": ["scale", 1/256/4, 4/256]},
                              cv=inner, n_jobs=2)
            gs.fit(feats[tr], y[tr], groups=g[tr] if a.split == "grouped" else None)
            p = gs.predict_proba(feats[te])
            print("   best", gs.best_params_, flush=True)
        probs[te] = p
        acc = float((p.argmax(1) == y[te]).mean())
        fold_acc.append(acc)
        print(f"{tag} fold {k}: acc {100*acc:.2f}  ({time.time()-t:.0f}s)", flush=True)
        np.save(out / f"probs_{tag}.npy", probs)
    res = dict(mode=a.mode, split=a.split, seed=a.seed, folds=a.folds, fold_acc=fold_acc,
               mean=float(np.mean(fold_acc)), sd=float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else None,
               args=vars(a), seconds=round(time.time() - t0))
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("mean", "sd", "seconds")}))

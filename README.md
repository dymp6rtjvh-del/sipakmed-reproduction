# Reproducing SIPaKMeD (Plissiti et al., ICIP 2018): Pap smear cell classification, with a leakage check and an abnormal-cell triage extension

**Paper.** M. E. Plissiti, P. Dimitrakopoulos, G. Sfikas, C. Nikou, O. Krikoni, A. Charchanti. *SIPaKMeD: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images.* IEEE ICIP 2018, pp. 3144–3148. doi:10.1109/ICIP.2018.8451588

**Dataset.** SIPaKMeD: 4,049 single cells cropped from 966 Pap smear cluster images, in 5 classes (superficial-intermediate, parabasal, koilocytotic, dyskeratotic, metaplastic). It is publicly available from the authors at https://www.cs.uoi.gr/~marina/sipakmed.html, on condition that the paper above is cited. Data files are **not** included in this repository.

## Summary

The paper's Table 2 reproduces on CPU. The hand-crafted-feature SVMs land within about 2 percentage points (pp) of the published accuracies. A short fine-tune of a pretrained CNN slightly exceeds the paper's CNN. Generic ImageNet deep features plus an SVM match the paper's deep-feature result. The MLP beats the paper by about 5 pp, most likely because Adam with early stopping and nested architecture selection trains it better than the paper's scaled-conjugate-gradient setup. As in the paper, koilocytotic cells are the hardest class.

Two things the paper did not test:

1. **Leakage.** Several cells are cropped from each cluster image (median 3, up to 26). Random cell-level folds can therefore put cells from the same image in both training and test. Here that happened for about 88% of test-fold source images. Keeping each image's cells together (grouped CV) lowers accuracy consistently but modestly. For the CNN, the drop is 0.89 pp averaged over 3 seeds (96.81% → 95.92%; range 0.86–0.91 pp). The hand-crafted-feature SVMs drop by 1.2–1.8 pp (single seed). Published SIPaKMeD accuracies from random cell-level folds are therefore slightly optimistic. The drop is small because most of the signal is genuine cell morphology.
2. **Screening triage.** Using the 5-class model as a normal/benign vs abnormal (koilocytotic + dyskeratotic) triage score under grouped CV gives an AUROC of about 0.998. At a threshold set for 99% sensitivity, sensitivity is 0.988 and specificity 0.954. Most of the abnormal cells it misses are koilocytes called metaplastic.

Full numbers, all generated from the run outputs: **[RESULTS.md](RESULTS.md)**.

![Leakage comparison](figures/leakage_comparison.png)
![Triage ROC and calibration](figures/triage_roc_calibration.png)
![Confusion matrices](figures/confusion_matrices.png)

## What was reproduced

| Paper section | Method | Script |
|---|---|---|
| 3.1.1 | RBF-SVM (one-vs-one) on 26 nucleus or 26 cytoplasm features; C and kernel scale chosen by nested 5-fold CV | `src/features_exp.py` |
| 3.1.2 | tanh MLP on the same features; architecture chosen by nested CV; 10% validation with early stopping | `src/features_exp.py` |
| 3.2.1 | CNN on 80×80 RGB crops with flip augmentation | `src/cnn_exp.py finetune` |
| 3.3 | Deep convolutional features (VGG-19 conv5, sum-pooled) → PCA 256 → RBF-SVM | `src/cnn_exp.py deepfeat` |
| — (extension) | Grouped CV by source image; abnormal-cell triage metrics with cluster-bootstrap CIs and calibration | `src/analyze.py`, `src/make_tables.py` |

Every departure from the paper is listed in **[notes/deviations.md](notes/deviations.md)**. The most important ones:

- **CNN training.** The paper trained a VGG-19 for 200,000 iterations on a GPU. Here an ImageNet-pretrained ResNet-18 is fine-tuned for 4 epochs on a 2-core CPU.
- **Deep features.** These come from an ImageNet-only VGG-19 rather than the authors' cell-trained network.
- **Folds.** The paper's fold assignment was not published.

## How to run

**Easiest: Google Colab (free GPU).** Open `colab_run.ipynb` in Colab (File → Open notebook → GitHub tab, then paste this repo's URL), switch the runtime to GPU, and click Run all. It downloads the data, runs every experiment and rebuilds `RESULTS.md` and the figures.

**Locally** (Python 3.10+; macOS/Linux need `bsdtar`, which ships with macOS; on Ubuntu run `sudo apt install libarchive-tools`):

```bash
pip install -r requirements.txt
bash download_data.sh            # ~5.2 GB from the authors' site; builds data/cells_128.npz
cd src
python features_exp.py --feat_dir ../data/Features_CELL --split stratified --seeds 0 --out ../results_feat
python features_exp.py --feat_dir ../data/Features_CELL --split grouped --seeds 0 --models svm --features nuclei cytoplasm --out ../results_feat
python summarize_features.py
for s in 0 1 2; do for sp in stratified grouped; do python cnn_exp.py finetune --split $sp --seed $s --epochs 4; done; done
python cnn_exp.py deepfeat --split stratified; python cnn_exp.py deepfeat --split grouped
python analyze.py && python make_tables.py
```

The reported results were produced on a 2-core CPU. Runtime there was about 4–7 minutes per feature-model run, about 9 minutes per 5-fold CNN run and about 4 minutes per deep-feature run. On a GPU the CNN runs take about 1–2 minutes. GPU runs and different library versions can shift results slightly, within run-to-run noise.

## Interpretation and limitations

- **Cell-level, curated crops.** Every image is a single, manually cropped, expert-labelled cell. A real screening pipeline must first detect and segment cells on whole slides, where overlap, debris and staining variation make the task harder. These accuracies are an upper bound for that setting.
- **One site, one acquisition setup, no slide or patient IDs.** Grouping by cluster image is the closest available unit, but several cluster images may come from the same patient. Grouped CV therefore removes some leakage, not necessarily all of it. External validation on another dataset (Herlev, or liquid-based cytology sets) is the next step before any claim about generalization.
- **Class balance.** The dataset is roughly balanced across the five classes, unlike real smears, where abnormal cells are rare. Predictive values in practice would differ from the sensitivity and specificity reported here.
- **Labels.** Labels are expert cytomorphological classifications, not confirmed by histology or HPV testing.
- **The extension's threshold.** It was chosen with a cross-fitted procedure using out-of-fold scores from the other folds, a light form of reuse. It should be re-estimated on independent data.

## Reporting

This is a technical reproduction, not a clinical validation study. A write-up should follow the relevant CLAIM / TRIPOD+AI items (data source, partitioning at the source-image level, reference standard, performance with CIs, calibration, limitations).

## Citation

If you use this code, cite the original SIPaKMeD paper (the dataset's condition of use).

## License

Code: MIT (see `LICENSE`). Dataset: subject to the SIPaKMeD terms of use above.

# Interpretable EEG Seizure Detection with Recording-Disjoint Validation

**Biomedical Signal Processing · Fall 2026 course design project**  
**Author:** CAO Zhi · **Student ID:** 2315102002  
**Public GitHub repository:** <https://github.com/Suco-ie/bmesp-eeg-seizure-detection>

This repository is a complete, reproducible biomedical signal processing study. It distinguishes ictal EEG from non-ictal EEG using public data, classical signal processing, interpretable features, three classifiers, rigorous recording-level validation, and an explicit leakage audit.

The main result is obtained from 11,500 EEG segments in 500 recordings. On held-out recordings, the random forest reaches **F1 = 0.9473**, **balanced accuracy = 0.9665**, **ROC-AUC = 0.9951**, and **PR-AUC = 0.9860**. These numbers are descriptive results on one benchmark, not evidence of clinical readiness.

## 1. Requirements

- Python 3.10 or newer (tested with Python 3.13.2 on 64-bit Windows 11)
- About 150 MB of free disk space for the environment, raw data, outputs, and documents
- A network connection only for the initial package installation and, if the bundled data are removed, `scripts/download_data.py`

The analysis was executed with NumPy 2.2.3, SciPy 1.16.0, pandas 2.3.0, scikit-learn 1.6.1, Matplotlib 3.10.1, joblib 1.4.2, and threadpoolctl 3.5.0. Exact versions are pinned in `requirements.txt`.

## 2. Quick start

Run every command from the project root, the directory containing `run_experiments.py`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\\download_data.py
python run_experiments.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_data.py
python run_experiments.py
```

If `python` is not recognised on Windows, use `py -3.13` in place of `python`. If PowerShell blocks activation, either run `Set-ExecutionPolicy -Scope Process Bypass` in that PowerShell window or call `.venv\Scripts\python.exe` directly without activation.

The raw archive and extracted CSV are bundled, so `download_data.py` normally only verifies them. Delete both files under `data/raw/` first if you want to test a fresh download. The script checks the archive and CSV SHA-256 digests before accepting the download.

`run_experiments.py` takes no arguments and writes only below `results/`. On the workstation used for the report it took about 70 seconds with a warm filesystem cache. Most of that wall time is the 2,000-draw recording-cluster bootstrap; the five forest fits themselves take about one second each.

## 3. What gets executed

| Stage | Implementation | Main design choice |
|---|---|---|
| Acquisition understanding | `data.py` | Load CSV; require 11,500 × 178 samples, labels 1–5, finite values, no missing cells |
| Provenance reconstruction | `data.py` | Parse the mirror's identifier column into 500 recording groups of 23 pure segments |
| Preprocessing | `preprocessing.py` | Fourth-order Butterworth prototype, 0.5–40 Hz, second-order sections, forward–backward `sosfiltfilt` |
| Time features | `features.py` | 19 amplitude, shape, Hjorth, autocorrelation, Teager, and energy-entropy features |
| Spectral features | `features.py` | Hann-window Welch PSD; 18 band-power and spectral-shape features |
| Classification | `models.py` | Logistic regression, RBF SVM, and random forest with balanced class weights |
| Evaluation | `models.py`, `run_experiments.py` | Five recording-disjoint folds; cluster bootstrap; leakage, weighting, and feature ablations |
| Figures and tables | `plots.py`, `run_experiments.py` | Eight PNG figures, CSV tables, compressed out-of-fold scores, and `summary.json` |

### Data and binary target

The Kaggle CSV has one leading identifier column, 178 signal columns `X1`–`X178`, and label `y`. Labels 1–5 each occur 2,300 times. For detection, label 1 is the positive **seizure** class (2,300 segments; 20%) and labels 2–5 become **non-seizure** (9,200; 80%). The identifier strings are never used as predictive features.

The CSV is a segmented, downsampled representation rather than continuous clinical recordings. The documented nominal sampling rate is 173.61 Hz, so 178 samples span about 1.025 s. The original UCI description starts with 4097-sample, 23.6 s recordings and divides them into 23 one-second blocks of 178 samples. We therefore report 11,500 segments, not 500 rows. The slide's phrase “500 segments” is inconsistent with the downloadable file and original documentation; the code checks the actual file.

### Why the identifier column matters

The Kaggle mirror prepends strings such as `X21.V1.791`. Reading them as `<chunk>.<version>.<suffix>` recovers exactly 500 groups with 23 segments each. Every group has one raw label and 23 distinct chunk indices. Suffix-less identifiers form five additional provenance keys; one is `V1_no_suffix` (label 5), and `V11_no_suffix` through `V14_no_suffix` complete labels 4, 3, 2, and 1. This structure matches the documented 500 recordings and prevents sibling segments of one recording from crossing the train–validation boundary.

### Preprocessing

Each segment is filtered along time with a fourth-order Butterworth band-pass prototype implemented as second-order sections. `sosfiltfilt` runs the filter forward and backward, so phase is preserved and the effective magnitude response is squared. Pass-band edges are 0.5 and 40 Hz. No segments are discarded and no supervised artifact removal is performed. Figure 2 in the report shows one deterministic, amplitude-typical filtered segment from each raw class.

### Feature extraction

All features are computed independently for each filtered segment.

- **Time domain (19):** mean absolute amplitude, RMS, median absolute deviation, skewness, excess kurtosis, interquartile range, peak-to-peak amplitude, maximum absolute amplitude, crest factor, form factor, zero-crossing rate, Hjorth activity/mobility/complexity, mean absolute first difference, two log-Teager summaries, lag-1 autocorrelation, and normalized instantaneous-energy entropy.
- **Spectral domain (18):** total power and absolute delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), and low-gamma (30–40 Hz) powers on a log scale; five relative band powers; spectral centroid, bandwidth, entropy, 95% power roll-off, dominant frequency, flatness, and a beta-plus-gamma to delta-plus-theta ratio.

The Welch PSD uses a 128-sample Hann window, 64-sample overlap, and 512-point FFT. Energies are expressed in the amplitude units of the supplied file; the file does not document a physical unit, so amplitudes are not labelled microvolts.

### Classifiers and validation

| Model | Specification | Decision rule |
|---|---|---|
| Logistic regression | Training-fold `StandardScaler`, L2 penalty, C = 1, lbfgs, `class_weight='balanced'` | Probability ≥ 0.5 |
| RBF SVM | Training-fold `StandardScaler`, C = 1, gamma = scale, `class_weight='balanced'` | Decision value ≥ 0 |
| Random forest | 400 trees, `min_samples_leaf=2`, `max_features='sqrt'`, bootstrap, `class_weight='balanced_subsample'` | Seizure probability ≥ 0.5 |

Hyperparameters are fixed in advance; the outer validation folds are never used to choose them. `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` produces about 100 held-out recordings per fold while preserving class balance. The code asserts that train and validation group sets are disjoint. Each of the 500 recordings is scored exactly once, giving one out-of-fold score per segment. Scaling is fitted only on each training fold.

The report also fits the same forest on a leaky row-level `StratifiedKFold(5)` split. That comparison is diagnostic only and is never used to claim performance.

## 4. Outputs

After a successful run, expect these files:

| Path | Contents |
|---|---|
| `results/summary.json` | Machine-readable dataset, configuration, metrics, confidence intervals, error analysis, hashes, and software versions |
| `results/tables/main_performance.csv` | Primary metrics and confusion counts for the three models |
| `results/tables/main_performance_ci.csv` | 95% recording-cluster bootstrap intervals |
| `results/tables/feature_ablation.csv` | Time-only, spectral-only, and combined forests |
| `results/tables/leakage_comparison.csv` | Row-level versus recording-disjoint forest results |
| `results/tables/class_weight_comparison.csv` | Unweighted versus balanced objectives |
| `results/tables/feature_importance.csv` | Mean impurity importance across the five training folds |
| `results/tables/error_rates_by_raw_class.csv` | Error rate within each original class |
| `results/tables/per_recording_errors.csv` | Recall or specificity for each of the 500 held-out recordings |
| `results/predictions/out_of_fold_scores.csv.gz` | One score per segment for each model; enables independent re-plotting |
| `results/figures/fig01…fig08*.png` | All report figures at 220 dpi |

The confidence interval method resamples the 500 recording clusters with replacement 2,000 times, keeping all 23 segments of a sampled recording together. It captures between-recording heterogeneity that an ordinary segment-level bootstrap would hide.

## 5. Repository layout

```text
bmesp-project/
├── README.md                 # this documentation
├── DATA_NOTICE.md            # attribution and checksums
├── LICENSE                   # MIT license for original code
├── requirements.txt          # pinned runtime versions
├── run_experiments.py        # one-command experiment entry point
├── data/raw/                 # public archive and extracted CSV
├── scripts/download_data.py  # verified download/extraction
├── src/bmesp/
│   ├── data.py               # validation and group reconstruction
│   ├── preprocessing.py      # band-pass filter
│   ├── features.py           # 37-feature extractor
│   ├── models.py             # estimators, CV, metrics, bootstrap
│   └── plots.py              # report figures
├── tests/test_pipeline.py    # fast contract tests
├── results/                  # regenerated tables, scores, figures
└── docs/                     # document-build manifest; generated PDFs are ignored
```

## 6. Verification

Run the fast tests after installation:

```bash
python -m unittest discover -s tests -v
```

The tests validate the matrix shape and class counts, prove that the reconstructed groups have 23 pure distinct chunks, verify filter output, check all 37 features and probability identities, and test confusion-metric arithmetic. A complete pipeline run additionally checks out-of-fold score coverage and recording disjointness inside every fold.

## 7. Interpretation and limits

- **Strong ranking, imperfect operating points.** All models rank seizure segments highly. At the fixed threshold the forest has the best F1 and PR-AUC, whereas SVM and logistic regression have slightly higher balanced accuracy because they miss fewer seizures at the cost of more false positives.
- **Errors are concentrated.** The forest misses 125 of 2,300 seizures and falsely flags 117 of 9,200 non-seizures. Only 25 of 100 seizure recordings contain any miss; only 25 of 400 non-seizure recordings contain any false positive. Five seizure recordings account for 69 misses and five non-seizure recordings for 69 false alarms. Pooled accuracy hides this heterogeneity.
- **Class weighting is an operating-point choice.** Cost-sensitive logistic regression raises sensitivity from 93.09% to 96.52% and balanced accuracy from 95.86% to 96.97%, but precision falls from 94.48% to 90.35%, so F1 decreases slightly. The forest changes little. We retain balanced objectives and report precision, recall, specificity, F1, balanced accuracy, PR-AUC, and ROC-AUC rather than accuracy alone.
- **Leakage changes the story.** The row-level forest reports F1 0.9592 and balanced accuracy 0.9734. Respecting recording boundaries lowers these to 0.9473 and 0.9665, and recall falls by 1.04 percentage points. The absolute gap is modest because these curated classes separate strongly in amplitude; the methodological error is still real.
- **Amplitude dominates this benchmark.** The seven largest impurity importances are time-domain amplitude or energy measures; the first spectral measure, total log power, ranks eighth. Spectral information is complementary, and impurity importance describes this fitted forest rather than a causal mechanism. Absolute amplitude differences may reflect recording conditions as well as ictal activity.
- **Not a clinical detector.** This is a retrospective, strongly separable benchmark with pre-segmented signals. It does not test prospective patients, long continuous recordings, noisy real-world acquisition, calibration, or fairness across hospitals and hardware. Thresholds should be re-selected from training data for a chosen clinical cost trade-off before any deployment study.

## 8. Reproducibility notes

- Global NumPy seed: 42. Fold model seeds: 42 + fold index. Bootstrap seed: 2027.
- The archive and CSV SHA-256 values are recorded in `summary.json` and `DATA_NOTICE.md`.
- Package versions and the run timestamp are saved in `summary.json`.
- Random forest runs use all available CPU threads; exact wall time varies by machine, while predictions for a given dependency build are deterministic.
- Submitted documents can be rendered locally with `build_documents.py`, which reads `results/summary.json` and the CSV tables. Generated PDFs are deliberately excluded from version control and are not uploaded to the public repository.

## 9. References

1. Andrzejak, R. G., Lehnertz, K., Mormann, F., Rieke, C., David, P., & Elger, C. E. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state. *Physical Review E*, 64, 061907. https://doi.org/10.1103/PhysRevE.64.061907
2. Dua, D., & Graff, C. (2019). *UCI Machine Learning Repository*. University of California, Irvine. Dataset DOI: https://doi.org/10.24432/C5FW2B
3. HarunShimanto. *Epileptic Seizure Recognition*. Kaggle. https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
4. Hjorth, B. (1970). EEG analysis based on time domain properties. *Electroencephalography and Clinical Neurophysiology*, 29(3), 306–310.
5. Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra. *IEEE Transactions on Audio and Electroacoustics*, 15(2), 70–73.
6. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
7. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

## 10. License and attribution

Original code and documentation are released under the MIT License. The third-party dataset is not relicensed; see `DATA_NOTICE.md` for attribution and checksums.


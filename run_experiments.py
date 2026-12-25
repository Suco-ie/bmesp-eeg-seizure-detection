#!/usr/bin/env python3
"""Run the complete EEG seizure-detection study and export every result."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import threadpoolctl

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bmesp.data import DEFAULT_DATA, dataset_summary, load_cohort
from src.bmesp.features import (
    ALL_FEATURES,
    SPECTRAL_FEATURES,
    TIME_FEATURES,
    extract_features,
    feature_registry,
)
from src.bmesp.models import (
    MODEL_DISPLAY_NAMES,
    classification_metrics,
    cluster_bootstrap_ci,
    cross_validate_scores,
)
from src.bmesp.preprocessing import bandpass_filter, preprocessing_metadata


RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
PREDICTIONS = RESULTS / "predictions"
SEED = 42
BOOTSTRAP_DRAWS = 2000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def metric_row(model: str, entry: dict) -> dict:
    selected = [
        "accuracy",
        "balanced_accuracy",
        "sensitivity_recall",
        "specificity",
        "precision_ppv",
        "f1",
        "roc_auc",
        "average_precision",
        "brier",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    return {"model": model, **{key: entry["metrics"][key] for key in selected}}


def main() -> None:
    started = time.perf_counter()
    # Keep BLAS/OpenMP scheduling stable on the analysis workstation.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    np.random.seed(SEED)
    for folder in (RESULTS, FIGURES, TABLES, PREDICTIONS):
        folder.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading and validating data", flush=True)
    cohort = load_cohort(ROOT / DEFAULT_DATA)
    summary = dataset_summary(cohort)
    print(f"      {summary['segments']:,} segments; {summary['recordings']} recordings; prevalence={summary['seizure_prevalence']:.2f}", flush=True)

    print("[2/7] Band-pass filtering and feature extraction", flush=True)
    filtered = bandpass_filter(cohort.signals)
    features = extract_features(filtered)
    X = features.to_numpy(dtype=np.float64)
    y = cohort.binary.astype(np.int8)
    groups = cohort.groups
    if X.shape != (11500, len(ALL_FEATURES)):
        raise AssertionError("Unexpected feature matrix shape.")
    feature_registry().to_csv(TABLES / "feature_registry.csv", index=False)
    by_class = features.groupby(cohort.labels).agg(["mean", "std"])
    by_class.columns = [f"{a}_{b}" for a, b in by_class.columns]
    by_class.index.name = "raw_label"
    by_class.reset_index().to_csv(TABLES / "feature_summary_by_raw_class.csv", index=False)

    print("[3/7] Repeated-free, recording-disjoint 5-fold evaluation", flush=True)
    main_results: dict[str, dict] = {}
    for model_name in ("logreg", "svm", "rf"):
        tick = time.perf_counter()
        cv = cross_validate_scores(X, y, groups, model_name, seed=SEED, balanced=True)
        metrics = classification_metrics(y, cv["scores"], threshold=cv["threshold"])
        ci = cluster_bootstrap_ci(y, cv["scores"], groups, threshold=cv["threshold"], n_boot=BOOTSTRAP_DRAWS)
        entry = {
            "display_name": MODEL_DISPLAY_NAMES[model_name],
            "threshold": cv["threshold"],
            "metrics": metrics,
            "ci95_cluster_bootstrap": ci,
            "fold_fit_seconds": cv["fit_seconds"],
            "total_cv_seconds": time.perf_counter() - tick,
            "scores": cv["scores"],
            "fold_ids": cv["fold_ids"],
        }
        if "mean_importances" in cv:
            entry["mean_importances"] = cv["mean_importances"]
        main_results[model_name] = entry
        print(f"      {model_name:6s}: F1={metrics['f1']:.4f}, BA={metrics['balanced_accuracy']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['average_precision']:.4f} ({time.perf_counter()-tick:.1f}s)", flush=True)

    pd.DataFrame([metric_row(m, main_results[m]) for m in ("logreg", "svm", "rf")]).to_csv(TABLES / "main_performance.csv", index=False)
    ci_rows = []
    for model in ("logreg", "svm", "rf"):
        for metric, bounds in main_results[model]["ci95_cluster_bootstrap"].items():
            ci_rows.append({"model": model, "metric": metric, "ci95_low": bounds[0], "ci95_high": bounds[1]})
    pd.DataFrame(ci_rows).to_csv(TABLES / "main_performance_ci.csv", index=False)

    print("[4/7] Leakage and class-weight comparisons", flush=True)
    row_cv = cross_validate_scores(X, y, None, "rf", seed=SEED, balanced=True)
    row_metrics = classification_metrics(y, row_cv["scores"], threshold=row_cv["threshold"])
    comparison = {
        "row_level_random_split": row_metrics,
        "recording_disjoint": main_results["rf"]["metrics"],
        "gaps_row_minus_group": {
            k: float(row_metrics[k] - main_results["rf"]["metrics"][k])
            for k in ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1", "roc_auc", "average_precision")
        },
    }
    write_json(RESULTS / "leakage_comparison.json", comparison)
    pd.DataFrame(
        [
            {"split": "row_level_random", **{k: row_metrics[k] for k in ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1", "roc_auc", "average_precision")}},
            {"split": "recording_disjoint", **{k: main_results["rf"]["metrics"][k] for k in ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1", "roc_auc", "average_precision")}},
        ]
    ).to_csv(TABLES / "leakage_comparison.csv", index=False)

    class_weight_results = {}
    for model_name in ("logreg", "rf"):
        unweighted = cross_validate_scores(X, y, groups, model_name, seed=SEED, balanced=False)
        class_weight_results[model_name] = {
            "unweighted": classification_metrics(y, unweighted["scores"], threshold=unweighted["threshold"]),
            "balanced": main_results[model_name]["metrics"],
        }
    write_json(RESULTS / "class_weight_comparison.json", class_weight_results)
    weight_rows = []
    for model_name in ("logreg", "rf"):
        for mode in ("unweighted", "balanced"):
            m = class_weight_results[model_name][mode]
            weight_rows.append({"model": model_name, "class_weight": mode, **{k: m[k] for k in ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1", "roc_auc", "average_precision")}})
    pd.DataFrame(weight_rows).to_csv(TABLES / "class_weight_comparison.csv", index=False)

    print("[5/7] Feature-family ablation", flush=True)
    ablation = {}
    for setting, columns in (("time_only", TIME_FEATURES), ("spectral_only", SPECTRAL_FEATURES), ("combined", ALL_FEATURES)):
        if setting == "combined":
            metrics = main_results["rf"]["metrics"]
        else:
            cv = cross_validate_scores(features[columns].to_numpy(), y, groups, "rf", seed=SEED, balanced=True)
            metrics = classification_metrics(y, cv["scores"], threshold=cv["threshold"])
        ablation[setting] = {"n_features": len(columns), "metrics": metrics}
        print(f"      {setting:13s}: {len(columns):2d} features, F1={metrics['f1']:.4f}, BA={metrics['balanced_accuracy']:.4f}, AP={metrics['average_precision']:.4f}", flush=True)
    write_json(RESULTS / "feature_ablation.json", ablation)
    pd.DataFrame([{"feature_set": k, "n_features": v["n_features"], **{m: v["metrics"][m] for m in ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1", "roc_auc", "average_precision")}} for k, v in ablation.items()]).to_csv(TABLES / "feature_ablation.csv", index=False)

    print("[6/7] Recording-level error analysis", flush=True)
    rf = main_results["rf"]
    rf_pred = (rf["scores"] >= rf["threshold"]).astype(np.int8)
    subgroup_rows = []
    for raw in (1, 2, 3, 4, 5):
        idx = np.flatnonzero(cohort.labels == raw)
        if raw == 1:
            recall = float(rf_pred[idx].mean())
            subgroup_rows.append({"raw_label": raw, "n_segments": len(idx), "error_metric": "false_negative_rate", "error_rate": 1 - recall})
        else:
            fpr = float(rf_pred[idx].mean())
            subgroup_rows.append({"raw_label": raw, "n_segments": len(idx), "error_metric": "false_positive_rate", "error_rate": fpr})
    subtype = pd.DataFrame(subgroup_rows)
    subtype.to_csv(TABLES / "error_rates_by_raw_class.csv", index=False)
    subtype_fpr = subtype[subtype.raw_label != 1].copy()
    subtype_fpr["false_positive_rate"] = subtype_fpr["error_rate"]

    group_rows = []
    for group in sorted(np.unique(groups)):
        idx = np.flatnonzero(groups == group)
        raw = int(cohort.labels[idx[0]])
        group_rows.append(
            {
                "recording_group": group,
                "raw_label": raw,
                "binary_label": int(raw == 1),
                "n_segments": len(idx),
                "seizure_recall": float(rf_pred[idx].mean()) if raw == 1 else np.nan,
                "non_seizure_specificity": float((1 - rf_pred[idx]).mean()) if raw != 1 else np.nan,
                "mean_seizure_score": float(rf["scores"][idx].mean()),
            }
        )
    group_frame = pd.DataFrame(group_rows)
    group_frame.to_csv(TABLES / "per_recording_errors.csv", index=False)
    positive_records = group_frame[group_frame.binary_label == 1][["recording_group", "raw_label", "n_segments", "seizure_recall", "mean_seizure_score"]].sort_values("seizure_recall")
    positive_records.to_csv(TABLES / "positive_recording_recall.csv", index=False)

    importance = pd.DataFrame({"feature": ALL_FEATURES, "family": ["time"] * len(TIME_FEATURES) + ["spectral"] * len(SPECTRAL_FEATURES), "importance": rf["mean_importances"]}).sort_values("importance", ascending=False).reset_index(drop=True)
    importance.to_csv(TABLES / "feature_importance.csv", index=False)

    scores_frame = pd.DataFrame({"row": np.arange(len(y)), "y_raw": cohort.labels, "y_binary": y, "recording_group": groups, "fold": main_results["rf"]["fold_ids"], "logreg_score": main_results["logreg"]["scores"], "svm_score": main_results["svm"]["scores"], "rf_probability": rf["scores"]})
    scores_frame.to_csv(PREDICTIONS / "out_of_fold_scores.csv.gz", index=False, compression="gzip")

    print("[7/7] Rendering figures and writing provenance", flush=True)
    from src.bmesp import plots

    plots.plot_dataset_overview(summary, FIGURES / "fig01_dataset_overview.png")
    plots.plot_signal_examples(cohort, filtered, FIGURES / "fig02_filtered_examples.png")
    plots.plot_model_comparison(main_results, FIGURES / "fig03_model_comparison.png")
    plots.plot_roc_pr(y, {m: main_results[m]["scores"] for m in main_results}, FIGURES / "fig04_roc_pr.png")
    plots.plot_confusion_matrices(y, main_results, FIGURES / "fig05_confusion_matrices.png")
    plots.plot_leakage(row_metrics, main_results["rf"]["metrics"], FIGURES / "fig06_leakage.png")
    plots.plot_feature_importance(importance, FIGURES / "fig07_feature_importance.png")
    plots.plot_error_analysis(positive_records, subtype_fpr, FIGURES / "fig08_error_analysis.png")

    # Remove large arrays before serializing the report-facing summary.
    public_main = {}
    for model, entry in main_results.items():
        public_main[model] = {k: v for k, v in entry.items() if k not in {"scores", "fold_ids", "mean_importances"}}
    raw_path = ROOT / DEFAULT_DATA
    run_summary = {
        "study": {"title": "Interpretable EEG Seizure Detection with Recording-Disjoint Validation", "random_seed": SEED, "bootstrap_draws": BOOTSTRAP_DRAWS},
        "dataset": summary,
        "input_file": {"path": str(DEFAULT_DATA).replace("\\", "/"), "sha256": sha256(raw_path), "csv_bytes": raw_path.stat().st_size},
        "preprocessing": preprocessing_metadata(),
        "features": {"n_time": len(TIME_FEATURES), "n_spectral": len(SPECTRAL_FEATURES), "n_total": len(ALL_FEATURES), "time_features": TIME_FEATURES, "spectral_features": SPECTRAL_FEATURES},
        "evaluation": {"primary": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) on 500 reconstructed recordings", "leakage_control": "no recording contributes to both training and validation within a fold", "leakage_benchmark": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on rows", "thresholds": {"probability_models": 0.5, "svm_decision_function": 0.0}, "confidence_intervals": "95% percentile intervals from 2,000 recording-cluster bootstrap resamples"},
        "models": {"logreg": "StandardScaler -> LogisticRegression(C=1, L2, lbfgs, balanced)", "svm": "StandardScaler -> SVC(RBF, C=1, gamma=scale, balanced); decision-function threshold 0", "rf": "RandomForestClassifier(400 trees, min_samples_leaf=2, max_features=sqrt, balanced_subsample)"},
        "main_results": public_main,
        "leakage_comparison": comparison,
        "class_weight_comparison": class_weight_results,
        "feature_ablation": ablation,
        "error_analysis": {"positive_recording_recall": {"min": float(positive_records.seizure_recall.min()), "q25": float(positive_records.seizure_recall.quantile(0.25)), "median": float(positive_records.seizure_recall.median()), "q75": float(positive_records.seizure_recall.quantile(0.75)), "max": float(positive_records.seizure_recall.max()), "perfect_recordings": int((positive_records.seizure_recall == 1).sum()), "zero_recall_recordings": int((positive_records.seizure_recall == 0).sum())}, "negative_recording_specificity": {"median": float(group_frame[group_frame.binary_label == 0].non_seizure_specificity.median()), "perfect_recordings": int((group_frame[group_frame.binary_label == 0].non_seizure_specificity == 1).sum())}, "error_rates_by_raw_class": subgroup_rows},
        "runtime": {"pipeline_seconds": None},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    run_summary["runtime"]["pipeline_seconds"] = time.perf_counter() - started
    write_json(RESULTS / "summary.json", run_summary)
    print(f"Done in {time.perf_counter()-started:.1f}s. Results: {RESULTS}", flush=True)


if __name__ == "__main__":
    main()


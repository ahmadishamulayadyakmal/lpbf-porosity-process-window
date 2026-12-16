"""End-to-end, reproducible process-window benchmark on measured AlNiCo 8 data.

What is scored
--------------
**Classification.** Flag a specimen as a reject when its measured total porosity
is at or above ``REJECT_THRESHOLD_PCT`` (5 %).  Five predictors are compared:

* ``majority`` - always predict the training majority class.
* ``ved_threshold`` - one-parameter physical rule: reject when volumetric
  energy density falls below a cut chosen on the *training* fold only.
* ``ved_logistic`` - logistic regression on VED alone.
* ``physics_free`` - logistic regression on raw power [W] and speed [mm/s].
* ``full_logistic`` - logistic regression on all six process features.

**Regression.** Predict ``log10(total porosity / %)``; errors are reported in
dex, plus the multiplicative factor that corresponds to.

Splits
------
* ``grouped_power`` - contiguous bands of laser power (extrapolate to an
  unseen parameter window).
* ``grouped_ved`` - quantile bands of volumetric energy density (extrapolate in
  energy input; the harder test).
* ``random_reference`` - shuffled rows, reported only to show how much a naive
  split flatters the model.
"""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path
from typing import Callable, Dict, Sequence

import numpy as np

from . import __version__
from .classifier import LogisticRegression
from .data import (
    FEATURE_COLUMNS,
    N_FOLDS,
    PHYSICS_FREE_COLUMNS,
    REJECT_THRESHOLD_PCT,
    SEED,
    TARGET_CLASS,
    TARGET_REGRESSION,
    VED_COLUMN,
    Fold,
    feature_matrix,
    grouped_folds_by_power,
    grouped_folds_by_ved,
    load_dataset,
    random_folds,
    split_rows,
    targets,
)
from .metrics import (
    accuracy,
    balanced_accuracy,
    confusion_matrix,
    f1_per_class,
    majority_baseline,
    mean_absolute_error,
    prevalence,
    roc_auc,
    spearman,
)
from .physics import rosenthal_pde_residual

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks"


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def _fit_predict_logistic(
    train: Sequence[dict],
    test: Sequence[dict],
    columns: Sequence[str],
    target: str = TARGET_CLASS,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the in-repo logistic regression and return (labels, scores)."""
    model = LogisticRegression(balanced=True)
    model.fit(feature_matrix(train, columns), targets(train, target))
    x_test = feature_matrix(test, columns)
    return model.predict(x_test), model.predict_proba(x_test)


def _ved_threshold_rule(train: Sequence[dict], test: Sequence[dict]) -> np.ndarray:
    """Reject when VED is below a cut selected on the training fold only.

    The cut maximises *balanced* accuracy on the training rows, so the minority
    reject class is not ignored. Ties go to the lower cut for determinism.
    """
    ved_train = feature_matrix(train, (VED_COLUMN,)).ravel()
    y_train = targets(train, TARGET_CLASS)
    candidates = np.unique(np.quantile(ved_train, np.linspace(0.02, 0.98, 49)))
    best_cut, best_score = float(candidates[0]), -1.0
    for cut in candidates:
        score = balanced_accuracy(y_train, (ved_train < cut).astype(int))
        if score > best_score:
            best_cut, best_score = float(cut), score
    ved_test = feature_matrix(test, (VED_COLUMN,)).ravel()
    # Score = -VED so that a higher score means "more likely a reject"; this
    # makes the rule rankable with the same ROC AUC used for the ML models.
    return (ved_test < best_cut).astype(int), -ved_test


def _ols_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, ridge: float = 1e-6
) -> np.ndarray:
    """Standardise, add an intercept and solve a lightly ridge-penalised LSQ."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0.0] = 1.0
    design_train = np.column_stack([np.ones(len(x_train)), (x_train - mean) / std])
    design_test = np.column_stack([np.ones(len(x_test)), (x_test - mean) / std])
    penalty = ridge * np.eye(design_train.shape[1])
    penalty[0, 0] = 0.0  # never penalise the intercept
    coef = np.linalg.solve(
        design_train.T @ design_train + penalty, design_train.T @ y_train
    )
    return design_test @ coef


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """ROC AUC, or ``None`` when a fold happens to contain one class only."""
    if len(np.unique(y_true)) < 2:
        return None
    if not np.isfinite(np.asarray(scores, dtype=float)).all():
        return None
    return roc_auc(y_true, scores)


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return float(np.mean(usable)) if usable else None


def evaluate_classification(rows: Sequence[dict], folds: Sequence[Fold]) -> dict:
    """Score every classifier on every fold; also aggregate out-of-fold."""
    model_specs: Dict[str, Callable] = {
        "ved_threshold": _ved_threshold_rule,
        "ved_logistic": lambda tr, te: _fit_predict_logistic(tr, te, (VED_COLUMN,)),
        "physics_free": lambda tr, te: _fit_predict_logistic(
            tr, te, PHYSICS_FREE_COLUMNS
        ),
        "full_logistic": lambda tr, te: _fit_predict_logistic(tr, te, FEATURE_COLUMNS),
    }

    names = ("majority", *model_specs)
    per_fold: dict = {name: [] for name in names}
    oof_pred = {name: np.empty(len(rows), dtype=int) for name in names}
    oof_score = {name: np.full(len(rows), np.nan) for name in names}
    y_all = targets(rows, TARGET_CLASS)

    for fold in folds:
        train, test = split_rows(rows, fold)
        y_train = targets(train, TARGET_CLASS)
        y_test = targets(test, TARGET_CLASS)

        majority_train, _ = majority_baseline(y_train)
        majority_label = int(majority_train[0])
        predictions: dict = {
            "majority": (np.full(len(test), majority_label, dtype=int), None)
        }
        for name, predictor in model_specs.items():
            output = predictor(train, test)
            predictions[name] = output if isinstance(output, tuple) else (output, None)

        for name, (labels, scores) in predictions.items():
            labels = np.asarray(labels, dtype=int)
            entry = {
                "fold": fold.name,
                "n_test": int(len(test)),
                "positive_fraction": prevalence(y_test),
                "accuracy": accuracy(y_test, labels),
                "balanced_accuracy": balanced_accuracy(y_test, labels),
                "roc_auc": None if scores is None else _safe_auc(y_test, scores),
                "f1": f1_per_class(y_test, labels),
                "confusion_matrix": confusion_matrix(y_test, labels),
            }
            per_fold[name].append(entry)
            oof_pred[name][list(fold.test)] = labels
            if scores is not None:
                oof_score[name][list(fold.test)] = np.asarray(scores, dtype=float)

    summary = {}
    for name, entries in per_fold.items():
        pooled_auc = None if name == "majority" else _safe_auc(y_all, oof_score[name])
        summary[name] = {
            "accuracy_mean": float(np.mean([e["accuracy"] for e in entries])),
            "accuracy_std": float(np.std([e["accuracy"] for e in entries])),
            "balanced_accuracy_mean": float(
                np.mean([e["balanced_accuracy"] for e in entries])
            ),
            "balanced_accuracy_std": float(
                np.std([e["balanced_accuracy"] for e in entries])
            ),
            "roc_auc_mean": _mean_or_none([e["roc_auc"] for e in entries]),
            "roc_auc_pooled_oof": pooled_auc,
            "f1_class_reject_mean": float(
                np.mean([e["f1"]["class_1_f1"] for e in entries])
            ),
            "per_fold": entries,
        }
    return {
        "n_samples": len(rows),
        "n_folds": len(folds),
        "reject_threshold_pct": REJECT_THRESHOLD_PCT,
        "positive_fraction_overall": prevalence(y_all),
        "models": summary,
    }


def evaluate_regression(rows: Sequence[dict], folds: Sequence[Fold]) -> dict:
    """Predict log10(total porosity) and report MAE in dex and as a factor."""
    names = ("mean_baseline", "ved_only", "full")
    per_fold: dict = {name: [] for name in names}
    oof = {name: np.empty(len(rows), dtype=float) for name in names}
    y_all = targets(rows, TARGET_REGRESSION)

    for fold in folds:
        train, test = split_rows(rows, fold)
        y_train = targets(train, TARGET_REGRESSION)
        y_test = targets(test, TARGET_REGRESSION)
        log_ved_train = np.log10(feature_matrix(train, (VED_COLUMN,)))
        log_ved_test = np.log10(feature_matrix(test, (VED_COLUMN,)))

        predictions = {
            "mean_baseline": np.full(len(test), float(np.mean(y_train))),
            "ved_only": _ols_predict(log_ved_train, y_train, log_ved_test),
            "full": _ols_predict(
                feature_matrix(train, FEATURE_COLUMNS),
                y_train,
                feature_matrix(test, FEATURE_COLUMNS),
            ),
        }
        for name, pred in predictions.items():
            per_fold[name].append(
                {
                    "fold": fold.name,
                    "n_test": int(len(test)),
                    "mae_dex": mean_absolute_error(y_test, pred),
                }
            )
            oof[name][list(fold.test)] = pred

    summary = {}
    for name, entries in per_fold.items():
        mae = float(np.mean([e["mae_dex"] for e in entries]))
        summary[name] = {
            "mae_dex_mean": mae,
            "mae_dex_std": float(np.std([e["mae_dex"] for e in entries])),
            "mae_factor": float(10.0**mae),
            "mae_dex_pooled_oof": mean_absolute_error(y_all, oof[name]),
            "per_fold": entries,
        }
    return {
        "target": TARGET_REGRESSION,
        "unit": "log10(total porosity / %)",
        "n_samples": len(rows),
        "n_folds": len(folds),
        "models": summary,
    }


def dataset_physics_checks(rows: Sequence[dict]) -> dict:
    """Physics expectations that the *measured* data can be tested against."""
    ved = np.array([row[VED_COLUMN] for row in rows], dtype=float)
    total = np.array([row["total_porosity_pct"] for row in rows], dtype=float)
    has_split = np.array(
        [
            row["lof_porosity_pct"] is not None and row["crack_porosity_pct"] is not None
            for row in rows
        ]
    )
    lof = np.array([row["lof_porosity_pct"] for row in rows if row["lof_porosity_pct"] is not None],
                   dtype=float)
    crack = np.array(
        [row["crack_porosity_pct"] for row in rows if row["crack_porosity_pct"] is not None],
        dtype=float,
    )
    ved_with_split = ved[has_split]
    lof_share = float(np.median(lof / total[has_split]))
    return {
        "ved_range_j_mm3": [float(ved.min()), float(ved.max())],
        "total_porosity_range_pct": [float(total.min()), float(total.max())],
        "spearman_ved_vs_lof_porosity": spearman(ved_with_split, lof),
        "median_lof_share_of_total_porosity": lof_share,
        "median_crack_porosity_pct": float(np.median(crack)),
        "rosenthal_max_pde_residual_K_per_s": rosenthal_pde_residual(),
        "rosenthal_tolerance_K_per_s": 1.0,
        "interpretation": (
            "A negative Spearman correlation between VED and lack-of-fusion "
            "porosity is the expected physics (too little energy -> incomplete "
            "fusion). A median LoF share near 1 means this dataset is "
            "lack-of-fusion dominated, so it cannot support keyhole-specific "
            "claims."
        ),
    }


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
_SPLIT_DESCRIPTIONS = {
    "grouped_power": "contiguous bands of laser power [W]; extrapolate to an unseen power window",
    "grouped_ved": "quantile bands of VED [J/mm^3]; extrapolate in energy input",
    "random_reference": "shuffled rows; optimistic reference only, never a headline",
}


def run(output_dir: Path | str | None = None, seed: int = SEED) -> dict:
    """Run every split x model combination, write artefacts, return results."""
    rows = load_dataset()
    schemes = {
        "grouped_power": grouped_folds_by_power(rows),
        "grouped_ved": grouped_folds_by_ved(rows),
        "random_reference": random_folds(rows, n_folds=N_FOLDS, seed=seed),
    }

    evaluations = {}
    for name, folds in schemes.items():
        evaluations[name] = {
            "description": _SPLIT_DESCRIPTIONS[name],
            "classification": evaluate_classification(rows, folds),
            "regression": evaluate_regression(rows, folds),
        }

    results: dict = {
        "case": "lpbf-porosity-process-window",
        "version": __version__,
        "data_policy": "MEASURED AlNiCo 8 PBF-LB specimens (Zenodo 23390302, CC BY 4.0); no synthetic labels",
        "provenance": {
            "dataset_doi": "10.5281/zenodo.23390302",
            "paper_doi": "10.59499/EP267157253",
            "license": "CC BY 4.0",
            "seed": seed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "run_command": "python benchmarks/run_benchmark.py",
        },
        "dataset": {
            "rows": len(rows),
            "feature_columns_with_units": {
                "power_w": "W",
                "speed_mm_s": "mm/s",
                "hatch_mm": "mm",
                "layer_mm": "mm",
                "le_j_mm": "J/mm",
                "ved_j_mm3": "J/mm^3",
            },
            "classification_target": TARGET_CLASS,
            "reject_threshold_pct": REJECT_THRESHOLD_PCT,
            "regression_target": TARGET_REGRESSION,
            "n_distinct_powers": len({row["power_w"] for row in rows}),
            "n_distinct_speeds": len({row["speed_mm_s"] for row in rows}),
        },
        "physics_checks": dataset_physics_checks(rows),
        "evaluations": evaluations,
        "limitations": [
            "Single alloy (AlNiCo 8), single machine (SLM 125 HL), one laboratory campaign: 115 specimens.",
            "Porosity is lack-of-fusion + crack dominated; there is no keyhole-labelled observation, so no keyhole-specific claim is supported.",
            "No in-situ melt-pool signal, so this is a process-window model, not an in-situ detector.",
            "The 5 % reject threshold is a screening choice for this study, not a standards acceptance limit.",
            "Rosenthal parameters are reference IN718 values used for solver verification only; they are not AlNiCo 8 properties.",
            "Feature associations are not causal; VED is a lumped parameter that hides beam diameter and absorptivity.",
        ],
    }

    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _write_dataset_csv(directory / "dataset.csv", rows)

    return results


def _write_dataset_csv(path: Path, rows: Sequence[dict]) -> None:
    """Write the parsed dataset with units in the column names."""
    fieldnames = [
        "specimen_id",
        "power_w",
        "speed_mm_s",
        "hatch_mm",
        "layer_mm",
        "le_j_mm",
        "ved_j_mm3",
        "scanning_strategy",
        "total_porosity_pct",
        "lof_porosity_pct",
        "crack_porosity_pct",
        "reject",
        "log10_total_porosity",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def format_summary(results: dict) -> str:
    """Compact human-readable table of the headline numbers."""
    lines = []
    for split, payload in results["evaluations"].items():
        clf = payload["classification"]
        reg = payload["regression"]
        lines.append(f"[{split}] {payload['description']}")
        lines.append(
            f"  {'predictor':<16}{'accuracy':>10}{'bal.acc':>10}{'ROC AUC':>10}"
        )
        for name, metrics in clf["models"].items():
            auc = metrics["roc_auc_mean"]
            auc_text = "       n/a" if auc is None else f"{auc:>10.3f}"
            lines.append(
                f"  {name:<16}{metrics['accuracy_mean']:>10.3f}"
                f"{metrics['balanced_accuracy_mean']:>10.3f}{auc_text}"
            )
        lines.append(
            "  log10(porosity) MAE: "
            f"mean {reg['models']['mean_baseline']['mae_dex_mean']:.3f} dex | "
            f"VED-only {reg['models']['ved_only']['mae_dex_mean']:.3f} dex | "
            f"full {reg['models']['full']['mae_dex_mean']:.3f} dex"
        )
        lines.append("")
    checks = results["physics_checks"]
    lines.append(
        "physics: Spearman(VED, LoF porosity) = "
        f"{checks['spearman_ved_vs_lof_porosity']:.3f}; "
        f"median LoF share = {checks['median_lof_share_of_total_porosity']:.2f}; "
        "Rosenthal PDE residual = "
        f"{checks['rosenthal_max_pde_residual_K_per_s']:.3e} K/s"
    )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - exercised via module CLI
    print(format_summary(run()))

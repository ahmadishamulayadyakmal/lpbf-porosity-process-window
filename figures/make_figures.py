"""Regenerate every LPBF figure from committed data and benchmarks/results.json.

Run:  python figures/make_figures.py   (needs numpy, matplotlib; ~10 s)
Each plotted statistic is asserted equal to the value in benchmarks/results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import style  # noqa: E402
from style import plt, OI, W1, W2  # noqa: E402

from lpbf_twin.data import (  # noqa: E402
    FEATURE_COLUMNS, VED_COLUMN, TARGET_REGRESSION, feature_matrix,
    grouped_folds_by_power, grouped_folds_by_ved, load_dataset, split_rows, targets,
)
from lpbf_twin.pipeline import _ols_predict  # noqa: E402

style.apply()
R = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
rows = load_dataset()
assert len(rows) == R["dataset"]["rows"] == 115
P = np.array([r["power_w"] for r in rows])
V = np.array([r["speed_mm_s"] for r in rows])
VED = np.array([r[VED_COLUMN] for r in rows])
TOT = np.array([r["total_porosity_pct"] for r in rows])
REJ = np.array([r["reject"] for r in rows]).astype(bool)
assert REJ.sum() == 32
assert np.isclose(TOT.min(), R["physics_checks"]["total_porosity_range_pct"][0])
assert np.isclose(TOT.max(), R["physics_checks"]["total_porosity_range_pct"][1])
OUT = HERE


# ---- F1 process-window map: power vs speed, coloured by measured porosity
def fig_process_map():
    fig, ax = plt.subplots(figsize=(W1, 62 * style.MM), constrained_layout=True)
    levels = np.array([0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 60])
    cmap = style.fluent_cmap(len(levels) - 1)
    norm = style.BoundaryNorm(levels, cmap.N)
    sc = ax.scatter(V, P, c=TOT, cmap=cmap, norm=norm, s=22, edgecolors="k", linewidths=0.3)
    ax.scatter(V[REJ], P[REJ], s=48, facecolors="none", edgecolors="k", linewidths=0.6)
    cb = fig.colorbar(sc, ax=ax, ticks=levels, pad=0.02)
    cb.ax.set_yticklabels([f"{l:g}" for l in levels])
    cb.set_label("Measured total porosity (%)")
    cb.ax.tick_params(width=0.5, labelsize=6)
    ax.set_xlabel("Scan speed (mm/s)")
    ax.set_ylabel("Laser power (W)")
    ax.plot([], [], "o", mfc="none", mec="k", mew=0.6, ms=6, ls="", label="Reject (\u2265 5 %)")
    ax.set_ylim(92, 258)
    ax.legend(loc="upper center", handletextpad=0.2, borderaxespad=0.1)
    style.save(fig, "fig1_process_map", OUT)


# ---- F2 porosity vs VED, reject threshold
def fig_porosity_vs_ved():
    fig, ax = plt.subplots(figsize=(W1, 62 * style.MM), constrained_layout=True)
    ax.scatter(VED[~REJ], TOT[~REJ], s=14, color=OI["blue"], label="Accepted (< 5 %), n = 83")
    ax.scatter(VED[REJ], TOT[REJ], s=14, color=OI["vermillion"], marker="s",
               label="Reject (\u2265 5 %), n = 32")
    ax.axhline(5.0, color="k", lw=0.5, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("Volumetric energy density (J/mm$^3$)")
    ax.set_ylabel("Measured total porosity (%)")
    ax.legend(loc="upper right")
    style.save(fig, "fig2_porosity_vs_ved", OUT)


# ---- F3 lack-of-fusion vs crack porosity against VED
def fig_lof_crack():
    ok = np.array([r["lof_porosity_pct"] is not None and r["crack_porosity_pct"] is not None
                   for r in rows])
    lof = np.array([r["lof_porosity_pct"] for r in rows if r["lof_porosity_pct"] is not None])
    cr = np.array([r["crack_porosity_pct"] for r in rows if r["crack_porosity_pct"] is not None])
    assert ok.sum() == len(lof) == len(cr) == 112
    share = np.median(lof / TOT[ok])
    assert np.isclose(share, R["physics_checks"]["median_lof_share_of_total_porosity"])
    assert np.isclose(np.median(cr), R["physics_checks"]["median_crack_porosity_pct"])
    fig, ax = plt.subplots(figsize=(W1, 62 * style.MM), constrained_layout=True)
    ax.scatter(VED[ok], lof, s=14, color=OI["orange"], label="Lack of fusion")
    ax.scatter(VED[ok], cr, s=14, color=OI["purple"], marker="^", label="Crack")
    ax.set_yscale("log")
    ax.set_xlabel("Volumetric energy density (J/mm$^3$)")
    ax.set_ylabel("Measured porosity component (%)")
    ax.legend(loc="upper right")
    style.save(fig, "fig3_lof_vs_crack", OUT)
    return share


# ---- out-of-fold regression predictions with the repo's own routine
def oof(scheme):
    folds = {"grouped_power": grouped_folds_by_power, "grouped_ved": grouped_folds_by_ved}[scheme](rows)
    pred = np.empty(len(rows))
    for f in folds:
        tr, te = split_rows(rows, f)
        x = np.log10(feature_matrix(tr, (VED_COLUMN,)))
        pred[list(f.test)] = _ols_predict(x, targets(tr, TARGET_REGRESSION),
                                          np.log10(feature_matrix(te, (VED_COLUMN,))))
    return pred, folds


def fig_parity():
    y = targets(rows, TARGET_REGRESSION)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 70 * style.MM), constrained_layout=True,
                            sharex=True, sharey=True)
    for ax, scheme, lab, col in zip(axs, ("grouped_power", "grouped_ved"),
                                    ("Power-band holdout", "VED-band holdout"),
                                    (OI["blue"], OI["vermillion"])):
        pred, folds = oof(scheme)
        mae = float(np.mean(np.abs(pred - y)))
        ref = R["evaluations"][scheme]["regression"]["models"]["ved_only"]["mae_dex_pooled_oof"]
        assert abs(mae - ref) < 1e-9, (scheme, mae, ref)
        ax.plot([-0.4, 1.9], [-0.4, 1.9], "k-", lw=0.5)
        for f in folds:
            ax.scatter(y[list(f.test)], pred[list(f.test)], s=12, label=f.name.replace("_", " "))
        ax.text(0.04, 0.95, f"pooled MAE = {mae:.3f} dex\nn = 115, 5 folds",
                transform=ax.transAxes, va="top")
        ax.set_xlabel("Measured log$_{10}$ porosity (log$_{10}$ %)")
        ax.legend(loc="lower right", fontsize=6, handletextpad=0.1, labelspacing=0.2)
        ax.set_aspect("equal")
    axs[0].set_ylabel("Predicted log$_{10}$ porosity (log$_{10}$ %)")
    style.panel_letter(axs[0], "a")
    style.panel_letter(axs[1], "b")
    style.save(fig, "fig4_parity_ved_model", OUT)


def fig_regression_mae():
    names = [("mean_baseline", "Mean"), ("ved_only", "VED only"), ("full", "6 features")]
    splits = [("random_reference", "Shuffled (optimistic)"), ("grouped_power", "Power band"),
              ("grouped_ved", "VED band")]
    fig, ax = plt.subplots(figsize=(W1, 62 * style.MM), constrained_layout=True)
    w = 0.26
    for i, (sk, sl) in enumerate(splits):
        m = [R["evaluations"][sk]["regression"]["models"][n[0]] for n in names]
        ax.bar(np.arange(3) + (i - 1) * w, [x["mae_dex_mean"] for x in m], w,
               yerr=[x["mae_dex_std"] for x in m], capsize=1.5, label=sl,
               color=[OI["sky"], OI["blue"], OI["vermillion"]][i],
               error_kw={"lw": 0.5})
    ax.set_xticks(range(3), [n[1] for n in names])
    ax.set_ylabel("MAE, mean \u00b1 s.d. over 5 folds (dex)")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 0.62)
    style.save(fig, "fig5_regression_mae", OUT)


def fig_class_balacc():
    names = [("majority", "Majority"), ("physics_free", "Power + speed"),
             ("full_logistic", "6-feature logistic"), ("ved_logistic", "VED logistic"),
             ("ved_threshold", "VED threshold")]
    splits = [("grouped_power", "Power band", OI["blue"]), ("grouped_ved", "VED band", OI["vermillion"])]
    fig, ax = plt.subplots(figsize=(W1, 62 * style.MM), constrained_layout=True)
    w = 0.38
    for i, (sk, sl, c) in enumerate(splits):
        m = [R["evaluations"][sk]["classification"]["models"][n[0]] for n in names]
        ax.bar(np.arange(len(names)) + (i - 0.5) * w, [x["balanced_accuracy_mean"] for x in m], w,
               yerr=[x["balanced_accuracy_std"] for x in m], capsize=1.5, label=sl, color=c,
               error_kw={"lw": 0.5})
    ax.set_xticks(range(len(names)), [n[1] for n in names], rotation=25, ha="right")
    ax.set_ylabel("Balanced accuracy, mean \u00b1 s.d. (-)")
    ax.set_ylim(0, 1.35)
    ax.legend(loc="upper left", ncol=2)
    style.save(fig, "fig6_classification_balanced_accuracy", OUT)


if __name__ == "__main__":
    fig_process_map()
    fig_porosity_vs_ved()
    s = fig_lof_crack()
    fig_parity()
    fig_regression_mae()
    fig_class_balacc()
    print("ok; median LoF share", round(s, 3))



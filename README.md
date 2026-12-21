# LPBF porosity process window (AlNiCo 8, 115 measured specimens)

A reproducible case study built on **measured experimental data**: 115 AlNiCo 8
specimens manufactured on an SLM 125 HL, with porosity measured on polished
cross-sections. The question is not "can ML beat a baseline" but "what actually
controls reject-grade porosity, and does a more complex model help?".

The honest answer from this dataset: **a single volumetric-energy-density
threshold performs as well as a six-feature logistic model**, and both degrade
when asked to extrapolate to an unseen energy-density band.

## Industrial problem

In laser powder bed fusion, a parameter window that is too cold produces
lack-of-fusion porosity; one that is too hot can produce keyhole porosity. Builds
are expensive, so a plant wants to screen a new (power, speed, hatch, layer)
setpoint before printing. A model that looks excellent on a random row split can
still fail on a genuinely new window, because neighbouring setpoints share
physics and appear on both sides of the split.

This repository therefore scores every model on **grouped holdouts** as well as
a shuffled reference split, and pits the ML model against a one-parameter
physical rule.

## Data (no plant data)

- **External dataset, not produced by this repository.** Measured, CC BY 4.0: *Experimental dataset for porosity as a function of
  processing parameters in PBF-LB AM of Alnico 8 alloy* — Zenodo
  [DOI 10.5281/zenodo.23390302](https://doi.org/10.5281/zenodo.23390302),
  associated paper
  [DOI 10.59499/EP267157253](https://doi.org/10.59499/EP267157253).
  Bundled byte-identical as `data/raw/alnico8_pbf_porosity.csv` (11,166 bytes,
  upstream MD5 `4c4c37318fd8c4301ce345ebcbb90e94`, SHA-256 pin alongside).
  Full provenance: `data/PROVENANCE.md`.
- **115 specimens**, laser power 100–225 W, scan speed 600–1600 mm/s, hatch
  0.08–0.12 mm, layer 0.03–0.05 mm; VED 12.5–111.1 J/mm³. Measured total
  porosity 0.551–55.668 %, reported separately as lack-of-fusion and crack
  porosity (3 specimens lack the split and are parsed as `None`, never zero).
- `benchmarks/dataset.csv` — parsed dataset plus derived `le_j_mm`,
  `ved_j_mm3`, `reject` and `log10_total_porosity`.
- `benchmarks/results.json` — every computed metric, per fold, with provenance.
- No AM-Bench file, no CT scan, no plant sensor stream, no proprietary data.
  AM-Bench numbers in the literature list are **external literature**, never
  locally reproduced results.

## Scope and honest limits

This repository was renamed from `lpbf-keyhole-digital-twin`. **This dataset
cannot support a keyhole-specific claim**. It contains no in-situ melt-pool signal and no
keyhole-labelled observations: the median lack-of-fusion share of total
porosity is **0.73**, and the Spearman correlation between VED and LoF porosity
is **−0.855**, i.e. this is a cold/low-energy, lack-of-fusion dominated process
window. The case is therefore a **process-window / reject-screening model**,
not an in-situ keyhole detector. `src/lpbf_twin/physics.py` keeps the verified
Rosenthal solver, but its material constants are explicitly labelled
**reference IN718 values** and are used only for the analytical PDE check —
never to fit or score AlNiCo 8 specimens.

## Tool chain

1. **Physics** (`src/lpbf_twin/physics.py`): `VED = P/(v*h*t)` in J/mm³ and the
   Rosenthal 3-D moving-point-source solution in °C, code-verified against
   `alpha*laplacian(T) + v*dT/dx = 0` by centred finite differences.
2. **Data** (`src/lpbf_twin/data.py`): checksum-guarded CSV loader with unit
   checks, missing-value handling, re-derived LE/VED, and three fold schemes.
3. **Models** (`src/lpbf_twin/classifier.py`, `pipeline.py`): NumPy-only L2
   logistic regression with balanced class weights, a one-parameter VED
   threshold rule, and lightly ridge-penalised least squares for regression.
4. **Evaluation** (`src/lpbf_twin/metrics.py`): accuracy, balanced accuracy,
   rank-based ROC AUC with tie handling, per-class F1, confusion matrix, MAE in
   dex, Spearman rank correlation.

## Reproduce

From a clean checkout (offline — the dataset is bundled):

```bash
python -m venv .venv
# Windows: .venv\Scripts\python -m pip install -r requirements.txt
# Linux/macOS: .venv/bin/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/fetch_alnico.py --check
.venv/Scripts/python -m pytest -q
.venv/Scripts/python benchmarks/run_benchmark.py
```

The runner writes `benchmarks/results.json` and `benchmarks/dataset.csv` and
uses only paths relative to its own file. Measured wall time: **2.7 s**
end-to-end including interpreter startup (AMD64 Family 25 Model 97, Windows 11,
Python 3.13.14, NumPy 2.5.5); `pytest -q` 28 tests. No GPU, no network. CI uses
Python 3.11.

## Results (computed locally from the measured specimens)

**Classification target:** `reject = 1` when measured total porosity ≥ 5 % —
32/115 specimens (27.8 %). A screening choice, not a standards limit. All
metrics are dimensionless 0–1 and are means across five folds.

### Grouped by laser-power band (extrapolate to an unseen power window)

| Predictor | Accuracy | Balanced accuracy | ROC AUC |
|---|---:|---:|---:|
| Majority class | 0.770 | 0.500 | n/a |
| **VED threshold rule (1 parameter)** | **0.956** | **0.971** | **0.993** |
| VED-only logistic | 0.933 | 0.956 | 0.993 |
| Full logistic (6 features) | 0.948 | 0.942 | 0.988 |
| Raw power + speed only | 0.812 | 0.684 | 0.851 |

Regression on `log10(total porosity / %)`: mean baseline **0.265 dex**,
VED-only fit **0.129 dex** (factor 1.35), full 6-feature fit **0.131 dex** —
extra features buy nothing.

### Grouped by VED band (extrapolate in the controlling variable — harder)

| Predictor | Accuracy | Balanced accuracy | ROC AUC |
|---|---:|---:|---:|
| Majority class | 0.722 | 0.600 | n/a |
| VED threshold rule | 0.861 | 0.800 | 0.801 |
| VED-only logistic | 0.930 | 0.853 | 0.801 |
| Full logistic | 0.913 | 0.840 | 0.703 |
| Raw power + speed | 0.798 | 0.732 | 0.597 |

Regression: mean **0.334 dex**, VED-only **0.158 dex**, full **0.188 dex** —
the extrafeature model is *worse* under extrapolation.

### Shuffled reference (optimistic, not a headline)

Full logistic accuracy 0.939, balanced accuracy 0.946, ROC AUC 0.985;
VED-only regression MAE 0.114 dex. The small gap to the power-band split shows
this dataset is fairly smooth, but the VED-band split exposes the real limit.

**Physics checks on the measured data:** Spearman(VED, LoF porosity) = −0.855;
median LoF share of total porosity = 0.73; Rosenthal PDE residual 0.169 K/s
against a 1 K/s tolerance (code verification only).

## Results at a glance

All figures are produced by `python figures/make_figures.py` (PNG 600 dpi in `figures/png/`, PDF in `figures/pdf/`) from the bundled measured data and `benchmarks/results.json`; the script asserts that every plotted statistic equals the reported value. Style: Springer Nature (84 / 174 mm width, Times, 7 pt, Okabe-Ito palette, Fluent-style rainbow for the porosity map).

**Fig. 1 - Process-window map** (`figures/png/fig1_process_map.png`). Measured total porosity (colour, 12 discrete levels) at each laser-power / scan-speed setpoint; n = 115 specimens, rings mark the 32 rejects (porosity >= 5 %). *Reading:* porosity rises towards low power and high speed; the worst corner is 100 W at >= 1000 mm/s.

**Fig. 2 - Porosity against VED** (`fig2_porosity_vs_ved.png`). n = 115 (83 accepted, 32 rejected), VED = P/(v h t), log y axis, dashed line = 5 % screening threshold. *Reading:* one variable separates the two classes almost completely; the only reject above 40 J/mm^3 is a single specimen at about 52 J/mm^3.

**Fig. 3 - Lack-of-fusion versus crack porosity** (`fig3_lof_vs_crack.png`). n = 112 specimens that report the split (3 do not). *Reading:* lack of fusion falls steeply with VED (Spearman -0.855 with total LoF, median LoF share 0.73), crack porosity stays near 1 % - a cold, lack-of-fusion-dominated window.

**Fig. 4 - Model against measurement (parity)** (`fig4_parity_ved_model.png`). Out-of-fold predictions of the VED-only regression, 5 folds, n = 115; (a) power-band holdout, pooled MAE 0.140 dex; (b) VED-band holdout, pooled MAE 0.163 dex. *Reading:* the model under-predicts the highest porosities (> 10 %), the extrapolation limit when the highest-porosity VED band is held out.

**Fig. 5 - Regression error and fold spread** (`fig5_regression_mae.png`). MAE of log10(total porosity) (mean +- s.d. over 5 folds) for three predictors and three split types. *Reading:* VED alone halves the error of the mean baseline; six features add nothing and are worse under VED-band extrapolation.

**Fig. 6 - Reject classification** (`fig6_classification_balanced_accuracy.png`). Balanced accuracy (mean +- s.d. over 5 folds) of five predictors on two grouped holdouts. *Reading:* the one-parameter VED threshold matches the six-feature logistic model on a power-band holdout; every model degrades, with large fold spread, on a VED-band holdout.

**Caveats.** One alloy (AlNiCo 8), one machine, one campaign (115 measured specimens, Zenodo 10.5281/zenodo.23390302). The 5 % threshold is a screening choice. Folds are small, so error bars are wide. No keyhole claim is supported, and no plant data are used.

## Journal references

- **Reijonen et al.**, *Processability of AlNiCo 8 magnets via laser powder bed
  fusion additive manufacturing*, Euro PM2026 Proceedings (EPMA),
  [DOI 10.59499/EP267157253](https://doi.org/10.59499/EP267157253) — source paper.
- **Reijonen et al.** (dataset), Zenodo,
  [DOI 10.5281/zenodo.23390302](https://doi.org/10.5281/zenodo.23390302) —
  measured data used here, CC BY 4.0.
- **R27** — melt-flow / pore / spatter physics (external literature).
- **R28** — conduction-to-keyhole transition (external literature).
- **R29** — Rosenthal analytical weld-pool solution, used for code verification
  (external literature).
- **R30 / Y2R15 / D06** ([NIST AM-Bench](https://www.nist.gov/ambench)) —
  challenge definitions and measurement IDs, **external literature only**; no
  AM-Bench values are reproduced here.
- **Y2R09** ([DOI](https://doi.org/10.1007/s40964-024-00702-0)) and
  **Y2R10** ([DOI](https://doi.org/10.1038/s41598-026-58348-7)) — high-fidelity
  model deviations and digital-twin classifier results, **external literature**.

## Validation & claims

- `pytest -q`: **28 tests** covering dataset bytes/MD5/SHA-256, VED arithmetic,
  missing-value handling, fold partition, power-setpoint leakage, metrics,
  classifier behaviour, Rosenthal units and PDE residual, and end-to-end
  reproduction.
- CI verifies the pinned bytes, runs pytest, reproduces the benchmark and
  asserts the measured-data invariants.
- Every fold is a grouped holdout for the two reported splits; the shuffled
  split is labelled as an optimistic reference.
- The VED threshold cut is chosen **on the training fold only** (maximising
  balanced accuracy), so its score is not inflated by test labels.
- All numbers are recomputed by `benchmarks/run_benchmark.py`. No value is
  hand-entered; external literature is never counted as a local result.

## Limitations

- **Single alloy, single machine, one campaign:** AlNiCo 8 on an SLM 125 HL,
  115 specimens. No transfer claim to IN718, Ti-6Al-4V or other machines.
- **Not a keyhole study.** No in-situ signal and no keyhole labels; the measured
  porosity separates into lack-of-fusion and cracking, with LoF dominant.
- The 5 % reject threshold is a screening choice for class balance, not a
  qualified acceptance criterion.
- VED is a lumped parameter: it hides beam diameter, absorptivity, powder bed
  and scan strategy. Six specimens use non-"Stripes" strategies and are not
  modelled separately.
- Regression targets a log10 transform; errors in dex are not errors in
  absolute percent and must not be read as such.
- Rosenthal constants are reference IN718 values; the analytical solver is code
  verification, not validation of AlNiCo 8 melt-pool geometry.
- Feature associations are not causal. No latency or inline-deployment claim:
  no sensor stream was used.

## Repository layout

- `src/lpbf_twin/` — physics, measured-data loader, classifier, metrics, pipeline.
- `data/raw/`, `data/PROVENANCE.md` — bundled measured dataset, checksum, provenance.
- `scripts/fetch_alnico.py` — verify (`--check`) or re-download and re-pin (`--update`).
- `benchmarks/run_benchmark.py` — single-command reproduction; `results.json`
  and `dataset.csv` are its outputs.
- `tests/` — pytest suite.
- `docs/model_card.md`, `docs/vv_template.md` — filled-in reporting artefacts.
- `.github/workflows/ci.yml` — verifies data, runs pytest, reproduces benchmark.

Only open published data and cited literature are used. No plant or proprietary
data are included.

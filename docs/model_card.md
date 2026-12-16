# Model card — LPBF porosity process-window screener

**Version:** 0.2.0 · **Date:** 2026-12-01 · **Repository:** lpbf-porosity-process-window

## Intended use

Screen a candidate (power, speed, hatch, layer) setpoint for reject-grade
porosity **before** printing, on AlNiCo 8 processed with an SLM 125 HL. Outputs
are a reject flag (total porosity ≥ 5 %) and a `log10(total porosity / %)`
estimate. This is a triage tool for one documented process window, **not** a
certification method, an in-situ detector, or a transferable model for other
alloys/machines.

## Data

- Source: measured AlNiCo 8 PBF-LB specimens, Zenodo
  [DOI 10.5281/zenodo.23390302](https://doi.org/10.5281/zenodo.23390302),
  CC BY 4.0; associated paper
  [DOI 10.59499/EP267157253](https://doi.org/10.59499/EP267157253).
- Bundled byte-identical (11,166 bytes; upstream MD5
  `4c4c37318fd8c4301ce345ebcbb90e94`; SHA-256 pin in `data/raw/`).
- **115 specimens**, 23 laser powers, 16 scan speeds, 4 hatch distances, 2
  layer thicknesses. VED 12.5–111.1 J/mm³; total porosity 0.551–55.668 %.
- Missing LoF/crack splits (3 specimens) are `None`, never zero.
- No synthetic labels. No AM-Bench, CT, or plant sensor data.

## Features and target

| Name | Unit | Meaning |
|---|---|---|
| `power_w` | W | programmed laser power |
| `speed_mm_s` | mm/s | scanning speed |
| `hatch_mm` | mm | hatch distance |
| `layer_mm` | mm | layer thickness |
| `le_j_mm` | J/mm | P/v, re-derived |
| `ved_j_mm3` | J/mm³ | P/(v·h·t), re-derived |
| `reject` | 0/1 | measured total porosity ≥ 5 % |
| `log10_total_porosity` | dex | log10(total porosity in %) |

Features are **measured process setpoints** and two energy metrics derived from
them. No model output, simulated melt-pool dimension, or thermophysical
property of AlNiCo 8 is used as an input.

## Evaluation design

Three five-fold schemes, all scored with the same models:

| Scheme | Question answered |
|---|---|
| `grouped_power` | can we predict a laser-power window we never ran? |
| `grouped_ved` | can we extrapolate in the controlling energy-density variable? |
| `random_reference` | how much does a naive row split flatter the model? |

Five predictors are compared: majority class, a one-parameter VED threshold
rule (cut chosen on training fold only), VED-only logistic, raw power+speed
logistic, and full 6-feature logistic. Balanced accuracy is reported alongside
raw accuracy because the reject class is 27.8 % of the data.

## Metrics (measured data, locally computed)

Grouped by laser power:

| Predictor | Accuracy | Balanced acc. | ROC AUC |
|---|---|---|---|
| Majority | 0.770 | 0.500 | n/a |
| VED threshold rule | 0.956 | 0.971 | 0.993 |
| VED-only logistic | 0.933 | 0.956 | 0.993 |
| Full logistic | 0.948 | 0.942 | 0.988 |
| Power+speed only | 0.812 | 0.684 | 0.851 |

Grouped by VED band (harder): full logistic accuracy 0.913, balanced accuracy
0.840, ROC AUC 0.703; VED threshold 0.861 / 0.800 / 0.801.

Regression (`log10(porosity)`): mean baseline 0.265 dex, VED-only 0.129 dex
(factor 1.35), full 6-feature 0.131 dex under power-band holdout; under VED-band
holdout 0.334 / 0.158 / 0.188 dex respectively.

**Headline negative result:** the one-parameter energy-density rule matches the
six-feature model, and the extra features hurt under extrapolation. The physics
prior, not model complexity, carries the signal.

Physics checks: Spearman(VED, LoF porosity) = −0.855, median LoF share of total
porosity = 0.73 (lack-of-fusion dominated), Rosenthal PDE residual 0.169 K/s
vs 1 K/s tolerance (code verification only).

## Limitations

- Single alloy, single machine, one laboratory campaign; no external validity.
- **Not a keyhole detector**: no in-situ signal, no keyhole labels.
- The 5 % threshold is a screening choice, not a standard.
- VED is a lumped proxy; beam diameter, absorptivity and scan strategy are not
  modelled. Six specimens use non-"Stripes" strategies.
- Rosenthal constants are reference IN718 values used only for solver
  verification; absolute melt-pool dimensions are not AlNiCo 8 predictions.
- Associations are not causal; no latency or deployment claim.

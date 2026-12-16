# Changelog

## [Unreleased]

- Renamed the repository from `lpbf-keyhole-digital-twin` to
  `lpbf-porosity-process-window`; the old name over-claimed. Removed the
  internal "C09" case label from titles. No numbers changed.

## [0.2.0] — 2026-12-01

- **Replaced the synthetic benchmark with measured open data**: 115 AlNiCo 8
  PBF-LB specimens from Zenodo DOI 10.5281/zenodo.23390302 (CC BY 4.0),
  associated paper DOI 10.59499/EP267157253. Bundled byte-identical with
  upstream, SHA-256 pinned; `scripts/fetch_alnico.py --check` verifies MD5 and
  SHA-256 offline.
- Re-scoped the case to process-window / reject screening. The dataset is
  lack-of-fusion dominated (median LoF share 0.73) with no in-situ signal, so
  no keyhole-specific claim is made.
- Added three five-fold split schemes (grouped laser-power bands, grouped VED
  bands, shuffled reference), five predictors including a one-parameter VED
  threshold rule chosen on training folds only, and a log10-porosity regression
  task.
- Added balanced accuracy, MAE in dex and Spearman correlation; added physics
  checks of measured VED vs lack-of-fusion porosity.
- Headline: VED threshold rule 0.956 accuracy / 0.993 ROC AUC on power-band
  holdout, matching the 6-feature logistic (0.948 / 0.988). On VED-band
  extrapolation the full model drops to ROC AUC 0.703.
- Test suite now 28 tests; CI verifies dataset bytes before scoring.

## [Unreleased]

- Added a verified Rosenthal melt-pool / energy-density model (J/mm³, mm, °C).
- Added a deterministic synthetic LPBF keyhole benchmark with grouped condition holdout.
- Added an L2 logistic-regression classifier, evaluation metrics and a physics ablation.
- Added pytest suite, CI test job, reproduction CLI and machine-readable results.

# Data provenance

The headline dataset in this repository is **measured experimental data**, not
synthetic labels.

| Field | Value |
|---|---|
| Record | *Experimental dataset for porosity as a function of processing parameters in PBF-LB AM of Alnico 8 alloy* |
| DOI | [10.5281/zenodo.23390302](https://doi.org/10.5281/zenodo.23390302) |
| Licence | CC BY 4.0 |
| File | `pbf_porosity.csv` → bundled as `data/raw/alnico8_pbf_porosity.csv` |
| Size | 11,166 bytes, 115 specimen rows |
| Upstream MD5 | `4c4c37318fd8c4301ce345ebcbb90e94` (verified by `scripts/fetch_alnico.py --check`) |
| Bundled SHA-256 | `data/raw/alnico8_pbf_porosity.sha256` |
| Retrieval | 2026-12-01 |
| Machine | SLM 125 HL (SLM Solutions), 1070 nm laser, 80 µm nominal beam waist, 200 °C platform preheat, Ar shielding |
| Material | AlNiCo 8, no post heat treatment for the specimens used here |

Associated publication (cite alongside the dataset):

> Reijonen, J., Vaajoki, A., Gopaluni, A., Riipinen, T., Antikainen, A.,
> Lagerbom, J., Revuelta, A. *Processability of AlNiCo 8 magnets via laser
> powder bed fusion additive manufacturing.* Euro PM2026 Proceedings, European
> Powder Metallurgy Association (EPMA).
> [DOI 10.59499/EP267157253](https://doi.org/10.59499/EP267157253)

Measured columns used here (units in the source header): `laser_power_[W]`,
`scanning_speed_[mm/s]`, `hatch_distance_[mm]`, `layer_thickness_[mm]`,
`total_porosity_[pct]`, `lof_porosity_[pct]`, `crack_porosity_[pct]`.
`LE_[J/mm]` and `VED_[J/mm3]` are published in the file; the loader re-derives
them from P, v, h, t so the arithmetic is auditable. Missing measurements are
`N/A` (3 specimens lack LoF/crack splits) and are parsed as `None`, never zero.

## What this data does *not* contain

- No in-situ melt-pool camera, acoustic or photodiode signal.
- No keyhole-labelled observations; the measured porosity is separated into
  **lack-of-fusion** and **crack** fractions, and lack-of-fusion dominates.
- No AM-Bench measurements, no plant data, no proprietary process window.
- No thermophysical property measurements for AlNiCo 8. The Rosenthal
  parameters in `src/lpbf_twin/physics.py` are explicitly labelled **reference
  IN718 values** and are used only for the analytical solver verification,
  never to fit or score the AlNiCo specimens.

## External literature used for context only

AM-Bench numbers quoted in `README.md` are external literature, not locally
reproduced results. The analytical melt-pool model is verified against its own
governing PDE in `tests/test_physics.py`; that is code verification, not
experimental validation of AlNiCo 8 melt-pool geometry.

# V&V report — LPBF porosity process window

**Solver / model version:** 0.1.0 · **Date:** 2026-12-01
**Reference:** Rosenthal moving-point-source solution (external literature, see README R29);
governing equation `alpha*laplacian(T) + v*dT/dx = 0` away from the source.

## 1. Question

Verify that the implemented closed-form melt-pool temperature satisfies the
steady advection--diffusion heat equation in the source frame, and confirm the
energy-density units and liquidus-contour dimensions used by the classifier.

## 2. Method

- Analytical solution / benchmark: Rosenthal 3-D moving point source,
  `T = T0 + eta*P/(2*pi*k*R) * exp(-v*(R+x)/(2*alpha))`.
- Sample points: five interior points with 0.05--0.45 mm transverse offset;
  centred finite differences with `h = 2e-4 mm`.
- Material parameters: `alpha = 3 mm²/s`, `k = 11 W/(m K)`, `eta = 0.35`,
  `T0 = 25 °C`, liquidus `1330 °C`; test case `P = 300 W`, `v = 800 mm/s`.
- Python 3.13.14, NumPy 2.5.5, seed 20240117 for the classifier benchmark.

## 3. Results

| Quantity | Computed | Reference | Error | Tolerance | Pass? |
|---|---:|---:|---:|---:|---|
| max \|alpha∇²T + v·dT/dx\| | 0.169 K/s | 0 K/s | 0.169 K/s | 1 K/s | Yes |
| VED (300 W, 800 mm/s, 0.11 mm, 0.04 mm) | 85.227 J/mm³ | P/(v·h·t) = 85.227 J/mm³ | 0 | 1e-3 J/mm³ | Yes |
| Melt-pool trailing length, 300 W | 1.164 mm | eta·P/(2πk(Tliq−T0)) | 0 | 1e-9 relative | Yes |
| Melt-pool width, 300 W / 800 mm/s | 55.9 µm | liquidus bisection | n/a | monotonic bounds | Yes |

The residual is dominated by second-order finite-difference truncation near
the steep thermal gradient; it is a verification of the closed form, not a
validation against measurement.

## 4. Convergence

- Rosenthal solver is analytical, so no mesh refinement applies; the finite
  difference check uses one step size and a tolerance scoping truncation error.
- Classifier uses fixed 3000 gradient-descent epochs; training loss decreases
  monotonically in the tested configuration (asserted in tests).
- No GCI is computed: there is no discretised PDE solver in this minimal slice.

## 5. Limitations

- Where the comparison is weak: no experimental melt-pool or CT data are used;
  the Rosenthal point source is singular at the focus and ignores recoil pressure,
  Marangoni flow and powder-scale effects.
- What was not tested: AlNiCo 8 melt-pool geometry against experiment (the
  Rosenthal constants are reference IN718 values), real AM-Bench measurements,
  temporal latency on plant hardware, and uncertainty intervals over multiple
  seeds. The measured AlNiCo 8 dataset used for the classifier contains no
  melt-pool geometry and no keyhole labels.

## 6. Reproduction

Exact command:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe benchmarks/run_benchmark.py
```

Use `.venv/bin/python` on Linux/macOS. Commit SHA and PR URL are recorded in
the pull request description.

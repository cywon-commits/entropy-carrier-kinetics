# entropy-carrier-kinetics

How fast a frustrated magnet can release its field-tunable entropy, and why this is set by the
charge character of its entropy carriers.

- **Principle.** If entropy carriers are conserved Gauss-law charges (flux-type), they relax by
  diffusion-limited recombination, τ ∝ 1/(D ρ). Neutral defects relax in a single move, τ ≈ τ₀.
  Height-type models relax without a barrier.
- **Worked example.** Nearest-neighbour spin ice in a [111] field. Near the saturation field
  H_c = 6J, thermodynamics and kinetics depend only on x = (H − H_c)/T. The relaxation function
  G(x) = τ/τ₀ is strongly asymmetric, and the barrier E_a(H) peaks at H_c/2.
- **Verification path.** Thermally active kagome artificial spin ice with a staggered vertex bias.

The research plan, with the prediction list P1–P8, the verification table and the reference
check, is kept in the Claude Doc
[엔트로피 운반자의 전하성과 쩔쩔맴 자석의 엔트로피 방출 속도](https://claude.ai/artifact/LDzWUUrEwuHgGo5qCiLxpL).
`docs/research_plan.md` summarises it.

## Layout

| Path | Content |
| --- | --- |
| `src/husimi.py` | Husimi solution, scaling forms (P2), barrier prediction E_a(H) (P6) |
| `src/transfer_matrix_honeycomb.py` | Honeycomb matchings transfer matrix (exact check of P2) |
| `src/honeycomb_md_glauber.c` | Scaling-limit Glauber dynamics: monomer–dimer link toggles (P3, P4) |
| `src/pyrochlore_111_glauber.c` | Full pyrochlore spin ice in a [111] field, single-spin-flip Glauber (P5, P6) |
| `scripts/` | Runs that produce every file in `data/` |
| `data/` | CSV outputs (see below) |
| `figures/` | Figure scripts and outputs |
| `tests/` | Unit tests reproducing the stage-3 exact values |

## Reproduce

```bash
make                     # builds bin/honeycomb_md_glauber, bin/pyrochlore_111_glauber
make test                # unit tests (H_c, entropy peak, transfer matrix, equilibrium m)
python3 src/husimi.py                        # Husimi vs scaling table
python3 src/transfer_matrix_honeycomb.py     # monomer-dimer entropy 0.58170 per vertex
python3 scripts/run_G_scaling.py             # data/G_scaling.csv           (~2 min, 2 cores)
python3 scripts/run_pyrochlore_tau.py 8  --H 0 1 1.5 2 2.5 3 3.5 4 4.5 5 --k 4 5 6 7 8 --fac 2000 --pref 0.1
python3 scripts/run_pyrochlore_tau.py 12 --H 0 1 1.5 2 2.5 3 --k 4 4.75 5.5 6.25 7 --fac 1500 --pref 0.2
python3 scripts/fit_Ea.py                    # data/Ea_fits.csv
python3 figures/fig_model_overview.py        # figures/spin_ice_111_model.{png,pdf}
```

Requirements: gcc, Python 3 with numpy, scipy, matplotlib, pytest. The figure uses the Noto Sans CJK font for
Korean labels (to be replaced by English labels for the manuscript).

## Data

| File | Columns | Notes |
| --- | --- | --- |
| `data/G_scaling.csv` | x, L, p_dimer, tau_int, tau_fit | honeycomb, L = 32 (x = −9…9) and L = 64 |
| `data/pyrochlore_tau_L8.csv` | H, T, m, rho_m, tau_M, tau_N | 2048 spins, H = 0–5 |
| `data/pyrochlore_tau_L12.csv` | same | 6912 spins, H = 0–3 |
| `data/Ea_fits.csv` | H, Ea_pred, Ea_raw, Ea_logcorr, rho_gap, … | Arrhenius fits of tau_N |

Units: J = J_eff = 1, k_B = 1, time in τ₀ (one attempt per link or spin). Sign conventions:
s = +1 points out of the up tetrahedron; field along +[111]; τ = ∓s is the in-ness relative to
an up/down tetrahedron, Q = Σ τ.

Seeds and run parameters are fixed in the scripts. Record the commit hash with any new data.

## Status

Stage 3 (small calculations) is done. The stage-4 request for Claude Code is `docs/stage4_request.md`.
The repository stays private until submission. License: MIT.

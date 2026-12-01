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
| `src/pyrochlore_111_nfold.c`, `src/honeycomb_md_nfold.c` | Continuous-time (n-fold way) versions: same rates and time unit, two initial states, multi-tau correlators (stage 4) |
| `src/corr.py` | tau_int (self-consistent window), tau_tail (C in [0.05, 0.5]), replica jackknife |
| `scripts/` | Runs that produce every file in `data/` |
| `data/` | CSV outputs (see below) |
| `figures/` | Figure scripts and outputs |
| `tests/` | Unit tests reproducing the stage-3 values and the equivalence of the n-fold and discrete codes |
| `docs/stage4_report.md` | Stage-4 results (T1 done) |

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
# stage 4, T1 (commit 8fd87b3 for the data in data/T1_*):
python3 scripts/run_T1_Ea.py                 # data/T1_pyrochlore_tau.csv, T1_corr_curves.csv, T1_params.json (~2.4 core-h)
python3 scripts/fit_T1_Ea.py                 # data/T1_Ea_fits.csv, T1_fastmode.csv, T1_Hmax.csv
python3 figures/fig_Ea_vs_H.py               # figures/fig_Ea_vs_H.{png,pdf} (Fig. 4 candidate)
```

Requirements: gcc, Python 3 with numpy, scipy, matplotlib, pytest. The figure uses the Noto Sans CJK font for
Korean labels (to be replaced by English labels for the manuscript).

## Data

| File | Columns | Notes |
| --- | --- | --- |
| `data/G_scaling.csv` | x, L, p_dimer, tau_int, tau_fit | honeycomb, L = 32 (x = −9…9) and L = 64 |
| `data/pyrochlore_tau_L8.csv` | H, T, m, rho_m, tau_M, tau_N | 2048 spins, H = 0–5 |
| `data/pyrochlore_tau_L12.csv` | same | 6912 spins, H = 0–3 |
| `data/Ea_fits.csv` | H, Ea_pred, Ea_raw, Ea_logcorr, rho_gap, … | Arrhenius fits of tau_N (stage 3) |
| `data/T1_pyrochlore_tau.csv` | L, H, T, rho_m, fpin, tauN/tauM (int, tail) ± err, C_M two-exp fit, checks, seed, commit | stage 4, n-fold, L = 8, 12, 16, 8 replicas |
| `data/T1_corr_curves.csv` | L, H, T, obs, t, C | replica-combined C_M, C_N |
| `data/T1_Ea_fits.csv` | L, H, slopes of ln tau_N, ln[tau_N/ln(1/rho)], -ln rho (tail and int) | Arrhenius fits per size |
| `data/T1_fastmode.csv`, `data/T1_Hmax.csv` | fast mode of C_M (H <= 1.5); position of the E_a maximum | T1(b), T1(c) |

Units: J = J_eff = 1, k_B = 1, time in τ₀ (one attempt per link or spin). Sign conventions:
s = +1 points out of the up tetrahedron; field along +[111]; τ = ∓s is the in-ness relative to
an up/down tetrahedron, Q = Σ τ.

Seeds and run parameters are fixed in the scripts. Record the commit hash with any new data.

## Status

Stage 3 (small calculations) is done. Stage 4 (`docs/stage4_request.md`): T1 is done, see `docs/stage4_report.md`; T2–T4 wait for the review of the T1 deviations.
The repository stays private until submission. License: MIT.

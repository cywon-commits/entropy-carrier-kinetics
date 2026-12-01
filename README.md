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
| `src/pesc.py` | Pair-escape factor P_esc(rho) of P6′ (g = 1/2, c fixed from the honeycomb geometry, c_geo = 0.806) |
| `scripts/` | Runs that produce every file in `data/` |
| `data/` | CSV outputs (see below) |
| `figures/` | Figure scripts and outputs |
| `tests/` | Unit tests reproducing the stage-3 values and the equivalence of the n-fold and discrete codes |
| `docs/stage4_report.md` | Stage-4 results (T1, T2 done) |

## Reproduce

```bash
make                     # builds bin/{honeycomb,pyrochlore}_*_{glauber,nfold}
make test                # unit tests (stage-3 values, n-fold vs discrete codes)
python3 src/husimi.py                        # Husimi vs scaling table
python3 src/transfer_matrix_honeycomb.py     # monomer-dimer entropy 0.58170 per vertex
python3 figures/fig_model_overview.py        # figures/spin_ice_111_model.{png,pdf} (reads data/G_scaling.csv, Ea_fits.csv, T2_fits.csv)
# stage 4, T1 (data in data/T1_*: commit 8fd87b3):
python3 scripts/run_T1_Ea.py                 # data/T1_pyrochlore_tau.csv, T1_corr_curves.csv, T1_params.json (~2.4 core-h)
python3 scripts/fit_T1_Ea.py                 # data/T1_Ea_fits.csv, T1_fastmode.csv, T1_Hmax.csv, T1_P6prime.csv, Ea_fits.csv
python3 figures/fig_Ea_vs_H.py               # figures/fig_Ea_vs_H.{png,pdf} (Fig. 4 candidate)
# stage 4, T2 (data in data/T2_*: commit e5f5f4f):
python3 scripts/run_T2_G.py                  # data/T2_G_scaling.csv, T2_corr_curves.csv, T2_P_msd.csv, T2_pair_corr.csv, T2_params.json (~1 core-h)
python3 scripts/fit_T2_G.py                  # data/T2_fits.csv, T2_g_exponent.csv, T2_collapse.csv, G_scaling.csv
python3 figures/fig_G_scaling.py             # figures/fig_G_scaling.{png,pdf} (Fig. 3 candidate)
# stage 3 (single runs, superseded; outputs in data/stage3/):
python3 scripts/run_G_scaling.py; python3 scripts/run_pyrochlore_tau.py 12 --H 0 1 1.5 2 2.5 3 --k 4 4.75 5.5 6.25 7 --fac 1500 --pref 0.2
python3 scripts/run_pyrochlore_tau.py 8 --H 0 1 1.5 2 2.5 3 3.5 4 4.5 5 --k 4 5 6 7 8 --fac 2000 --pref 0.1; python3 scripts/fit_Ea.py
```

Requirements: gcc, Python 3 with numpy, scipy, matplotlib, pytest. The figure uses the Noto Sans CJK font for
Korean labels (to be replaced by English labels for the manuscript).

## Data

| File | Columns | Notes |
| --- | --- | --- |
| `data/G_scaling.csv` | x, L, p_dimer, tau_int, tau_fit (= tau_tail), errors, rho_m, nrep, ok | ensemble G(x) from T2, L = 32, 64, 128, x = −12…12 (replaces the stage-3 single runs) |
| `data/Ea_fits.csv` | H, Ea_pred, Ea_raw, Ea_logcorr, rho_gap, …, Ea_P6prime (c_geo, 1, 2) | ensemble Arrhenius fits of tau_N from T1, L = 16 (replaces stage 3) |
| `data/stage3/` | stage-3 single-run files (G_scaling, pyrochlore_tau_L8/L12, Ea_fits) | kept for reference only |
| `data/T1_pyrochlore_tau.csv` | L, H, T, rho_m, fpin, tauN/tauM (int, tail) ± err, C_M two-exp fit, checks, seed, commit | stage 4, n-fold, L = 8, 12, 16, 8 replicas |
| `data/T1_corr_curves.csv` | L, H, T, obs, t, C | replica-combined C_M, C_N |
| `data/T1_Ea_fits.csv` | L, H, slopes of ln tau_N, ln[tau_N/ln(1/rho)], -ln rho (tail and int) | Arrhenius fits per size |
| `data/T1_fastmode.csv`, `data/T1_Hmax.csv` | fast mode of C_M (H <= 1.5); position of the E_a maximum | T1(b), T1(c) |
| `data/T1_P6prime.csv` | L, H, c, measured vs P6′-implied slope, amplitude-only chi2, residual slope, P5′ slope | P6′ test on T1 |
| `data/T2_G_scaling.csv` | L, x, p, rho_m, G (int, tail), tau_P, Var(P)/N_v, sigma_GK, checks, seed, commit | stage 4, honeycomb n-fold, 8 replicas |
| `data/T2_corr_curves.csv`, `data/T2_P_msd.csv`, `data/T2_pair_corr.csv` | C_M, C_P; polarisation msd; C_{+-}(r), C_same(r) | T2 curves |
| `data/T2_fits.csv`, `data/T2_g_exponent.csv`, `data/T2_collapse.csv` | P6′ amplitude fits, density crossover fits, mechanism; exponent g; size comparison | T2 fits |

Units: J = J_eff = 1, k_B = 1, time in τ₀ (one attempt per link or spin). Sign conventions:
s = +1 points out of the up tetrahedron; field along +[111]; τ = ∓s is the in-ness relative to
an up/down tetrahedron, Q = Σ τ.

Seeds and run parameters are fixed in the scripts. Record the commit hash with any new data.

## Status

Stage 3 (small calculations) is done. Stage 4 (`docs/stage4_request.md`): T1 and T2 are done, see `docs/stage4_report.md`; T3–T4 wait for the review of the T2 deviations (density crossover form, exponent g).
The repository stays private until submission. License: MIT.

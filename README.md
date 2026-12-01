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
| `src/kasteleyn_monomers.py` | Exact two-monomer correlation Z2(r)/Z0 of the honeycomb dimer model (Kasteleyn, liquid cylinder) |
| `src/tm_monomer_dimer.py` | Strip transfer matrix of the honeycomb monomer-dimer (scaling) model: exact rho_m(x) |
| `src/tm_six_vertex.py` | Six-vertex (square ice) transfer matrix: monopole exponent from the conformal gap |
| `src/monomer_walk.c` | Single mobile monomer in a dimer background (worm-equilibrated), opposite monomer fixed: D(L) |
| `src/honeycomb_md_ramp.c` | Driven honeycomb model: work along a protocol x(t) (T4) |
| `src/tiafm_nfold.c`, `src/square_ice_nfold.c` | T3 contrast models: triangular Ising antiferromagnet, square ice with monopole cost |
| `src/pesc.py` | Pair-escape factor P_esc(rho) of P6′ (g = 1/2, c fixed from the honeycomb geometry, c_geo = 0.806) |
| `scripts/` | Runs that produce every file in `data/` |
| `data/` | CSV outputs (see below) |
| `figures/` | Figure scripts and outputs |
| `tests/` | Unit tests reproducing the stage-3 values and the equivalence of the n-fold and discrete codes |
| `docs/stage4_report.md` | Stage-4 report (closed): summary table at the top |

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
# exact checks after the T2 review (commit 79e34a9):
python3 scripts/exact_g.py                   # data/exact_g_pairs.csv, exact_g_fits.csv (g = 1/2 at zero density)
python3 scripts/exact_rho_tm.py              # data/exact_rho_m.csv, exact_rho_m_W.csv (~1 core-h)
python3 scripts/exact_g_square_ice.py        # data/exact_g_square_ice.csv (g = 1/3)
# stage 4, T3 (commit 79e34a9):
python3 scripts/run_T3.py a; python3 scripts/run_T3.py b; python3 scripts/run_T3.py c   # data/T3{a,b,c}_*.csv (~6 core-h)
python3 scripts/fit_T3.py                    # data/T3_fits.csv
python3 figures/fig_classification.py        # figures/fig_classification.{png,pdf} (Fig. 5 candidate)
# after the T3 review: P7 kinetic overlay, kappa (in fit_T2_G.py / fit_T3.py)
python3 scripts/compare_P7.py                # data/P7_tau_vs_G.csv, P7_tau_vs_G_summary.csv
python3 figures/fig_P7_collapse.py           # figures/fig_P7_collapse.{png,pdf}
# stage 4, T4 (redesigned):
python3 scripts/exact_thermo_tm.py           # data/exact_thermo.csv (~1 core-h)
python3 scripts/run_T4.py plan               # data/T4_plan.json, T4_zeta.csv (end points, predictions, cost estimate)
python3 scripts/run_T4.py run                # data/T4_runs.csv (~5 core-h)
python3 scripts/fit_T4.py                    # data/T4_summary.csv, T4_runs_annotated.csv
python3 figures/fig_T4_dissipation.py        # figures/fig_T4_dissipation.{png,pdf}
# after the T4 review:
python3 scripts/T4_refine.py                 # data/T2_tau_full.csv, T4_runs_refined.csv, T4_dF.json
python3 scripts/run_Dmonomer.py              # data/Dmonomer_msd.csv, Dmonomer_fits.csv, Dmonomer_params.json (minutes)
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
| `data/exact_g_pairs.csv`, `data/exact_g_fits.csv` | W, direction, separation, Z2/Z0; g per W and extrapolated | exact zero-density exponent (honeycomb) |
| `data/exact_rho_m.csv`, `data/exact_rho_m_W.csv` | x, rho_exact, err, W_max, MC comparison; rho_m per W | strip transfer matrix, W <= 20 |
| `data/exact_g_square_ice.csv` | W, f, x_m, g; extrapolations | six-vertex conformal gap |
| `data/T3a_tiafm.csv`, `data/T3b_tiafm_field.csv`, `data/T3c_square_ice.csv` | per-point results (taus, densities, polarisation, checks, seed, commit) | T3 (a), (b), (c) |
| `data/T3a_curves.csv`, `data/T3b_curves.csv`, `data/T3c_curves.csv`, `data/T3c_pair_corr.csv` | correlation curves; charge pair correlation | T3 |
| `data/T3_fits.csv`, `data/T3_params.json` | barriers, z, P6′, P5′, P6a for the contrast models; run parameters | T3 |
| `data/P7_tau_vs_G.csv`, `data/P7_tau_vs_G_summary.csv` | H, T, x, tau_N, G(x), ratio ± err; per-H summary | P7 kinetic part (T1 vs T2) |
| `data/exact_thermo.csv` | W, x, f, n_d, Var(N_d)/N_v, S | transfer-matrix thermodynamics for T4 |
| `data/T4_plan.json`, `data/T4_zeta.csv` | end points, dS, thermodynamic lengths, protocol tables; friction zeta(x) | T4 inputs (fixed before the runs) |
| `data/T4_runs.csv`, `data/T4_runs_annotated.csv`, `data/T4_summary.csv` | Sigma ± stat, beta dF ± sys, prediction, ratio, Var(beta W); r*, gains | T4 |
| `data/T2_tau_full.csv` | L, x, G_int, window, C(W), tau_tail, tau_full ± err | tau_int including the tail (friction definition) |
| `data/T4_runs_refined.csv`, `data/T4_dF.json` | Sigma with three beta dF, ratios to the G_int and tail-included predictions, Var(beta W)/2 Sigma | T4 after review |
| `data/Dmonomer_msd.csv`, `data/Dmonomer_fits.csv`, `data/Dmonomer_params.json` | MSD(t) per L; D(L) per window, drift check; ln D vs ln L | optional task D(L) |
| `data/stage3/` | stage-3 single-run files (G_scaling, pyrochlore_tau_L8/L12, Ea_fits) | kept for reference only |
| `data/T1_pyrochlore_tau.csv` | L, H, T, rho_m, fpin, tauN/tauM (int, tail) ± err, C_M two-exp fit, checks, seed, commit | stage 4, n-fold, L = 8, 12, 16, 8 replicas |
| `data/T1_corr_curves.csv` | L, H, T, obs, t, C | replica-combined C_M, C_N |
| `data/T1_Ea_fits.csv` | L, H, slopes of ln tau_N, ln[tau_N/ln(1/rho)], -ln rho (tail and int) | Arrhenius fits per size |
| `data/T1_fastmode.csv`, `data/T1_Hmax.csv` | fast mode of C_M (H <= 1.5); position of the E_a maximum | T1(b), T1(c) |
| `data/T1_P6prime.csv` | L, H, c, measured vs P6′-implied slope, amplitude-only chi2, residual slope, P5′ slope | P6′ test on T1 |
| `data/T2_G_scaling.csv` | L, x, p, rho_m, G (int, tail), tau_P, chi_P = Var(P)/N_v, sigma_M = chi_P/tau_P, checks, seed, commit | stage 4, honeycomb n-fold, 8 replicas |
| `data/T2_corr_curves.csv`, `data/T2_P_msd.csv`, `data/T2_pair_corr.csv` | C_M, C_P; polarisation msd; C_{+-}(r), C_same(r) | T2 curves |
| `data/T2_fits.csv`, `data/T2_g_exponent.csv`, `data/T2_collapse.csv` | P6′ amplitude fits, density crossover fits, mechanism; exponent g; size comparison | T2 fits |

Units: J = J_eff = 1, k_B = 1, time in τ₀ (one attempt per link or spin). Sign conventions:
s = +1 points out of the up tetrahedron; field along +[111]; τ = ∓s is the in-ness relative to
an up/down tetrahedron, Q = Σ τ.

Seeds and run parameters are fixed in the scripts. Record the commit hash with any new data.

## Status

Stage 3 (small calculations) is done. Stage 4 (`docs/stage4_request.md`): Stage 4 is closed (`docs/stage4_report.md`, summary at the top). Next: stage 5 (paper figures with English labels) and stage 7 (reference check).
The repository stays private until submission. License: MIT.

# figures/data — manifest (stage 5)

Data for the paper figures (`docs/stage5_data_request.md`). No figure is drawn here.

**Conventions**
- Units: J = 1, k_B = 1. Time in τ₀ (one attempt per spin or link).
- Entropies carry their unit in the column name (`S_per_vertex`: per honeycomb vertex = per tetrahedron; per pyrochlore spin is half of it in the scaling limit).
- Honeycomb geometry: brick representation, vertex v = r L + c at (c √3/2, 1.5 r + ½[(r + c) even]) with bond length a = 1. A sublattice = (r + c) even.

**Sources**
- Stage-4 files in `data/` at stage-4 head `d304d1f` (PR #1). The last commit that wrote each source is given per file.
- **Filters**:
  - `ok` / `used` = `eq_ok` and `fs_ok` and `len_ok` of the source, unless stated otherwise.
  - `fs_ok` (≥ 30 charges) is not defined for the TIAFM.
- **New vs extracted**: D1, D2 and D3 are new calculations (small). Everything else is extracted from stage-4 files. No value is changed and no fit is re-chosen; where a curve needs fit parameters, the stored ones are used. The one exception is the spin-ice row of `fig5_fits.csv` (see there).
- Producing scripts: `scripts/stage5_exact_grid.py` (D3) and `scripts/stage5_figure_data.py` (D1, D2, D4–D7). Run log with seeds and timings: `stage5_log.json`. Checks: `tests/test_figure_data.py`.

---

## fig1_snapshot_vertices.csv, fig1_snapshot_links.csv — D1 (new)

Equilibrium configurations of the honeycomb scaling model, L = 24 (576 vertices, 864 links, periodic), at x = −6, −3, 0, +3, +6.

- Code: `bin/honeycomb_md_nfold` (n-fold, stage-4 code). A dump argument was added that writes the final configuration; it does not change the random-number stream.
- Start: empty state. Equilibration t_eq = max(200, 50 τ_tail(x)) τ₀, with τ_tail = G_tail of T2 (L = 128). This is ≥ 50 τ, against the requested ≥ 20 τ.
- Seeds: 5000000 + 10x + 100 (5000040, …, 5000160). Values in `stage5_log.json`.
- Monomer densities of the snapshots: 0.059, 0.160, 0.424, 0.767, 0.958. T2 values: 0.0575, 0.161, 0.399, 0.751, 0.950. The differences are L = 24 single-configuration fluctuations.
- **vertices**: `x`; `vertex_id`; `sublattice` (A/B); `pos_x`, `pos_y` (a = 1); `d` (number of dimers on the vertex: 0 = monomer/charge, 1 = covered).
- **links**: `x`; `link_id` (code order); `vertex_a`, `vertex_b`; `occupied` (1 = dimer); `wraps` (1 = crosses the periodic boundary: horizontal link from c = L−1 to 0, or vertical from r = L−1 to 0).

## fig1_events.csv, fig1_events_initial_plateau_first.csv, fig1_events_initial_plateau_separating.csv, fig1_events_initial_saturated.csv — D2 (new, optional)

Event sequences of the real link-toggle dynamics (same rates as the C codes; Python implementation in `scripts/stage5_figure_data.py`).

- The 8 × 8 vertex window is the whole periodic L = 8 system (64 vertices, 96 links). Link ids follow the L = 8 brick lattice.
- Equilibration: 50 τ_tail(x) (x = −4), max(200, 50 τ_tail) (x = +4).
- **plateau_first** (x = −4, seed 424242): the first pair creation (dimer removed) after equilibration, followed until the two charges are ≥ 3 bonds apart (graph distance) or are annihilated.
  - Charges move by two toggles (a neighbouring pair is created, then one of its members annihilates the charge). The tracked charge is moved to the creation partner of the monomer it annihilated with.
  - Outcome: the − charge annihilated with a background charge after 3 frames.
- **plateau_separating** (x = −4, seed 424242): the first pair creation whose charges reach 3 bonds apart. It is the 56th creation examined; outcome after 6 frames: charges ≥ 3 bonds apart.
  - Added because the first sequence ends almost at once. Both are illustrations, with no claim of being representative.
- **saturated** (x = +4, seed 434343): the first dimer creation after equilibration, followed until that dimer is removed (23 frames). All other events in the system during the interval are included.
- **events**: `series`, `frame` (0 = the creation event), `time` (τ₀, from the start of the series), `link_id`, `new_occupied` (state of the link after the event).
- **initial files**: the full configuration just before frame 0.
  - Columns: `series`, `kind` (vertex/link), `id`, `sublattice`, `pos_x`, `pos_y`, `d` (vertex rows), `vertex_a`, `vertex_b`, `occupied`, `wraps` (link rows). Empty fields do not apply to that row kind.

## fig2_exact_thermo.csv — D3 (new)

Exact thermodynamics of the honeycomb monomer-dimer (scaling) model from the strip transfer matrix (`src/tm_monomer_dimer.py`; power iteration, five-point stencil in ln ζ with h = 0.02, as `exact_thermo.csv`).

- Grid: x ∈ [−12, 12], step 0.1 (241 rows).
- **Columns**
  - `S_per_vertex` = f + (2x/3) n_d.
  - `rho_m` = 1 − 2 n_d (monomers per vertex).
  - `n_d` = ⟨N_d⟩/N_v.
  - `var_nd_per_vertex` = Var(N_d)/N_v.
  - `f_per_vertex` = ln Z/N_v.
  - `W_used`: strip width used.
  - `err_S`, `err_rho`: largest deviation of the last three W from the value used.
- **W rule** (reduced from the request; see the report)
  - x ≥ −5: W = 18; err from W = 14, 16, 18.
  - x < −5: W = 20 was computed only on the nodes x = −12, −11.5, …, −5.5 (`W_used` = 20). In between, `W_used` = "18+interp(20-18)": the W = 18 value plus the W20 − W18 correction interpolated (cubic) between nodes. err is the interpolated node error, or the W = 16, 18 spread if larger.
  - W = 20 on all 70 points below −5 would cost about 12 core-hours.
- **Reference values**:
  - S(−∞) = 0.16153 per vertex (perfect matchings: 0.323066 per dimer).
  - S(+∞) = 0.
  - S(0) = 0.58170 (transfer matrix 0.5817004).
- Note: at x ≤ −6 the strip widths are comparable to the monomer spacing. The W sequence oscillates (W mod 6), and the error there is 10⁻⁴–6×10⁻² relative in ρ_m (see err_rho). For x ≤ −6 the T2 Monte Carlo (L = 128) is more precise.
- Raw values for every W and x: `data/stage5_tm_raw.csv`.
- Cost: 7286 s wall on 4 cores, 26786 core-seconds (7.4 core-hours).
- Consistency with `data/exact_thermo.csv` (ARPACK, same stencil): f, n_d and S agree to 10⁻¹⁰; Var(N_d)/N_v at x = 0 differs by 3.3×10⁻⁷.

## fig3_G_pred.csv — D4 (extracted parameters, computed curve)

P6′ curve G_pred = A·ρ/P_esc(ρ)·e^{4|x|/3} for x ∈ [−12, −2], step 0.05.

- ln A: `data/T2_fits.csv` (last written in `3407d1f`), section `G_P6prime`, L = 128, x_max = −3, estimator tail, for c = c_geo (0.806), 1, 2.
- ρ (`rho_exact`): cubic interpolation of ln ρ_m from `fig2_exact_thermo.csv`.
- `P_esc_*` = g/((R/a)^g − 1), g = 1/2, R/a = c ρ^{−1/2} (`src/pesc.py`).

## fig3_mobility.csv — D4 (extracted)

σ_M/ρ_m of T2 (`data/T2_G_scaling.csv`, last written in `79e34a9`; σ_M = χ_P/τ_P,int) for L = 32, 64, 128 and x ≤ 0.

- `err`: σ_M and ρ_m errors in quadrature. `ok` = eq_ok and fs_ok and len_ok.
- P6a baseline: `baseline_P6a` = C e^{−2|x|/3} with ln C = `baseline_ln_C` (per L).
  - ln C is the weighted mean of ln(σ_M/ρ_m) + 2|x|/3 over the ok points with x ≤ −3, i.e. the intercept with the slope fixed at −2/3.
  - Values: ln C = 0.443 ± 0.008 (L = 128, 10 points), 0.486 ± 0.009 (L = 64), 0.513 ± 0.014 (L = 32, x ≥ −7 only); also in `stage5_log.json`.

## fig4_arrhenius.csv, fig4_arrhenius_fits.csv, fig4_Ea_vs_H.csv — D5 (extracted)

- **arrhenius**: T1 points, L = 16, H = 2, 3, 4, 5 (`data/T1_pyrochlore_tau.csv`, last written in `33f2993`). `used` = eq_ok and fs_ok and len_ok.
- **arrhenius_fits**: ln τ_N,tail = intercept + E_a/T, weighted least squares on the used points. Slope error scaled by max(1, √(χ²/dof)), as `scripts/fit_T1_Ea.py`. Ea and dEa equal `Ea_meas`, `dEa_meas` of `T1_P6prime.csv`.
  - P6′ line: the best straight line through ln A + ln(ρ/P_esc(ρ, c_geo)) + (2Δ_m + E_hop)/T at the used points.
  - ρ is the measured ρ_m (`*_cgeo`) or the exact scaling density at x = (H − 6)/T from fig2 (`*_rhoTM`; points with x ≥ −12).
  - ln A is the stored P6′ amplitude (`lnA` of `T1_P6prime.csv`).
- **Ea_vs_H**: `data/T1_P6prime.csv` (last written in `3407d1f`), L = 16, c ∈ {geo, geo_rhoTM, 1, 2}.
  - `Ea_meas` = slope of ln τ_N,tail. `Ea_P6prime` = slope implied by P6′. `in_scope` = H ≥ 2.
  - `Ea_meas_L12`, `dEa_meas_L12`: the same measured slope at L = 12, empty where L = 12 has fewer than three usable points.

## fig5_classification.csv, fig5_fits.csv, fig5_mobility.csv, fig5_height_size.csv — D6 (extracted)

- **classification**: one row per point.
  - **spin_ice_honeycomb**: honeycomb scaling model, L = 128, x < 0. energy_over_T = Δ_m/T = |x|/3. tau = G_tail.
  - **square_ice**: L = 256. Δ/T, τ_N,tail.
  - **tiafm_neutral**: TIAFM h = 6J + δ, T = 0.25J, L = 192. δ/T, τ_M,tail. ok = eq_ok and len_ok.
  - **tiafm_height**: TIAFM h = 0, L = 96. J/T, two rows per T: τ_long,tail and τ_loc,int. ok = eq_ok and len_ok.
  - Sources: `T2_G_scaling.csv` (`79e34a9`), `T3c_square_ice.csv`, `T3b_tiafm_field.csv`, `T3a_tiafm.csv` (`78203a3`).
- **fits**: ln τ = intercept + slope · energy_over_T on the ok points.
  - For square_ice, tiafm_neutral (δ/T ≥ 3) and tiafm_height, the slope is the stored value of `data/T3_fits.csv` (`3407d1f`); the script asserts equality. The intercept is recomputed with the same weighted fit.
  - `pred_slope`: square ice uses the P6′-implied E_a/Δ (g = 1/3, c = 1/√2) from the note of T3_fits; the TIAFM rows use 0.
  - **Exception — spin_ice_honeycomb**: stage 4 has no fit of ln G against Δ_m/T. This row is a new descriptive fit for the figure, on the stage-4 plateau range (x ≤ −3, L = 128). It is not used for any verdict. `pred_slope` is the slope of the P6′ curve (c_geo) on the same points.
- **mobility**: σ_M/ρ_m for square ice (L = 256, vs Δ/T) and the honeycomb model (L = 128, vs Δ_m/T = |x|/3), with err and ok as above.
- **height_size**: TIAFM h = 0, τ_long (tail and int) for every T and L = 24, 48, 96. ok = eq_ok and len_ok.

## fig6_zeta.csv, fig6_protocols.csv, fig6_runs.csv — D7 (extracted / computed from stored inputs)

- **zeta**: x ∈ [−6, 6], step 0.01.
  - `zeta_Gint`: friction per vertex (4/9) Var(N_d)/N_v · G_int from `data/T4_zeta.csv` (`3407d1f`).
  - `zeta_def`: the same with the tail-included τ_full of `data/T2_tau_full.csv` (`d304d1f`; L = 128, ok points, cubic interpolation of ln τ_full). `dzeta_def` comes from the τ_full error.
  - `S_per_vertex` from T4_zeta (transfer matrix W = 18).
  - `cumL_from0` = ∫₀^x √ζ_def |dx|, positive on both sides.
- **protocols**: constant-thermodynamic-speed protocols on ζ_def for sat (0 → +6), plat (0 → −6) and pair (0 → x_s = 3.718084).
  - `x` at s = t/τ_tot = 0, 0.01, …, 1. `L_def_per_vertex`: total length ∫√ζ_def |dx|.
  - The T4 runs used ζ_Gint. These are the definition-consistent curves.
- **runs**: `data/T4_runs_refined.csv` (`d304d1f`), L = 128 only.
  - `r` = |Δx|/τ_tot. `Sigma`, `dSigma`, `fdt` use the stored βΔF choice (`dF_used`: hybrid for plat, transfer matrix otherwise).
  - `Sigma_pred_Gint`: the prediction fixed before the runs (verdict record). `Sigma_pred_def`: the tail-included prediction. `ratio_def` = Sigma/Sigma_pred_def.

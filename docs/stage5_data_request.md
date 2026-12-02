# 5단계 그림 자료 의뢰서

- 저장소: `cywon-commits/entropy-carrier-kinetics`
- 기준 자료: 4단계 브랜치 `claude/stoic-rubin-2rwgwb` (PR #1, 커밋 `d304d1f`)
- 작업 브랜치: `stage5-data` (PR #1이 병합되었으면 `main`에서, 아니면 PR #1 브랜치에서 갈라짐)
- 작성일: 2026-12-02

## 0. 목적과 역할 분담

논문 그림은 채팅에서 그리고, Claude Code는 **그림에 쓸 자료만** 만든다.

- 그림 스크립트, 배치, 색, 레이블은 채팅에서 정한다. 이 의뢰에서는 그림을 그리지 않는다.
- 새 대규모 계산은 하지 않는다. 새로 계산하는 것은 D1(스냅숏), D2(선택), D3(전달 행렬 격자 확장)뿐이고, 모두 몇 분 규모다.
- 나머지는 4단계의 기존 자료를 **정리·추출**하는 일이다.
  - 값을 바꾸거나 맞춤을 다시 고르지 않는다.
  - 기존 맞춤의 매개변수(진폭, 절편)를 꺼내 곡선으로 계산하는 것만 한다.
- 채팅에서는 GitHub에서 이 브랜치를 받아 그대로 읽는다. 그래서 파일은 아래 형식과 이름을 정확히 지킨다.

## 1. 그림 계획 (자료가 필요한 패널만)

| 그림 | 주장 | 자료 |
| --- | --- | --- |
| Fig. 1 | H_c를 지나면 엔트로피 운반자가 보존 전하에서 중성 다이머로 바뀐다 | D1 스냅숏, D2 사건 순서(선택) |
| Fig. 2 | 엔트로피 최대점은 x = 0에 고정되고, 밀도는 정확 계산(g = 1/2)으로 주어진다 | D3, 기존 `exact_rho_m.csv`, `exact_g_pairs.csv`, `exact_g_fits.csv` |
| Fig. 3 | 완화는 H_c 양쪽에서 비대칭이고 고원 쪽은 P6′를 따르며, 등엔트로피선에서 일정하다 | D4, 기존 `T2_G_scaling.csv`, `P7_tau_vs_G.csv` |
| Fig. 4 | E_a는 P6′와 평형 밀도로 정해지고 H_c/2에서 꺾인다 | D5, 기존 `T1_P6prime.csv`, `T1_pyrochlore_tau.csv` |
| Fig. 5 | 운반자 분류는 격자와 무관하다 | D6 |
| Fig. 6 | 엔트로피를 꺼내는 속도의 한계는 열역학적 길이가 정하고, 포화 쪽이 유리하다 | D7, 기존 `T4_runs_refined.csv`, `T4_summary.csv` |
| Fig. S1–S4 | 보충 (D(L), 쌍 상관, 빠른 모드, 크기 의존성) | 기존 파일 그대로 |

## 2. 요청 자료

모든 새 파일은 `figures/data/` 아래에 둔다.

- 형식은 CSV이고, 첫 줄에 열 이름(영어 snake_case)을 둔다. 숫자는 유효숫자 6자리 이상으로 쓴다.
- 파일마다 `figures/data/MANIFEST.md`에 다음을 적는다(D8).
  - 출처 파일과 커밋
  - 열의 뜻과 단위
  - 적용한 필터(eq_ok·fs_ok·len_ok 등)
- 단위 규약: J = 1, k_B = 1, 시간은 τ₀(스핀·링크당 시도 1회). 엔트로피는 표시한 단위(꼭짓점당 또는 스핀당)를 열 이름에 넣는다(예: `S_per_vertex`).

### D1. 평형 스냅숏 (Fig. 1) — 새 계산

벌집 scaling 모형, L = 24(주기 경계), x = −6, −3, 0, +3, +6에서 각각 평형 배치 하나. 평형화는 기존 n-fold 코드로 하고, 기준은 20 τ(x) 이상이다.

- `fig1_snapshot_vertices.csv`: `x, vertex_id, sublattice (A/B), pos_x, pos_y, d` (pos는 결합 길이 a = 1의 실제 벌집 좌표)
- `fig1_snapshot_links.csv`: `x, link_id, vertex_a, vertex_b, occupied (0/1), wraps (0/1: 주기 경계를 넘는 링크)`
- 시드와 평형화 시간을 MANIFEST에 적는다.

### D2. 사건 순서 (Fig. 1, 선택)

실제 동역학에서 고른 짧은 사건 열 두 개. 기본 구획은 8×8 꼭짓점이다.

- **고원 쪽(x = −4)**: 쌍 생성부터, 두 전하가 결합 3개 이상 떨어질 때까지(또는 다시 소멸할 때까지).
- **포화 쪽(x = +4)**: 다이머 하나가 생성되어 소멸할 때까지.
- `fig1_events.csv`: `series, frame, time, link_id, new_occupied` (첫 프레임은 D1 형식의 전체 배치를 `fig1_events_initial_{series}.csv`로)
- 고른 기준(처음 나온 사건 열 등)을 MANIFEST에 적는다. 그림용 예시이므로 대표성 주장은 하지 않는다.

### D3. 정확 열역학의 촘촘한 격자 (Fig. 2) — 전달 행렬 확장

기존 `exact_thermo.csv`는 x ∈ [−6, 6], 0.25 간격이고 `exact_rho_m.csv`는 29점이다.

- `fig2_exact_thermo.csv`: x ∈ [−12, 12], 0.1 간격. 열은 `x, S_per_vertex, rho_m, n_d, var_nd_per_vertex, f_per_vertex, W_used, err_S, err_rho`.
  - W는 기존 규칙(x ≥ −5에서 W = 18, 더 깊은 고원은 W = 20)을 따른다.
  - err는 마지막 세 W의 최대 편차다.
- 기준선 값: S(−∞) = 0.16153(완전 다이머 덮기), S(+∞) = 0, S(0) = 0.58170. MANIFEST에 함께 적는다.

### D4. P6′ 예측 곡선 (Fig. 3)

`T2_fits.csv`의 `G_P6prime` 맞춤(L = 128, x_max = −3, estimator = tail)의 진폭 ln A를 그대로 쓴다.

- `fig3_G_pred.csv`: x ∈ [−12, −2], 0.05 간격. 열은 `x, rho_exact, P_esc_cgeo, P_esc_c1, P_esc_c2, G_pred_cgeo, G_pred_c1, G_pred_c2, lnA_cgeo, lnA_c1, lnA_c2`.
  - ρ는 D3의 정확값을 보간해서 쓴다.
  - G_pred = A·ρ/P_esc·e^{4|x|/3}.
- `fig3_mobility.csv`: T2의 σ_M/ρ_m. 열은 `L, x, sigma_over_rho, err, ok`와 P6a 기준선 e^{−2|x|/3}의 정규화 상수(x ≤ −3 맞춤의 절편).

### D5. E_a 그림의 Arrhenius 맞춤선 (Fig. 4)

- `fig4_arrhenius.csv`: L = 16에서 H/J = 2, 3, 4, 5의 맞춤에 쓴 점. 열은 `H, T, inv_T, tauN_tail, dtauN_tail, rho_m, used (0/1)`.
- `fig4_arrhenius_fits.csv`: 같은 H의 ln τ_N = a + E_a/T 맞춤 결과. 열은 `H, Ea, dEa, intercept, dintercept, chi2`, 그리고 P6′ 함의 직선의 기울기와 절편(c_geo, 정확 ρ)이다.
- `fig4_Ea_vs_H.csv`: `T1_P6prime.csv`에서 L = 16, c ∈ {geo, geo_rhoTM, 1, 2}만 남긴 깔끔한 표. 열은 `H, Ea_meas, dEa_meas, Ea_P6prime, c, in_scope (H ≥ 2)`이고, L = 12의 측정값 열도 함께 둔다.

### D6. 분류 그림 (Fig. 5)

모형마다 "결함 에너지/T"를 가로축으로 하는 깔끔한 표 하나.

- `fig5_classification.csv`: `model, L, energy_over_T, energy_label, tau, dtau, tau_label, ok`
  - [111] 스핀 얼음: 벌집 scaling 모형으로 대표한다. energy = Δ_m = |x|/3·T, tau = G_tail(L = 128).
  - 사각 얼음: Δ/T, τ_N,tail(L = 256).
  - TIAFM 중성: δ/T, τ_M,tail(L = 192).
  - TIAFM 높이형: J/T, τ_long,tail(L = 96)과 τ_loc,int.
- `fig5_fits.csv`: 각 모형의 기울기·절편과 예측 기울기(`T3_fits.csv`와 T2 맞춤에서 추출).
- `fig5_mobility.csv`: σ_M/ρ_m을 사각 얼음(Δ/T)과 벌집(Δ_m/T)에 대해 같은 형식으로 둔다.
- `fig5_height_size.csv`: TIAFM τ_long(L)을 온도별로 둔다.

### D7. 소산 그림 (Fig. 6)

- `fig6_zeta.csv`: x ∈ [−6, 6], 0.01 간격. 열은 `x, zeta_Gint, zeta_def, dzeta_def, S_per_vertex, cumL_from0`이다.
  - zeta_def는 꼬리를 포함한 τ_full로 계산한다.
  - cumL은 0에서 x까지의 ∫√ζ_def |dx|다.
- `fig6_protocols.csv`: 세 계열(sat, plat, pair)의 일정 열역학 속도 프로토콜 x(s)를 s = t/τ_tot ∈ [0, 1]의 101점으로 둔다(ζ_def 기준).
- `fig6_runs.csv`: `T4_runs_refined.csv`에서 그림에 쓸 열만 남긴다. 열은 `series, protocol, r, tau_tot, Sigma, dSigma, Sigma_pred_Gint, Sigma_pred_def, ratio_def, dratio_def, fdt`이다(혼합 βΔF 기준).

### D8. MANIFEST와 점검

- `figures/data/MANIFEST.md`: 파일마다 한 절. 출처(파일·커밋), 열 설명, 필터, 단위, 새로 계산한 것인지 추출한 것인지를 적는다.
- `tests/test_figure_data.py`: 아래를 점검한다.
  - 새 파일의 행 수와 열 이름
  - D3의 x = 0 값이 `exact_thermo.csv`와 10⁻⁶ 안에서 같은지
  - D4의 lnA가 `T2_fits.csv`와 같은지
  - D6·D7의 값이 원본 파일 값과 같은지

## 3. 하지 않을 것

- 그림 파일(PNG/PDF)과 그림 스크립트는 만들지 않는다. 기존 `figures/*.py`는 그대로 둔다.
- 맞춤 범위, c, g, 추정법은 바꾸지 않는다. 다르게 보이는 값이 나오면 원본을 고치지 말고 보고서에 적는다.
- 후속 과제(Var(βW)/2Σ, 저자장, λ, 아확산)는 이번 범위 밖이다.

## 4. 보고

- 끝나면 브랜치 이름과 커밋 해시, 새 파일 목록(행 수 포함), 테스트 결과를 채팅에 알린다.
- D1·D2·D3의 계산 시간을 적는다.

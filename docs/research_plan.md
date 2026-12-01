# Research plan summary

Full plan (Korean, kept up to date): https://claude.ai/artifact/LDzWUUrEwuHgGo5qCiLxpL

Evidence grades: [proof] [numerics] [conjecture].

## Core sentence (stage 0)

We show that the rate at which a frustrated magnet releases its field-tunable entropy is set by the
charge character of its entropy carriers: conserved Gauss-law charges relax by diffusion-limited
recombination, whereas neutral defects relax in a single move. In [111]-field spin ice this yields an
asymmetric relaxation function G((H − H_c)/T) and a nonmonotonic barrier E_a(H) that peaks at H_c/2.

## Predictions (stage 2)

| # | Statement | Grade |
| --- | --- | --- |
| P1 | ε_d = (0, −2J, 0, 6J), dimer cost 2H/3, H_c = 6J, Δm = (H_c − H)/3 | proof |
| P2 | η + 2η² = e^{−2x/3}, p = η/(1+3η); S max exactly at x = 0, S = ¼ ln(16/5) (thermodynamics known: Isakov et al. 2004) | proof (Husimi) |
| P3 | τ = τ₀ G(x) in the scaling limit | proof |
| P4 | G ∝ ln(1/ρ_m) e^{(22/21)\|x\|} on the plateau side; G = O(1) on the saturated side | numerics |
| P5 | ρ_m ∝ e^{−(8/7)Δm/T} in the 2D plateau (monomer dimension 1/4) | numerics |
| P6 | E_a(H) = (8/7)Δm + min(2Δm, 2H/3), maximum 22J/7 at H_c/2 | numerics |
| P7 | Along isentropes T ∝ \|H − H_c\| and τ is constant | proof (scaling limit) |
| P8 | The three carrier classes hold beyond spin ice | conjecture |

## Stage 4 tasks

1. G(x) for L = 32, 64, 128 and x ∈ [−12, 12] with continuous-time (n-fold way) dynamics; fit the asymptotics with error bars.
2. Full-model E_a(H) for L = 8, 12, 16 and H/J = 0–5.5 down to E_a/T ≈ 12; resolve the H = 2J deviation and the fast low-field mode in C_M.
3. Contrast models for P8: triangular Ising antiferromagnet (height type) and square ice in a field (flux type).
4. Magnetocaloric cycles at finite sweep rate: heat and entropy production versus r·τ(x); check P7.
5. (Optional) Dipolar spin ice above its critical endpoint.

## Open items

- Competing-work checks: Mostame et al. SI, Takatsu et al. full text, Otsuka (2011) for the 8/7 exponent.
- Systematic error of E_a (log correction or not: 0.3–0.5J).
- Target journal (PRL if P8 holds, otherwise PRB); artificial-spin-ice fabrication and imaging.

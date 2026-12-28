import DirichletDivisor.FrequencyLocalized.MordellLeafSum
import DirichletDivisor.FrequencyLocalized.LowEvaluatorTerms

/-!
# Hand-synchronised operation counts for the Mordell window evaluator (WP6, risk R5)

**Status: hand-synchronised, NOT formally tied to the value definitions.** The loop bounds are the
value definitions' own (`mordellAllN`, `mordellNmax`, `winCount`); the per-coefficient node counts
are the ones the explicit value lemmas use (`centralNr` for the central/quadrature route). The sync
lemmas below tie the *loop bounds*; the per-operation costs are a stated model.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Operations to produce one coefficient: `20` per quadrature node (central node count `nr`) plus a
constant overhead (E-recurrence step / Γ-series step / peeled correction). -/
def mordellCoefOps (nr : ℕ) : ℕ := 20 * (nr + 1) + 40

/-- Operations of one window polynomial: `N` coefficients plus a Horner evaluation. -/
def mordellWinOps (N nr : ℕ) : ℕ := N * (mordellCoefOps nr + 4) + 10

theorem mordellWinOps_mono_N {N N' : ℕ} (nr : ℕ) (h : N ≤ N') : mordellWinOps N nr ≤ mordellWinOps N' nr := by
  unfold mordellWinOps; nlinarith

theorem mordellWinOps_mono_nr (N : ℕ) {nr nr' : ℕ} (h : nr ≤ nr') : mordellWinOps N nr ≤ mordellWinOps N nr' := by
  unfold mordellWinOps mordellCoefOps; nlinarith

/-- **Sync lemma**: the window op count at the value definition's degree `mordellAllN` is bounded by
the uniform one at `mordellNmax`. -/
theorem mordellWinOps_unif (σ u0 δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (nr : ℕ) :
    mordellWinOps (mordellAllN σ u0 δ) nr ≤ mordellWinOps (mordellNmax σ δ) nr :=
  mordellWinOps_mono_N nr (mordellAllN_le_max σ u0 δ hσ hδ)

/-- Operations of one level: `W · N` windows (`W = (csOf τ).W`, `N` integer pieces), each one window
polynomial of degree at most `Nd`. -/
def levelOps (W N Nd nr : ℕ) : ℕ := W * N * mordellWinOps Nd nr + 10

/-- Operations of the schedule: `2L` k-terms, each at most `levelOps`. -/
def schedOps (L W N Nd nr : ℕ) : ℕ := 2 * L * levelOps W N Nd nr + 10

theorem levelOps_mono {W N N' Nd Nd' nr nr' : ℕ} (hN : N ≤ N') (hd : Nd ≤ Nd') (hr : nr ≤ nr') :
    levelOps W N Nd nr ≤ levelOps W N' Nd' nr' := by
  unfold levelOps
  have h1 := mordellWinOps_mono_N nr hd
  have h2 := mordellWinOps_mono_nr Nd' hr
  have h3 : mordellWinOps Nd nr ≤ mordellWinOps Nd' nr' := h1.trans h2
  have := Nat.mul_le_mul (Nat.mul_le_mul_left W hN) h3
  omega

/-- **Level ops from the closed-form window count**: with `W ≤ Wb`, `N ≤ Nb` (`Nb` from `NOf_le`),
`degree ≤ Nmax`, the level costs at most `Wb · Nb · mordellWinOps Nmax nr + 10`. -/
theorem levelOps_le (W Wb N Nb Nd Nmax nr : ℕ) (hW : W ≤ Wb) (hN : N ≤ Nb) (hd : Nd ≤ Nmax) :
    levelOps W N Nd nr ≤ levelOps Wb Nb Nmax nr := by
  unfold levelOps
  have h3 : mordellWinOps Nd nr ≤ mordellWinOps Nmax nr := mordellWinOps_mono_N nr hd
  have := Nat.mul_le_mul (Nat.mul_le_mul hW hN) h3
  omega

theorem schedOps_le_of {L W N Nd nr : ℕ} {B : ℕ} (h : levelOps W N Nd nr ≤ B) : schedOps L W N Nd nr ≤ 2 * L * B + 10 := by
  unfold schedOps
  have := Nat.mul_le_mul_left (2 * L) h
  omega

/-- Pole-cell `e_0`: `n` series terms, each a Γ-ratio step and a multiply (`40` ops/term), `+ 20`. -/
def e0PoleOps (n : ℕ) : ℕ := 40 * n + 20

/-- Dyadic-cell `e_0`: `N` Riemann nodes, each a complex exponential (`100` ops/node), `+ 20`. -/
def e0DyadicOps (N : ℕ) : ℕ := 100 * N + 20

/-- The `E`-recurrence for `n` coefficients after `e_0`: `20` ops per step (`A(k+2)e_{k+2}=…`). -/
def edgeERecOps (n : ℕ) : ℕ := 20 * n + 20

/-- Total ops of the `E`-part of one edge window of degree `n`: `e_0` (worse regime) + recurrence. -/
def edgeEOps (n nPole nDy : ℕ) : ℕ := max (e0PoleOps nPole) (e0DyadicOps nDy) + edgeERecOps n

theorem edgeEOps_mono {n n' p p' d d' : ℕ} (hn : n ≤ n') (hp : p ≤ p') (hd : d ≤ d') :
    edgeEOps n p d ≤ edgeEOps n' p' d' := by
  unfold edgeEOps e0PoleOps e0DyadicOps edgeERecOps
  have : max (40 * p + 20) (100 * d + 20) ≤ max (40 * p' + 20) (100 * d' + 20) :=
    max_le_max (by omega) (by omega)
  omega

/-- **Sync**: the pole-cell series length is the value definition's `poleM`-based degree
(`edgeSelN = 2 * poleM` in the pole cell), so `e0PoleOps` loops over at most `edgeSelN` terms. -/
theorem e0PoleOps_sync (σ u0 δ : ℝ) (h : u0 + 1 / 2 ≤ edgeA σ) (hσ2 : ¬σ ≤ 1 / 2) :
    e0PoleOps (poleM σ δ) ≤ e0PoleOps (edgeSelN σ u0 δ) := by
  unfold edgeSelN
  rw [if_neg hσ2, if_pos h]
  unfold e0PoleOps; omega

/-- `centralN` is logarithmic in `1/δ`. -/
theorem centralN_le (δ : ℝ) : (centralN δ : ℝ) ≤ 5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)) + 2 := by
  unfold centralN centralLam
  have h := Nat.ceil_lt_add_one (show 0 ≤ 5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)) by positivity)
  push_cast
  linarith

/-- `poleM` is logarithmic in `1/δ` and `1/σ`. -/
theorem poleM_le (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    (poleM σ δ : ℝ) ≤ 8 + (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
      (max 0 (Real.log (12 / (δ * Real.sqrt σ))) + 1) := by
  unfold poleM
  have h1 : ((max (max 8 (centralN (edgeDeltaP δ))) ⌈Real.log (12 / (δ * Real.sqrt σ))⌉₊ : ℕ) : ℝ) ≤
      (max 8 (centralN (edgeDeltaP δ)) : ℕ) + (⌈Real.log (12 / (δ * Real.sqrt σ))⌉₊ : ℕ) := by
    exact_mod_cast max_le (Nat.le_add_right _ _) (Nat.le_add_left _ _)
  have h2 : ((max 8 (centralN (edgeDeltaP δ)) : ℕ) : ℝ) ≤ 8 + (centralN (edgeDeltaP δ) : ℝ) := by
    exact_mod_cast max_le (Nat.le_add_right _ _) (Nat.le_add_left _ _)
  have h3 := centralN_le (edgeDeltaP δ)
  have h4 : ((⌈Real.log (12 / (δ * Real.sqrt σ))⌉₊ : ℕ) : ℝ) ≤ max 0 (Real.log (12 / (δ * Real.sqrt σ))) + 1 := by
    have := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.log (12 / (δ * Real.sqrt σ))) from le_max_left _ _)
    calc _ ≤ ((⌈max 0 (Real.log (12 / (δ * Real.sqrt σ)))⌉₊ : ℕ) : ℝ) := by
          exact_mod_cast Nat.ceil_mono (le_max_right _ _)
      _ ≤ _ := this.le
  have e : edgeDeltaP δ = 3 * δ / 8 := rfl
  rw [e] at h1 h2 h3 ⊢
  linarith

theorem dyadicDeg_le (c δ : ℝ) :
    (dyadicDeg c δ : ℝ) ≤ max 0 (Real.log (4 / (Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) + 1 := by
  unfold dyadicDeg
  have h := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.log (4 / (Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3))
    from le_max_left _ _)
  calc _ ≤ ((⌈max 0 (Real.log (4 / (Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3))⌉₊ : ℕ) : ℝ) := by
        exact_mod_cast Nat.ceil_mono (le_max_right _ _)
    _ ≤ _ := h.le

/-- `edgeNDy` is logarithmic. -/
theorem edgeNDy_le (c δ : ℝ) :
    (edgeNDy c δ : ℝ) ≤ (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
      (max 0 (Real.log (4 / (Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) + 1) := by
  unfold edgeNDy
  have h1 := centralN_le (edgeDeltaP δ)
  have h2 := dyadicDeg_le c δ
  have e : edgeDeltaP δ = 3 * δ / 8 := rfl
  rw [e] at h1
  have : ((max (centralN (edgeDeltaP δ)) (dyadicDeg c δ) : ℕ) : ℝ) ≤
      (centralN (edgeDeltaP δ) : ℝ) + (dyadicDeg c δ : ℝ) := by
    exact_mod_cast max_le (Nat.le_add_right _ _) (Nat.le_add_left _ _)
  rw [e] at this ⊢
  linarith

/-- `chebN` is logarithmic. -/
theorem chebN_le (δ : ℝ) : (chebN δ : ℝ) ≤ max 0 (Real.logb 2 (768 / δ)) + 2 := by
  unfold chebN
  have h := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.logb 2 (768 / δ)) from le_max_left _ _)
  have hm : ((⌈Real.logb 2 (768 / δ)⌉₊ : ℕ) : ℝ) ≤ max 0 (Real.logb 2 (768 / δ)) + 1 := by
    calc _ ≤ ((⌈max 0 (Real.logb 2 (768 / δ))⌉₊ : ℕ) : ℝ) := by
          exact_mod_cast Nat.ceil_mono (le_max_right _ _)
      _ ≤ _ := h.le
  push_cast
  linarith

/-- Degree bound of the pole Chebyshev cell (in terms of `poleCn δ`, itself logarithmic). -/
noncomputable def poleSelBound (σ δ : ℝ) : ℝ :=
  (poleCn δ : ℝ) + 2 * (8 + (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * (δ / (2 * (poleCn δ : ℝ) + 1)) / 8))) + 2) +
      (max 0 (Real.log (12 / ((δ / (2 * (poleCn δ : ℝ) + 1)) * Real.sqrt σ))) + 1))

theorem poleSelN_le (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) : (poleSelN σ δ : ℝ) ≤ poleSelBound σ δ := by
  have hc : (0 : ℝ) < 2 * (poleCn δ : ℝ) + 1 := by positivity
  have h := poleM_le σ (δ / (2 * (poleCn δ : ℝ) + 1)) hσ (div_pos hδ hc)
  unfold poleSelN poleSelBound
  have hm : ((max (poleCn δ) (2 * poleCm σ δ) : ℕ) : ℝ) ≤ (poleCn δ : ℝ) + 2 * (poleCm σ δ : ℝ) := by
    exact_mod_cast max_le (Nat.le_add_right _ _) (Nat.le_add_left _ _)
  have e : (poleCm σ δ : ℝ) = (poleM σ (δ / (2 * (poleCn δ : ℝ) + 1)) : ℝ) := rfl
  rw [e] at hm
  linarith

/-- Uniform degree of the dyadic Chebyshev cell. -/
noncomputable def edgeNstarBound (σ δ : ℝ) : ℝ :=
  max 0 (Real.logb 2 (1 / (δ / (48 * (30 + 32 / Real.sqrt σ))))) + 2

theorem edgeNstar_le (σ δ : ℝ) : (edgeNstar σ δ : ℝ) ≤ edgeNstarBound σ δ := by
  unfold edgeNstar edgeNstarBound bitsFor
  have h := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.logb 2 (1 / (δ / (48 * (30 + 32 / Real.sqrt σ))))) from le_max_left _ _)
  have h2 : ((⌈Real.logb 2 (1 / (δ / (48 * (30 + 32 / Real.sqrt σ))))⌉₊ : ℕ) : ℝ) ≤
      ((⌈max 0 (Real.logb 2 (1 / (δ / (48 * (30 + 32 / Real.sqrt σ)))))⌉₊ : ℕ) : ℝ) :=
    by exact_mod_cast Nat.ceil_mono (le_max_right _ _)
  push_cast
  linarith

/-- **`mordellNmax` is logarithmic in `1/δ` and `1/σ`** (uniform degree of all Mordell windows). -/
theorem mordellNmax_le (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    (mordellNmax σ δ : ℝ) ≤
      ((5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)) + 2) + (max 0 (Real.logb 2 (768 / δ)) + 2)) +
      (2 * (8 + (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
        (max 0 (Real.log (12 / (δ * Real.sqrt σ))) + 1)) +
      ((5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
        (max 0 (Real.log (4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) + 1))) +
      (poleSelBound σ δ + edgeNstarBound σ δ) := by
  unfold mordellNmax
  have h1 := centralN_le δ
  have h0 := chebN_le δ
  have h2 := poleM_le σ δ hσ hδ
  have h3 := edgeNDy_le (edgeA σ) δ
  have h2' : ((2 * poleM σ δ : ℕ) : ℝ) = 2 * (poleM σ δ : ℝ) := by push_cast; ring
  have h4 := poleSelN_le σ δ hσ hδ
  have h5 := edgeNstar_le σ δ
  have hm : ((max (max (centralN δ) (chebN δ))
      (max (max (2 * poleM σ δ) (edgeNDy (edgeA σ) δ)) (max (poleSelN σ δ) (edgeNstar σ δ))) : ℕ) : ℝ) ≤
      (centralN δ : ℝ) + (chebN δ : ℝ) + ((2 * poleM σ δ : ℕ) : ℝ) + (edgeNDy (edgeA σ) δ : ℝ) +
        (poleSelN σ δ : ℝ) + (edgeNstar σ δ : ℝ) := by
    exact_mod_cast max_le (max_le (by omega) (by omega))
      (max_le (max_le (by omega) (by omega)) (max_le (by omega) (by omega)))
  rw [h2'] at hm
  linarith

/-- Central quadrature node count: explicit real bound (polynomial in `σ`, `1/δ`, `centralY δ`,
the latter logarithmic in `1/δ`). -/
theorem centralNr_le (σ u0 δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    (centralNr σ u0 δ : ℝ) ≤
      (4 * (2 * Real.pi * σ * centralY δ + 2 * Real.pi * (|u0| + 1 / 16) + Real.pi * Real.sqrt 2)) *
        (centralY δ - -centralY δ) ^ 2 / (2 * (δ / 15)) + 2 := by
  unfold centralNr
  have hY : 0 ≤ centralY δ := by
    unfold centralY centralLam
    have := Real.pi_pos
    have : 0 ≤ max 0 (Real.log (15 * (112 / Real.pi) / δ)) := le_max_left _ _
    positivity
  have h : 0 ≤ (4 * (2 * Real.pi * σ * centralY δ + 2 * Real.pi * (|u0| + 1 / 16) + Real.pi * Real.sqrt 2)) *
        (centralY δ - -centralY δ) ^ 2 / (2 * (δ / 15)) := by
    have := Real.pi_pos
    positivity
  have := Nat.ceil_lt_add_one h
  push_cast
  linarith

/-- Real-valued form of `mordellWinOps`, for combining with the real bounds on `N` and `nr`. -/
theorem mordellWinOps_cast (N nr : ℕ) :
    (mordellWinOps N nr : ℝ) = (N : ℝ) * (20 * ((nr : ℝ) + 1) + 44) + 10 := by
  unfold mordellWinOps mordellCoefOps
  push_cast; ring

/-- Real-valued form of `schedOps`. -/
theorem schedOps_cast (L W N Nd nr : ℕ) :
    (schedOps L W N Nd nr : ℝ) =
      2 * L * ((W : ℝ) * N * ((Nd : ℝ) * (20 * ((nr : ℝ) + 1) + 44) + 10) + 10) + 10 := by
  unfold schedOps levelOps
  push_cast
  rw [mordellWinOps_cast]

/-- **Schedule op count from real bounds** on the window count `Wb`, piece count `Nb`, degree `Db`
and node count `Rb` (all nonnegative reals). -/
theorem schedOps_real_le (L W N Nd nr : ℕ) (Wb Nb Db Rb : ℝ)
    (hW : (W : ℝ) ≤ Wb) (hN : (N : ℝ) ≤ Nb) (hD : (Nd : ℝ) ≤ Db) (hR : (nr : ℝ) ≤ Rb) :
    (schedOps L W N Nd nr : ℝ) ≤ 2 * L * (Wb * Nb * (Db * (20 * (Rb + 1) + 44) + 10) + 10) + 10 := by
  rw [schedOps_cast]
  have h0 : (0 : ℝ) ≤ W := Nat.cast_nonneg _
  have h1 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have h2 : (0 : ℝ) ≤ Nd := Nat.cast_nonneg _
  have h3 : (0 : ℝ) ≤ nr := Nat.cast_nonneg _
  have h4 : (0 : ℝ) ≤ L := Nat.cast_nonneg _
  have hb : (0 : ℝ) ≤ Rb := h3.trans hR
  have hDb : (0 : ℝ) ≤ Db := h2.trans hD
  have hNb : (0 : ℝ) ≤ Nb := h1.trans hN
  have hWb : (0 : ℝ) ≤ Wb := h0.trans hW
  gcongr

/-- Only the product `W * N` of windows and pieces matters. -/
theorem schedOps_prod (L W N Nd nr : ℕ) : schedOps L W N Nd nr = schedOps L (W * N) 1 Nd nr := by
  unfold schedOps levelOps; rw [mul_one]

/-- **Schedule ops from the closed-form window count** `winCount` (`csW_NOf_le`), degree bound `Db`
and node bound `Rb`. -/
theorem schedOps_win_le (L W N Nd nr : ℕ) (P Db Rb : ℝ) (hP : ((W * N : ℕ) : ℝ) ≤ P)
    (hD : (Nd : ℝ) ≤ Db) (hR : (nr : ℝ) ≤ Rb) :
    (schedOps L W N Nd nr : ℝ) ≤ 2 * L * (P * (Db * (20 * (Rb + 1) + 44) + 10) + 10) + 10 := by
  rw [schedOps_prod]
  have := schedOps_real_le L (W * N) 1 Nd nr P 1 Db Rb hP (by simp) hD hR
  simpa using this

/-- Explicit real degree bound `mordellNmax_le` as a definition. -/
noncomputable def mordellDegBound (σ δ : ℝ) : ℝ :=
  ((5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)) + 2) + (max 0 (Real.logb 2 (768 / δ)) + 2)) +
  (2 * (8 + (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
    (max 0 (Real.log (12 / (δ * Real.sqrt σ))) + 1)) +
  ((5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
    (max 0 (Real.log (4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) + 1))) +
  (poleSelBound σ δ + edgeNstarBound σ δ)

/-- Explicit real node bound `centralNr_le` as a definition. -/
noncomputable def centralNodeBound (σ u0 δ : ℝ) : ℝ :=
  (4 * (2 * Real.pi * σ * centralY δ + 2 * Real.pi * (|u0| + 1 / 16) + Real.pi * Real.sqrt 2)) *
    (centralY δ - -centralY δ) ^ 2 / (2 * (δ / 15)) + 2

/-- **Schedule cost, closed form.** For a schedule of `L` levels at quadratic parameter `τ`, slope `β`,
interval `[xa,xb]`, tolerance `δ`, with `u0` the window offset bound: the hand-synchronised operation
count is at most an explicit expression, logarithmic in the degree and polynomial in `1/δ`, `σ`, `β(xb-xa)`. -/
theorem schedOps_closed (L W N Nd nr : ℕ) (τ β xa xb σ u0 δ : ℝ)
    (hP : ((W * N : ℕ) : ℝ) ≤ winCount τ β xa xb) (hσ : 0 < σ) (hδ : 0 < δ)
    (hD : Nd ≤ mordellNmax σ δ) (hR : nr ≤ centralNr σ u0 δ) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (winCount τ β xa xb * (mordellDegBound σ δ * (20 * (centralNodeBound σ u0 δ + 1) + 44) + 10) + 10) + 10 :=
  schedOps_win_le L W N Nd nr _ _ _ hP
    ((Nat.cast_le.2 hD).trans (mordellNmax_le σ δ hσ hδ))
    ((Nat.cast_le.2 hR).trans (centralNr_le σ u0 δ hσ hδ))

/-- `winCount` is logarithmic in `1/edgeA(2τ)` times the linear piece count. -/
theorem winCount_le (τ β xa xb : ℝ) (hx : xa ≤ xb) :
    winCount τ β xa xb ≤
      2 * (max 0 (Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))) + 8) * (|β| * (xb - xa) + 2) := by
  unfold winCount
  have hc := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20))))
    from le_max_left _ _)
  have hm : ((⌈Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))⌉₊ : ℕ) : ℝ) ≤
      max 0 (Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))) + 1 := by
    calc _ ≤ ((⌈max 0 (Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20))))⌉₊ : ℕ) : ℝ) := by
          exact_mod_cast Nat.ceil_mono (le_max_right _ _)
      _ ≤ _ := hc.le
  have hp : 0 ≤ |β| * (xb - xa) + 2 := by
    have := abs_nonneg β; nlinarith
  push_cast
  exact mul_le_mul_of_nonneg_right (by linarith) hp

/-- Real bound on `chebBits`. -/
theorem chebBits_le (δ : ℝ) (hδ : 0 < δ) :
    (chebBits δ : ℝ) ≤ max 0 (Real.logb 2 (4 * ((max 0 (Real.logb 2 (768 / δ)) + 2)) / δ)) + 2 := by
  unfold chebBits
  have hn := chebN_le δ
  have hn0 : (0 : ℝ) < chebN δ := by exact_mod_cast chebN_pos δ
  have hmono : Real.logb 2 (4 * (chebN δ : ℝ) / δ) ≤ Real.logb 2 (4 * ((max 0 (Real.logb 2 (768 / δ)) + 2)) / δ) := by
    apply Real.logb_le_logb_of_le (by norm_num) (by positivity)
    apply div_le_div_of_nonneg_right _ hδ.le
    linarith
  have h := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.logb 2 (4 * (chebN δ : ℝ) / δ)) from le_max_left _ _)
  have hm : ((⌈Real.logb 2 (4 * (chebN δ : ℝ) / δ)⌉₊ : ℕ) : ℝ) ≤ max 0 (Real.logb 2 (4 * (chebN δ : ℝ) / δ)) + 1 := by
    calc _ ≤ ((⌈max 0 (Real.logb 2 (4 * (chebN δ : ℝ) / δ))⌉₊ : ℕ) : ℝ) := by
          exact_mod_cast Nat.ceil_mono (le_max_right _ _)
      _ ≤ _ := h.le
  push_cast
  have := max_le_max (le_refl (0 : ℝ)) hmono
  linarith

/-- Real bound on `chebL`. -/
theorem chebL_le (τ : ℝ) : (chebL τ : ℝ) ≤ max 0 (Real.logb 2 (1 / (2 * τ))) + 1 := by
  unfold chebL
  have h := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.logb 2 (1 / (2 * τ))) from le_max_left _ _)
  calc _ ≤ ((⌈max 0 (Real.logb 2 (1 / (2 * τ)))⌉₊ : ℕ) : ℝ) := by
        exact_mod_cast Nat.ceil_mono (le_max_right _ _)
    _ ≤ _ := h.le

/-- Per-node cost of the oracle evaluator `mordellKApprox` at precision `chebBits δ`, level `chebL τ`. -/
noncomputable def oracleNodeTerms (τ δ : ℝ) : ℕ := kernelBaseTerms (chebBits δ) (chebL τ)

theorem oracleNodeTerms_le (τ δ : ℝ) (hδ : 0 < δ) :
    (oracleNodeTerms τ δ : ℝ) ≤ 2356 *
      (max 0 (Real.logb 2 (4 * ((max 0 (Real.logb 2 (768 / δ)) + 2)) / δ)) + 2 +
        (max 0 (Real.logb 2 (1 / (2 * τ))) + 1) + 7) ^ 2 := by
  unfold oracleNodeTerms
  have h := kernelBaseTerms_le (chebBits δ) (chebL τ)
  have h' : (kernelBaseTerms (chebBits δ) (chebL τ) : ℝ) ≤ 2356 * ((chebBits δ : ℝ) + chebL τ + 7) ^ 2 := by
    exact_mod_cast h
  refine h'.trans ?_
  have h1 := chebBits_le δ hδ
  have h2 := chebL_le τ
  have h0 : (0 : ℝ) ≤ (chebBits δ : ℝ) + chebL τ + 7 := by positivity
  have := pow_le_pow_left₀ h0 (by linarith : (chebBits δ : ℝ) + chebL τ + 7 ≤
    max 0 (Real.logb 2 (4 * ((max 0 (Real.logb 2 (768 / δ)) + 2)) / δ)) + 2 +
        (max 0 (Real.logb 2 (1 / (2 * τ))) + 1) + 7) 2
  linarith

/-- Explicit real bound on the oracle per-node term count. -/
noncomputable def oracleNodeBound (τ δ : ℝ) : ℝ :=
  2356 * (max 0 (Real.logb 2 (4 * ((max 0 (Real.logb 2 (768 / δ)) + 2)) / δ)) + 2 +
    (max 0 (Real.logb 2 (1 / (2 * τ))) + 1) + 7) ^ 2

/-- **Schedule cost, polylog form (`σ = 2τ ≤ 1/2`).** Every size is logarithmic in `1/δ`, `1/τ`
(degree `mordellDegBound`, per-node cost `oracleNodeBound`); the only non-logarithmic factor is the
window count `winCount`, itself logarithmic in `1/τ` times the linear piece count. -/
theorem schedOps_closed_cheb (L W N Nd nr : ℕ) (τ β xa xb δ : ℝ)
    (hP : ((W * N : ℕ) : ℝ) ≤ winCount τ β xa xb) (hτ : 0 < τ) (hδ : 0 < δ)
    (hD : Nd ≤ mordellNmax (2 * τ) δ) (hR : nr ≤ oracleNodeTerms τ δ) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (winCount τ β xa xb * (mordellDegBound (2 * τ) δ * (20 * (oracleNodeBound τ δ + 1) + 44) + 10) + 10) + 10 :=
  schedOps_win_le L W N Nd nr _ _ _ hP
    ((Nat.cast_le.2 hD).trans (mordellNmax_le (2 * τ) δ (by linarith) hδ))
    ((Nat.cast_le.2 hR).trans (oracleNodeTerms_le τ δ hδ))

theorem bitsFor_le_real (ε : ℝ) : (bitsFor ε : ℝ) ≤ max 0 (Real.logb 2 (1 / ε)) + 1 := by
  unfold bitsFor
  have h := Nat.ceil_lt_add_one (show 0 ≤ max 0 (Real.logb 2 (1 / ε)) from le_max_left _ _)
  calc _ ≤ ((⌈max 0 (Real.logb 2 (1 / ε))⌉₊ : ℕ) : ℝ) := by
        exact_mod_cast Nat.ceil_mono (le_max_right _ _)
    _ ≤ _ := h.le

/-- Uniform precision (bits) of the edge Chebyshev node oracle, over both cells. -/
noncomputable def edgeBitsStar (σ δ : ℝ) : ℕ :=
  max (poleCp δ) (bitsFor (δ / (8 * (edgeNstar σ δ : ℝ))))

theorem edgeCp_le_star (σ δ c : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hc : edgeA σ < c) :
    edgeCp c δ ≤ edgeBitsStar σ δ := by
  unfold edgeBitsStar edgeCp
  have hs : (0 : ℝ) < edgeNstar σ δ := by
    have : 0 < edgeNstar σ δ := by unfold edgeNstar; omega
    exact_mod_cast this
  refine le_max_of_le_right (bitsFor_anti (by positivity) ?_)
  have h := edgeCn_le_star σ δ c hσ hδ hc
  have h0 : (0 : ℝ) < edgeCn c δ := by exact_mod_cast edgeCn_pos c δ
  have h1 : (edgeCn c δ : ℝ) ≤ edgeNstar σ δ := by exact_mod_cast h
  exact div_le_div_of_nonneg_left hδ.le (by positivity) (by linarith)

/-- Per-node term count of the edge Chebyshev oracle (uniform over cells). -/
noncomputable def edgeNodeTerms (σ δ : ℝ) : ℕ := kernelBaseTerms (edgeBitsStar σ δ) (chebL (σ / 2))

theorem edgeBitsStar_le (σ δ : ℝ) (hδ : 0 < δ) (hσ : 0 < σ) :
    (edgeBitsStar σ δ : ℝ) ≤
      max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) := by
  unfold edgeBitsStar
  have h1 : ((poleCp δ : ℕ) : ℝ) ≤ max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1 :=
    bitsFor_le_real _
  have h2 := bitsFor_le_real (δ / (8 * (edgeNstar σ δ : ℝ)))
  rw [Nat.cast_max]
  exact max_le_max h1 h2

theorem edgeNodeTerms_le (σ δ : ℝ) (hδ : 0 < δ) (hσ : 0 < σ) :
    (edgeNodeTerms σ δ : ℝ) ≤ 2356 * (max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7) ^ 2 := by
  unfold edgeNodeTerms
  have h' : (kernelBaseTerms (edgeBitsStar σ δ) (chebL (σ / 2)) : ℝ) ≤
      2356 * ((edgeBitsStar σ δ : ℝ) + chebL (σ / 2) + 7) ^ 2 := by
    exact_mod_cast kernelBaseTerms_le (edgeBitsStar σ δ) (chebL (σ / 2))
  refine h'.trans ?_
  have h1 := edgeBitsStar_le σ δ hδ hσ
  have h2 := chebL_le (σ / 2)
  have h0 : (0 : ℝ) ≤ (edgeBitsStar σ δ : ℝ) + chebL (σ / 2) + 7 := by positivity
  have := pow_le_pow_left₀ h0 (by linarith : (edgeBitsStar σ δ : ℝ) + chebL (σ / 2) + 7 ≤
    max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7) 2
  linarith

/-- Explicit real bound on the edge oracle per-node term count. -/
noncomputable def edgeNodeBound (σ δ : ℝ) : ℝ :=
  2356 * (max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7) ^ 2

/-- **Schedule cost with edge cells.** The per-node count `nr` covers the central oracle and the
edge Chebyshev oracle; all degrees are `mordellDegBound` (central and edge). -/
theorem schedOps_closed_edge (L W N Nd nr : ℕ) (τ β xa xb δ : ℝ)
    (hP : ((W * N : ℕ) : ℝ) ≤ winCount τ β xa xb) (hτ : 0 < τ) (hδ : 0 < δ)
    (hD : Nd ≤ mordellNmax (2 * τ) δ) (hR : nr ≤ max (oracleNodeTerms τ δ) (edgeNodeTerms (2 * τ) δ)) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (winCount τ β xa xb * (mordellDegBound (2 * τ) δ *
        (20 * (max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ) + 1) + 44) + 10) + 10) + 10 := by
  have h1 := oracleNodeTerms_le τ δ hδ
  have h2 := edgeNodeTerms_le (2 * τ) δ hδ (by linarith)
  have hR' : (nr : ℝ) ≤ max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ) := by
    have : (nr : ℝ) ≤ max (oracleNodeTerms τ δ : ℝ) (edgeNodeTerms (2 * τ) δ : ℝ) := by
      rcases max_cases (oracleNodeTerms τ δ) (edgeNodeTerms (2 * τ) δ) with ⟨h, _⟩ | ⟨h, _⟩ <;>
        [exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_left _ _); exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_right _ _)]
    refine this.trans (max_le_max ?_ ?_)
    · exact h1
    · unfold edgeNodeBound; convert h2 using 3
  exact schedOps_win_le L W N Nd nr _ _ _ hP
    ((Nat.cast_le.2 hD).trans (mordellNmax_le (2 * τ) δ (by linarith) hδ)) hR'

theorem poleCn_le (δ : ℝ) : (poleCn δ : ℝ) ≤ max 0 (Real.logb 2 (1 / (δ / 1440))) + 2 := by
  unfold poleCn
  have := bitsFor_le_real (δ / 1440)
  push_cast
  linarith

theorem edgeNstar_le' (σ δ : ℝ) : (edgeNstar σ δ : ℝ) ≤ edgeNstarBound σ δ := edgeNstar_le σ δ

/-- Explicit (no `poleCn`) pole degree bound. -/
noncomputable def poleCnBound (δ : ℝ) : ℝ := max 0 (Real.logb 2 (1 / (δ / 1440))) + 2

theorem poleCn_pos' (δ : ℝ) : (1 : ℝ) ≤ poleCn δ := by exact_mod_cast poleCn_pos δ

theorem logb_inv_mono (δ P P' : ℝ) (hδ : 0 < δ) (hP : 0 < P) (h : P ≤ P') :
    max 0 (Real.logb 2 (1 / (δ / (8 * P)))) ≤ max 0 (Real.logb 2 (1 / (δ / (8 * P')))) := by
  apply max_le_max le_rfl
  apply Real.logb_le_logb_of_le (by norm_num) (by positivity)
  rw [one_div_div, one_div_div]
  exact div_le_div_of_nonneg_right (by linarith) hδ.le

/-- Fully explicit edge per-node bound. -/
noncomputable def edgeNodeBoundE (σ δ : ℝ) : ℝ :=
  2356 * (max (max 0 (Real.logb 2 (1 / (δ / (8 * poleCnBound δ)))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * edgeNstarBound σ δ)))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7) ^ 2

theorem edgeNodeBound_le (σ δ : ℝ) (hδ : 0 < δ) (hσ : 0 < σ) :
    edgeNodeBound σ δ ≤ edgeNodeBoundE σ δ := by
  unfold edgeNodeBound edgeNodeBoundE
  have hp : (0 : ℝ) < poleCn δ := by exact_mod_cast poleCn_pos δ
  have hn : (0 : ℝ) < edgeNstar σ δ := by
    have : 0 < edgeNstar σ δ := by unfold edgeNstar; omega
    exact_mod_cast this
  have h1 := logb_inv_mono δ _ _ hδ hp (poleCn_le δ)
  have h2 := logb_inv_mono δ _ _ hδ hn (edgeNstar_le σ δ)
  have hb : 0 ≤ max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7 := by positivity
  have h1' : max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1 ≤
      max 0 (Real.logb 2 (1 / (δ / (8 * poleCnBound δ)))) + 1 := by
    unfold poleCnBound; linarith
  have h2' : max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1 ≤
      max 0 (Real.logb 2 (1 / (δ / (8 * edgeNstarBound σ δ)))) + 1 := by linarith
  have hm := max_le_max h1' h2'
  have hq : (0 : ℝ) ≤ max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7 := hb
  have := pow_le_pow_left₀ hq (by linarith : _ ≤ max (max 0 (Real.logb 2 (1 / (δ / (8 * poleCnBound δ)))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * edgeNstarBound σ δ)))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7) 2
  linarith

/-- Fully explicit pole degree bound (no `poleCn` cast). -/
noncomputable def poleSelBoundE (σ δ : ℝ) : ℝ :=
  poleCnBound δ + 2 * (8 + (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * (δ / (2 * poleCnBound δ + 1)) / 8))) + 2) +
      (max 0 (Real.log (12 / ((δ / (2 * poleCnBound δ + 1)) * Real.sqrt σ))) + 1))

theorem poleSelBound_le (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) : poleSelBound σ δ ≤ poleSelBoundE σ δ := by
  unfold poleSelBound poleSelBoundE
  have hc := poleCn_le δ
  have hp : (1 : ℝ) ≤ poleCn δ := poleCn_pos' δ
  have hB : (poleCn δ : ℝ) ≤ poleCnBound δ := by unfold poleCnBound; exact hc
  have hd0 : 0 < δ / (2 * poleCnBound δ + 1) := by
    have : 0 < poleCnBound δ := by linarith
    positivity
  have hdle : δ / (2 * poleCnBound δ + 1) ≤ δ / (2 * (poleCn δ : ℝ) + 1) :=
    div_le_div_of_nonneg_left hδ.le (by positivity) (by linarith)
  have hd1 : 0 < δ / (2 * (poleCn δ : ℝ) + 1) := by positivity
  have hpi := Real.pi_pos
  have l1 : Real.log (15 * (112 / Real.pi) / (3 * (δ / (2 * (poleCn δ : ℝ) + 1)) / 8)) ≤
      Real.log (15 * (112 / Real.pi) / (3 * (δ / (2 * poleCnBound δ + 1)) / 8)) := by
    apply Real.log_le_log (by positivity)
    apply div_le_div_of_nonneg_left (by positivity) (by positivity)
    linarith
  have l2 : Real.log (12 / ((δ / (2 * (poleCn δ : ℝ) + 1)) * Real.sqrt σ)) ≤
      Real.log (12 / ((δ / (2 * poleCnBound δ + 1)) * Real.sqrt σ)) := by
    have hs := Real.sqrt_pos.2 hσ
    apply Real.log_le_log (by positivity)
    apply div_le_div_of_nonneg_left (by positivity) (by positivity)
    exact mul_le_mul_of_nonneg_right hdle hs.le |> fun h => by nlinarith
  have m1 := max_le_max (le_refl (0 : ℝ)) l1
  have m2 := max_le_max (le_refl (0 : ℝ)) l2
  linarith

end ThreeTen
end DirichletDivisor

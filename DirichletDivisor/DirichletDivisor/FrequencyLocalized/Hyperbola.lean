module
public import DirichletDivisor.DivisorSum
public import DirichletDivisor.ThreeTen.SmoothDefect

@[expose] public section
set_option linter.style.whitespace false

/-!
# Exact decomposition of `R(N)` for the `3/10` route (`3-10_conditional_case.md` §7.1)

All identities here are exact and unconditional.  Write the ramp sum over a rectangle

  `rect x a₀ a₁ b₀ b₁ = Σ_{a₀ < a ≤ a₁} Σ_{b₀ < b ≤ b₁} (x - ab)₊`.

* `R_eq_rect`  : `R(x) = rect x 0 M 0 M`, `M = ⌊x⌋₊` (divisor pairs);
* `hyperbola`  : `rect 0 M 0 M = 2·rect 0 Y 0 M - rect 0 Y 0 Y + rect Y M Y M` for `Y ≤ M`
  (Dirichlet's hyperbola trick at the column cutoff `Y`);
* `box_closed` : for `Y² ≤ x`, `rect x 0 Y 0 Y = Y² x - (Y(Y+1)/2)²` (polylog cost);
* `rect_extend_b` : widening the `b`-range past `x` adds nothing;
* `rect_eq_partialRieszBox` : the bridge to `SmoothDefect.partialRieszBox`;
* `R_exact_decomp` : with any compact mean-zero `ψ` of radius `L`,

  `R(N) = 2·(S - Corr) - Box + Mid`,

  `S = ∫ 𝓡_Y(N + t) dψ(t)` (smoothed partial Riesz mean, the analytic/dual side),
  `Corr = Σ_{|N - ab| < L, a ≤ Y} E(N - ab)` (local correction, `O(L)` pairs),
  `Box = Y² N - (Y(Y+1)/2)²` (elementary), `Mid = rect N Y M Y M` (the region
  `a, b > Y`, handled by the low Farey forest and its high cut).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory

theorem Icc_one_eq_Ioc_zero' (M : ℕ) : Icc 1 M = Ioc 0 M := by
  ext a
  simp only [mem_Icc, mem_Ioc]
  omega

/-- Ramp sum over the rectangle `(a₀, a₁] × (b₀, b₁]`. -/
noncomputable def rect (x : ℝ) (a0 a1 b0 b1 : ℕ) : ℝ :=
  ∑ a ∈ Ioc a0 a1, ∑ b ∈ Ioc b0 b1, max (x - (a : ℝ) * (b : ℝ)) 0

/-- Split the `a`-range. -/
theorem rect_split_a (x : ℝ) (a0 a1 a2 b0 b1 : ℕ) (h01 : a0 ≤ a1) (h12 : a1 ≤ a2) :
    rect x a0 a2 b0 b1 = rect x a0 a1 b0 b1 + rect x a1 a2 b0 b1 := by
  unfold rect
  exact (Finset.sum_Ioc_consecutive _ h01 h12).symm

/-- Split the `b`-range. -/
theorem rect_split_b (x : ℝ) (a0 a1 b0 b1 b2 : ℕ) (h01 : b0 ≤ b1) (h12 : b1 ≤ b2) :
    rect x a0 a1 b0 b2 = rect x a0 a1 b0 b1 + rect x a0 a1 b1 b2 := by
  unfold rect
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun a _ => (Finset.sum_Ioc_consecutive _ h01 h12).symm)

/-- Swap the roles of `a` and `b`. -/
theorem rect_swap (x : ℝ) (a0 a1 b0 b1 : ℕ) :
    rect x a0 a1 b0 b1 = rect x b0 b1 a0 a1 := by
  unfold rect
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun b _ => Finset.sum_congr rfl (fun a _ => ?_))
  rw [mul_comm]

/-- **Hyperbola split** at the column cutoff `Y ≤ M`. -/
theorem hyperbola (x : ℝ) (Y M : ℕ) (hYM : Y ≤ M) :
    rect x 0 M 0 M = 2 * rect x 0 Y 0 M - rect x 0 Y 0 Y + rect x Y M Y M := by
  have h1 := rect_split_a x 0 Y M 0 M (Nat.zero_le Y) hYM
  have h2 := rect_split_b x Y M 0 Y M (Nat.zero_le Y) hYM
  have h3 := rect_swap x Y M 0 Y
  have h4 := rect_split_b x 0 Y 0 Y M (Nat.zero_le Y) hYM
  linarith

/-- Pointwise: a pair contributes `x - ab` if `ab ≤ M` and nothing otherwise, when
`M ≤ x < M + 1`. -/
theorem ramp_eq_ite (x : ℝ) (M a b : ℕ) (hM1 : (M : ℝ) ≤ x) (hM2 : x < (M : ℝ) + 1) :
    (if a * b ≤ M then x - ((a * b : ℕ) : ℝ) else 0) = max (x - (a : ℝ) * (b : ℝ)) 0 := by
  split_ifs with hab
  · have hc : ((a * b : ℕ) : ℝ) ≤ (M : ℝ) := by exact_mod_cast hab
    push_cast at hc ⊢
    exact (max_eq_left (by linarith)).symm
  · have h1 : M + 1 ≤ a * b := by omega
    have hc : (M : ℝ) + 1 ≤ ((a * b : ℕ) : ℝ) := by exact_mod_cast h1
    push_cast at hc
    exact (max_eq_right (by linarith)).symm

/-- Divisor pairs as a square ramp sum, for `M ≤ x < M + 1`. -/
theorem pairs_eq_rect (x : ℝ) (M : ℕ) (hM1 : (M : ℝ) ≤ x) (hM2 : x < (M : ℝ) + 1) :
    ∑ k ∈ Icc 1 M, (d k : ℝ) * (x - (k : ℝ)) = rect x 0 M 0 M := by
  rw [sum_d_mul_eq_sum_pairs M (fun k : ℕ => x - (k : ℝ)), Finset.sum_filter,
    Finset.sum_product, Icc_one_eq_Ioc_zero']
  unfold rect
  refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => ?_))
  exact ramp_eq_ite x M a b hM1 hM2

/-- `R(x) = rect x 0 ⌊x⌋₊ 0 ⌊x⌋₊` for `x ≥ 0`. -/
theorem R_eq_rect (x : ℝ) (hx : 0 ≤ x) : R x = rect x 0 ⌊x⌋₊ 0 ⌊x⌋₊ := by
  unfold R
  exact pairs_eq_rect x ⌊x⌋₊ (Nat.floor_le hx) (Nat.lt_floor_add_one x)

/-- `Σ_{0 < a ≤ K} (c - a T) = K c - T · K(K+1)/2`. -/
theorem sum_Ioc_lin (K : ℕ) (c T : ℝ) :
    ∑ a ∈ Ioc 0 K, (c - (a : ℝ) * T) = (K : ℝ) * c - T * ((K : ℝ) * ((K : ℝ) + 1) / 2) := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Finset.sum_Ioc_succ_top (Nat.zero_le K), ih]
    push_cast
    ring

/-- **Elementary box.**  For `Y² ≤ x`, `rect x 0 Y 0 Y = Y² x - (Y(Y+1)/2)²`. -/
theorem box_closed (x : ℝ) (Y : ℕ) (hY : (Y : ℝ) ^ 2 ≤ x) :
    rect x 0 Y 0 Y = (Y : ℝ) ^ 2 * x - ((Y : ℝ) * ((Y : ℝ) + 1) / 2) ^ 2 := by
  unfold rect
  have hin : ∀ a ∈ Ioc 0 Y, ∑ b ∈ Ioc 0 Y, max (x - (a : ℝ) * (b : ℝ)) 0
      = (Y : ℝ) * x - (a : ℝ) * ((Y : ℝ) * ((Y : ℝ) + 1) / 2) := by
    intro a ha
    have haY : (a : ℝ) ≤ Y := by exact_mod_cast (mem_Ioc.mp ha).2
    have ha0 : (0 : ℝ) ≤ a := Nat.cast_nonneg a
    rw [← sum_Ioc_lin Y x (a : ℝ)]
    refine Finset.sum_congr rfl (fun b hb => ?_)
    have hbY : (b : ℝ) ≤ Y := by exact_mod_cast (mem_Ioc.mp hb).2
    have hb0 : (0 : ℝ) ≤ b := Nat.cast_nonneg b
    have hab : (a : ℝ) * b ≤ (Y : ℝ) ^ 2 := by
      calc (a : ℝ) * b ≤ (Y : ℝ) * Y := mul_le_mul haY hbY hb0 (Nat.cast_nonneg Y)
        _ = (Y : ℝ) ^ 2 := by ring
    rw [max_eq_left (show (0 : ℝ) ≤ x - (a : ℝ) * (b : ℝ) by linarith), mul_comm (a : ℝ)]
  rw [Finset.sum_congr rfl hin, sum_Ioc_lin Y ((Y : ℝ) * x) ((Y : ℝ) * ((Y : ℝ) + 1) / 2)]
  ring

/-- Widening the `b`-range beyond `x` adds nothing (every `a ≥ 1`). -/
theorem rect_extend_b (x : ℝ) (a0 a1 M X : ℕ) (hMX : M ≤ X) (hx : x < (M : ℝ) + 1) :
    rect x a0 a1 0 X = rect x a0 a1 0 M := by
  rw [rect_split_b x a0 a1 0 M X (Nat.zero_le M) hMX]
  have hz : rect x a0 a1 M X = 0 := by
    unfold rect
    apply Finset.sum_eq_zero
    intro a ha
    apply Finset.sum_eq_zero
    intro b hb
    have ha1 : (1 : ℝ) ≤ a := by
      have : 1 ≤ a := by
        have := (mem_Ioc.mp ha).1
        omega
      exact_mod_cast this
    have hb1 : (M : ℝ) + 1 ≤ b := by
      have : M + 1 ≤ b := (mem_Ioc.mp hb).1
      exact_mod_cast this
    have hb0 : (0 : ℝ) ≤ b := Nat.cast_nonneg b
    have hab : (b : ℝ) ≤ (a : ℝ) * b := le_mul_of_one_le_left hb0 ha1
    exact max_eq_right (by linarith)
  rw [hz, add_zero]

/-- Bridge to the smoothing file's pair-indexed partial Riesz mean. -/
theorem rect_eq_partialRieszBox (T : ℝ) (Y X : ℕ) :
    rect T 0 Y 0 X = partialRieszBox Y X T := by
  unfold rect partialRieszBox
  rw [Finset.sum_product, Icc_one_eq_Ioc_zero' Y, Icc_one_eq_Ioc_zero' X]
  simp only [Nat.cast_mul]

/-- `Y² ≤ N` forces `Y ≤ ⌊N⌋₊`. -/
theorem Y_le_floor (N : ℝ) (Y : ℕ) (hY : (Y : ℝ) ^ 2 ≤ N) : Y ≤ ⌊N⌋₊ := by
  apply Nat.le_floor
  have hYY : (Y : ℝ) ≤ (Y : ℝ) ^ 2 := by
    rcases Nat.eq_zero_or_pos Y with h0 | h0
    · simp [h0]
    · have h1 : (1 : ℝ) ≤ Y := by exact_mod_cast h0
      nlinarith
  linarith

/-- The pair-indexed local correction `Σ_{a ≤ Y, b ≤ X, |N - ab| < L} E(N - ab)`. -/
noncomputable def corrSum (ψ : Measure ℝ) (L N : ℝ) (Y X : ℕ) : ℝ :=
  ∑ p ∈ (Icc 1 Y ×ˢ Icc 1 X).filter (fun p => |N - ((p.1 * p.2 : ℕ) : ℝ)| < L),
    defect ψ (N - ((p.1 * p.2 : ℕ) : ℝ))

/-- The smoothed partial Riesz mean `∫ 𝓡_Y(N + t) dψ(t)` (with `b ≤ X`). -/
noncomputable def smoothS (ψ : Measure ℝ) (N : ℝ) (Y X : ℕ) : ℝ :=
  ∫ t, partialRieszBox Y X (N + t) ∂ψ

/-- The elementary box term `Y² N - (Y(Y+1)/2)²`. -/
noncomputable def boxTerm (N : ℝ) (Y : ℕ) : ℝ :=
  (Y : ℝ) ^ 2 * N - ((Y : ℝ) * ((Y : ℝ) + 1) / 2) ^ 2

/-- The middle region `a, b > Y`, `ab ≤ N`. -/
noncomputable def midTerm (N : ℝ) (Y : ℕ) : ℝ := rect N Y ⌊N⌋₊ Y ⌊N⌋₊

/-- **Exact decomposition.**  For `N ≥ 0`, `Y² ≤ N`, `⌊N⌋₊ ≤ X`, and any compact mean-zero
smoothing measure `ψ` of radius `L ≥ 0`:

  `R(N) = 2 (S - Corr) - Box + Mid`. -/
theorem R_exact_decomp {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (hL : 0 ≤ L)
    (N : ℝ) (hN : 0 ≤ N) (Y X : ℕ) (hY : (Y : ℝ) ^ 2 ≤ N) (hX : ⌊N⌋₊ ≤ X) :
    R N = 2 * (smoothS ψ N Y X - corrSum ψ L N Y X) - boxTerm N Y + midTerm N Y := by
  have hYM := Y_le_floor N Y hY
  have hlt : N < (⌊N⌋₊ : ℝ) + 1 := Nat.lt_floor_add_one N
  have hcorr := partialRiesz_smoothing_correction h hL Y X N
  have hext := rect_extend_b N 0 Y ⌊N⌋₊ X hX hlt
  have hbridge := rect_eq_partialRieszBox N Y X
  have hbox := box_closed N Y hY
  rw [R_eq_rect N hN, hyperbola N Y ⌊N⌋₊ hYM]
  unfold smoothS corrSum boxTerm midTerm
  rw [← hext, hbridge, hbox]
  linarith

end ThreeTen
end DirichletDivisor

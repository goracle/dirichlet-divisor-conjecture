import DirichletDivisor.Sladkey.GRec

set_option linter.style.whitespace false

/-!
# Sladkey: the exact child offsets `ε₂' = 1 + E⁻ − {f}` and `ε₁' = 1 + E⁺ − f_r`

(`left_child_offset` Lemma 1, `right_block` Lemma 1(b); the left/right pair of the exact identities
behind `Surv`.)

For a post-strip parent with data `(p,q,K,D,c₁,c₂)` put, for real `t`,

* `f(t)  = (K t − √(t² − 4pn)) / (2p)`,
* `F₀(t) = t + f(t)`, `E(t) = F₀(t) − 2√(nD)`.

Then, with `t₀ = u₄ + c₁` (left child) and `t₅ = u₄ + 1 + c₁` (right child):

* `eps2_child1_eq` : `ε₂(child₁) = 1 + E(t₀) − (f(t₀) − ⌊f(t₀)⌋)`;
* `eps1_child2_eq` : `ε₁(child₂) = 1 + E(t₅) − (f(t₅) − ⌊f(t₅)⌋)`;
* `Eof_nonneg`     : `E(t) ≥ 0` for `t² ≥ 4pn` (convexity of `F₀`, minimum `2√(nD)`), so both
  child offsets lie in `(E, 1 + E]` and are positive.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Non-strict form of `off_real`. -/
theorem off_real_le (p q K D n t z : ℝ) (hp : 0 < p) (hK0 : 0 ≤ K) (hK2 : K ^ 2 = 4 * p * q + 1)
    (hD : D = p + q + K) (hDpos : 0 < D) (hn : 0 ≤ n) (ht : 0 ≤ t) (hdisc : 4 * p * n ≤ t ^ 2)
    (hz : K * t ≤ (z + 1) * (2 * p) + Real.sqrt (t ^ 2 - 4 * p * n)) :
    4 * D * n ≤ (t + z + 1) ^ 2 := by
  set s := Real.sqrt (t ^ 2 - 4 * p * n) with hs
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hs2 : s ^ 2 = t ^ 2 - 4 * p * n := Real.sq_sqrt (by linarith)
  set r := Real.sqrt (n * D) with hr
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = n * D := Real.sq_sqrt (mul_nonneg hn hDpos.le)
  have hT : (K + 2 * p) ^ 2 = 4 * p * D + 1 := by rw [hD]; nlinarith [hK2]
  have h5 : 0 ≤ D * s ^ 2 - 2 * r * s + n := by
    have e : D * (D * s ^ 2 - 2 * r * s + n) = (D * s - r) ^ 2 := by
      linear_combination (-1 : ℝ) * hr2
    by_contra hneg
    push_neg at hneg
    have := mul_neg_of_pos_of_neg hDpos hneg
    nlinarith [sq_nonneg (D * s - r)]
  have hY : 4 * p * r + s ≤ t * (K + 2 * p) := by
    by_contra hlt
    push_neg at hlt
    have h0 : 0 ≤ t * (K + 2 * p) := mul_nonneg ht (by linarith)
    have hsq := mul_self_lt_mul_self h0 hlt
    have ht2 : t ^ 2 = s ^ 2 + 4 * p * n := by linarith
    have hL : (t * (K + 2 * p)) * (t * (K + 2 * p)) = (s ^ 2 + 4 * p * n) * (4 * p * D + 1) := by
      have : (t * (K + 2 * p)) * (t * (K + 2 * p)) = t ^ 2 * (K + 2 * p) ^ 2 := by ring
      rw [this, hT, ht2]
    have hpr : p ^ 2 * r ^ 2 = p ^ 2 * (n * D) := by rw [hr2]
    nlinarith [hsq, hL, mul_nonneg hp.le h5, hpr]
  have hz' : 4 * p * r ≤ 2 * p * (t + z + 1) := by nlinarith [hz, hY]
  have h2r : 2 * r ≤ t + z + 1 := by
    by_contra h
    push_neg at h
    nlinarith [mul_lt_mul_of_pos_left h hp]
  have := mul_self_le_mul_self (by linarith : 0 ≤ 2 * r) h2r
  nlinarith [hr2, this]

/-- `f(t) = (K t − √(t² − 4pn)) / (2p)`. -/
noncomputable def fOf (F : Farey) (n t : ℝ) : ℝ :=
  ((F.K : ℝ) * t - Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n)) / (2 * (F.p : ℝ))

/-- `E(t) = t + f(t) − 2√(nD)`  (`E⁻` at `t₀`, `E⁺` at `t₅`). -/
noncomputable def Eof (F : Farey) (n t : ℝ) : ℝ :=
  t + fOf F n t - 2 * Real.sqrt (n * (F.D : ℝ))

/-- **`E ≥ 0`**: `F₀` has minimum `2√(nD)`. -/
theorem Eof_nonneg (F : Farey) (n t : ℝ) (hp : 0 < F.p) (hn : 0 ≤ n) (ht : 0 ≤ t)
    (hdisc : 4 * (F.p : ℝ) * n ≤ t ^ 2) : 0 ≤ Eof F n t := by
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  have hK1 : (1 : ℝ) ≤ F.K := by exact_mod_cast F.K_pos
  have hs : Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n) ≤ t :=
    Real.sqrt_le_iff.mpr ⟨ht, by nlinarith [mul_nonneg hpR.le hn]⟩
  have hf0 : 0 ≤ fOf F n t := by
    unfold fOf
    apply div_nonneg
    · nlinarith [hs, mul_le_mul_of_nonneg_right hK1 ht]
    · positivity
  have hmul : fOf F n t * (2 * (F.p : ℝ)) = (F.K : ℝ) * t - Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n) := by
    unfold fOf; field_simp
  have key := off_real_le (F.p : ℝ) (F.q : ℝ) (F.K : ℝ) (F.D : ℝ) n t (fOf F n t - 1) hpR
    (Nat.cast_nonneg _) hK2R hDR hDpos hn ht hdisc (by linarith [hmul])
  have h4 : 4 * (F.D : ℝ) * n ≤ (t + fOf F n t) ^ 2 := by
    have e : t + (fOf F n t - 1) + 1 = t + fOf F n t := by ring
    rw [e] at key; exact key
  unfold Eof
  have : Real.sqrt (n * (F.D : ℝ)) ≤ (t + fOf F n t) / 2 :=
    Real.sqrt_le_iff.mpr ⟨by linarith, by nlinarith [h4]⟩
  linarith

/-- Floor spec in the form `z ≤ f(t) < z + 1`, for `z = ⌊f(t)⌋` computed by `Vfloor`. -/
theorem vfloor_spec (n : ℕ) (N2 : Node) (hp : 0 < N2.F.p) (u v : ℕ)
    (hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2)
    (hv : (v : ℤ) = N2.Vfloor n u) :
    ((v : ℝ) + N2.c2 ≤ fOf N2.F n ((u : ℝ) + N2.c1)) ∧
    (fOf N2.F n ((u : ℝ) + N2.c1) < (v : ℝ) + N2.c2 + 1) := by
  have hd0 : (0 : ℤ) ≤ ((u : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n := by
    have : (4 * N2.F.p * n : ℤ) < (((u + N2.c1 : ℕ)) : ℤ) ^ 2 := by exact_mod_cast hd
    push_cast at this
    linarith
  have hpz : (0 : ℤ) < (N2.F.p : ℤ) := by exact_mod_cast hp
  have hden : (0 : ℤ) < 2 * (N2.F.p : ℤ) := by linarith
  have s0 := floorLinSqrt_spec ((N2.F.K : ℤ) * ((u : ℤ) + N2.c1))
    (((u : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) hd0 hden
  simp only [Node.Vfloor, Node.tt] at hv
  have e0 : floorLinSqrt ((N2.F.K : ℤ) * ((u : ℤ) + N2.c1))
      (((u : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) =
      (v : ℤ) + N2.c2 := by linarith [hv]
  rw [e0] at s0
  push_cast at s0
  have hpR : (0 : ℝ) < (N2.F.p : ℝ) := by exact_mod_cast hp
  unfold fOf
  constructor
  · rw [le_div_iff₀ (by positivity)]; linarith [s0.1]
  · rw [div_lt_iff₀ (by positivity)]; linarith [s0.2]

/-- **Left child offset, exactly**: `ε₂' = 1 + E(t₀) − (f(t₀) − z)`. -/
theorem eps2_child1_eq (n : ℕ) (N2 : Node) (_hp : 0 < N2.F.p) (u4 v4 : ℕ)
    (_hd : 4 * N2.F.p * n < (u4 + N2.c1) ^ 2) (_hv4 : (v4 : ℤ) = N2.Vfloor n u4) :
    eps2 n (N2.child1 u4 (u4 + v4)) =
      1 + Eof N2.F n ((u4 : ℝ) + N2.c1) -
        (fOf N2.F n ((u4 : ℝ) + N2.c1) - ((v4 : ℝ) + N2.c2)) := by
  have hc : (√((N2.F.D : ℝ) * n)) = √(n * (N2.F.D : ℝ)) := by rw [mul_comm]
  unfold eps2 Eof
  simp only [Node.child1, Farey.leftChild_q]
  push_cast
  rw [hc]
  ring

/-- **Right child offset, exactly**: `ε₁' = 1 + E(t₅) − (f(t₅) − z₅)`. -/
theorem eps1_child2_eq (n : ℕ) (N2 : Node) (_hp : 0 < N2.F.p) (u4 v5 : ℕ)
    (_hd : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2) (_hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    eps1 n (N2.child2 (u4 + 1 + v5) v5) =
      1 + Eof N2.F n (((u4 : ℝ) + 1) + N2.c1) -
        (fOf N2.F n (((u4 : ℝ) + 1) + N2.c1) - ((v5 : ℝ) + N2.c2)) := by
  have hc : (√((N2.F.D : ℝ) * n)) = √(n * (N2.F.D : ℝ)) := by rw [mul_comm]
  unfold eps1 Eof
  simp only [Node.child2, Farey.rightChild_p]
  push_cast
  rw [hc]
  ring

/-- Bounds `E < ε₂' ≤ 1 + E`, `0 < ε₂'` for the left child (`u₄ ≥ 1`, offset invariant). -/
theorem eps2_child1_bounds (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v4 : ℕ) (hu1 : 1 ≤ u4) (hv4 : (v4 : ℤ) = N2.Vfloor n u4) :
    Eof N2.F n ((u4 : ℝ) + N2.c1) < eps2 n (N2.child1 u4 (u4 + v4)) ∧
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 1 + Eof N2.F n ((u4 : ℝ) + N2.c1) ∧
    0 ≤ Eof N2.F n ((u4 : ℝ) + N2.c1) ∧ 0 < eps2 n (N2.child1 u4 (u4 + v4)) := by
  have hd : 4 * N2.F.p * n < (u4 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ ((u4 : ℝ) + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((u4 + N2.c1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast hd
    push_cast at this; linarith
  have hE := Eof_nonneg N2.F n _ hp (Nat.cast_nonneg _) (by positivity) hdR
  obtain ⟨h1, h2⟩ := vfloor_spec n N2 hp u4 v4 hd hv4
  have hid := eps2_child1_eq n N2 hp u4 v4 hd hv4
  refine ⟨by linarith, by linarith, hE, by linarith⟩

/-- Bounds `E < ε₁' ≤ 1 + E`, `0 < ε₁'` for the right child. -/
theorem eps1_child2_bounds (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v5 : ℕ) (hu1 : 1 ≤ u4) (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    Eof N2.F n (((u4 : ℝ) + 1) + N2.c1) < eps1 n (N2.child2 (u4 + 1 + v5) v5) ∧
    eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤ 1 + Eof N2.F n (((u4 : ℝ) + 1) + N2.c1) ∧
    0 ≤ Eof N2.F n (((u4 : ℝ) + 1) + N2.c1) ∧ 0 < eps1 n (N2.child2 (u4 + 1 + v5) v5) := by
  have hd : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ (((u4 : ℝ) + 1) + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((u4 + 1 + N2.c1 : ℕ)) : ℝ) ^ 2 := by
      exact_mod_cast hd
    push_cast at this; linarith
  have hE := Eof_nonneg N2.F n _ hp (Nat.cast_nonneg _) (by positivity) hdR
  have hd' : 4 * N2.F.p * n < ((u4 + 1) + N2.c1) ^ 2 := hd
  have hv5' : ((v5 : ℕ) : ℤ) = N2.Vfloor n (u4 + 1) := hv5
  obtain ⟨h1, h2⟩ := vfloor_spec n N2 hp (u4 + 1) v5 hd' hv5'
  have hid := eps1_child2_eq n N2 hp u4 v5 hd hv5
  push_cast at h1 h2
  refine ⟨by linarith, by linarith, hE, by linarith⟩

end Sladkey
end DirichletDivisor

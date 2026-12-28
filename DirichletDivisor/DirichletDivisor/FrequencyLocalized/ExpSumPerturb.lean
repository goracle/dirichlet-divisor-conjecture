import DirichletDivisor.FrequencyLocalized.QuadI2Cross
import DirichletDivisor.FrequencyLocalized.ExpSumTableSpec
import DirichletDivisor.FrequencyLocalized.SaddleSeries

/-!
# WP9(a): eliminating a bounded phase perturbation from an exponential sum (Hiary (4.41)–(4.42))

If the phase is `P(k) + g(k)` with `|g| ≤ G` on `0 ≤ k ≤ M`, then
`Σ_k k^l e(P k + g k)` equals `Σ_{m<n} (2πi)^m/m! Σ_k k^l g(k)^m e(P k)` up to
`(M+1) M^l · 2 (2πG)^n / n!` (take `n ≈ log(1/ε)` terms).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem expSum_perturb (M l n : ℕ) (P g : ℕ → ℝ) (G : ℝ)
    (hg : ∀ k ∈ Finset.range (M + 1), |g k| ≤ G) (hn : 2 * (2 * Real.pi * G) ≤ (n : ℝ) + 1) :
    ‖∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l *
        Complex.exp (2 * Real.pi * Complex.I * ((P k + g k : ℝ) : ℂ)) -
      ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
        ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((g k : ℝ) : ℂ) ^ m *
          Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ))‖ ≤
      ((M : ℝ) + 1) * (M : ℝ) ^ l * (2 * (2 * Real.pi * G) ^ n / (n.factorial : ℝ)) := by
  have hrw : ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
        ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((g k : ℝ) : ℂ) ^ m *
          Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ)) =
      ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ)) *
        ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (g k : ℂ)) ^ m / (m.factorial : ℂ) := by
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun k _ => ?_
    rw [mul_pow]; ring
  rw [hrw, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have hk : ∀ k ∈ Finset.range (M + 1), ‖(k : ℂ) ^ l *
      Complex.exp (2 * Real.pi * Complex.I * ((P k + g k : ℝ) : ℂ)) -
      (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ)) *
        ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (g k : ℂ)) ^ m / (m.factorial : ℂ)‖ ≤
      (M : ℝ) ^ l * (2 * (2 * Real.pi * G) ^ n / (n.factorial : ℝ)) := by
    intro k hkM
    have hkle : (k : ℝ) ≤ M := by exact_mod_cast Nat.lt_succ_iff.1 (Finset.mem_range.1 hkM)
    have hx : ‖2 * Real.pi * Complex.I * (g k : ℂ)‖ ≤ 2 * Real.pi * G := by
      rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_I]
      simp only [norm_mul, Complex.norm_ofNat, Complex.norm_real, Real.norm_eq_abs,
        abs_of_pos Real.pi_pos, mul_one]
      have := hg k hkM
      nlinarith [Real.pi_pos]
    have hT := cexp_taylor_tail _ _ n hx hn
    have e : (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * ((P k + g k : ℝ) : ℂ)) -
        (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ)) *
          ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (g k : ℂ)) ^ m / (m.factorial : ℂ) =
        (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ)) *
          (Complex.exp (2 * Real.pi * Complex.I * (g k : ℂ)) -
            ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (g k : ℂ)) ^ m / (m.factorial : ℂ)) := by
      push_cast
      rw [mul_add, Complex.exp_add]; ring
    rw [e, norm_mul, norm_mul, norm_pow, Complex.norm_natCast]
    have hexp : ‖Complex.exp (2 * Real.pi * Complex.I * (P k : ℂ))‖ = 1 := by
      rw [show (2 * Real.pi * Complex.I * (P k : ℂ)) = ((2 * Real.pi * P k : ℝ) : ℂ) * Complex.I by
        push_cast; ring]
      exact Complex.norm_exp_ofReal_mul_I _
    rw [hexp, mul_one]
    exact mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg _) hkle l) hT (norm_nonneg _) (by positivity)
  calc ∑ k ∈ Finset.range (M + 1), _ ≤ ∑ k ∈ Finset.range (M + 1),
        (M : ℝ) ^ l * (2 * (2 * Real.pi * G) ^ n / (n.factorial : ℝ)) := Finset.sum_le_sum hk
    _ = ((M : ℝ) + 1) * (M : ℝ) ^ l * (2 * (2 * Real.pi * G) ^ n / (n.factorial : ℝ)) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; push_cast; ring

/-- **(4.40) → (4.42)**: the saddle phase `f_k(y_k)` is replaced by its degree-`S` polynomial; the tail
`g(k) = f_k(y_k) − Σ_{s≤S} d_s k^s` is eliminated by `expSum_perturb`. -/
theorem expSum_saddle_truncate (M l n S : ℕ) (a b c a2 α α1 G : ℝ) (hS : 2 ≤ S) (hc : c ≠ 0)
    (ha : a2 ≠ 0)
    (ht : ∀ k ∈ Finset.range (M + 1), |24 * c * a2 * (α * k - α1)| < 1)
    (hG : ∀ k ∈ Finset.range (M + 1),
      (864 * c ^ 2 * |a2| ^ 3)⁻¹ * ((3 / 2) * |24 * c * a2 * (α * k - α1)| ^ (S + 1) /
        (1 - |24 * c * a2 * (α * k - α1)|)) ≤ G)
    (hn : 2 * (2 * Real.pi * G) ≤ (n : ℝ) + 1) :
    ‖∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I *
          ((a * k + b * k ^ 2 + saddleF c a2 (α * k - α1) (saddleY c a2 (α * k - α1)) : ℝ) : ℂ)) -
      ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
        ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l *
          ((saddleF c a2 (α * k - α1) (saddleY c a2 (α * k - α1)) -
            (saddlePoly c a2 α α1 S).eval (k : ℝ) : ℝ) : ℂ) ^ m *
          Complex.exp (2 * Real.pi * Complex.I *
            ((a * k + b * k ^ 2 + (saddlePoly c a2 α α1 S).eval (k : ℝ) : ℝ) : ℂ))‖ ≤
      ((M : ℝ) + 1) * (M : ℝ) ^ l * (2 * (2 * Real.pi * G) ^ n / (n.factorial : ℝ)) := by
  have h := expSum_perturb M l n
    (fun k => a * k + b * k ^ 2 + (saddlePoly c a2 α α1 S).eval (k : ℝ))
    (fun k => saddleF c a2 (α * k - α1) (saddleY c a2 (α * k - α1)) -
      (saddlePoly c a2 α α1 S).eval (k : ℝ)) G
    (fun k hk => (saddleF_poly_approx c a2 α α1 k S hS hc ha (ht k hk)).trans (hG k hk)) hn
  simpa [add_sub_cancel] using h

theorem expPolySum_unfold (M l S : ℕ) (β : ℕ → ℝ) (hM : M ≠ 0) :
    ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l *
        Complex.exp (2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ))) =
      (M : ℂ) ^ l * expPolySum M l S β := by
  unfold expPolySum
  have : (M : ℂ) ^ l ≠ 0 := pow_ne_zero _ (by exact_mod_cast hM)
  field_simp

/-- **Polynomial weights reduce to `expPolySum`** (Hiary (4.42)): a polynomial factor `Q(k)` in the
summand becomes the combination `Σ_j q_j M^{l+j} expPolySum M (l+j) S β`. -/
theorem expSum_polyweight (M l S : ℕ) (β : ℕ → ℝ) (Q : Polynomial ℝ) (hM : M ≠ 0) :
    ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((Q.eval (k : ℝ) : ℝ) : ℂ) *
        Complex.exp (2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ))) =
      ∑ j ∈ Finset.range (Q.natDegree + 1), ((Q.coeff j : ℝ) : ℂ) * ((M : ℂ) ^ (l + j) *
        expPolySum M (l + j) S β) := by
  have hQ : ∀ k : ℝ, Q.eval k = ∑ j ∈ Finset.range (Q.natDegree + 1), Q.coeff j * k ^ j := fun k =>
    Polynomial.eval_eq_sum_range k
  have h1 : ∀ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((Q.eval (k : ℝ) : ℝ) : ℂ) *
        Complex.exp (2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ))) =
      ∑ j ∈ Finset.range (Q.natDegree + 1), ((Q.coeff j : ℝ) : ℂ) * ((k : ℂ) ^ (l + j) *
        Complex.exp (2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ)))) := by
    intro k _
    rw [hQ]; push_cast
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [Finset.sum_congr rfl h1, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.mul_sum, expPolySum_unfold M (l + j) S β hM]

/-- `e(x) − e(y)` is at most `2π |x − y|`. -/
theorem norm_e_sub_e (x y : ℝ) :
    ‖Complex.exp (2 * Real.pi * Complex.I * (x : ℂ)) - Complex.exp (2 * Real.pi * Complex.I * (y : ℂ))‖ ≤
      2 * Real.pi * |x - y| := by
  have h := Real.norm_exp_I_mul_ofReal_sub_one_le (x := 2 * Real.pi * (x - y))
  have e : Complex.exp (2 * Real.pi * Complex.I * (x : ℂ)) - Complex.exp (2 * Real.pi * Complex.I * (y : ℂ)) =
      Complex.exp (2 * Real.pi * Complex.I * (y : ℂ)) *
        (Complex.exp (Complex.I * ((2 * Real.pi * (x - y) : ℝ) : ℂ)) - 1) := by
    rw [mul_sub, ← Complex.exp_add, mul_one]
    congr 2; push_cast; ring
  have hy : ‖Complex.exp (2 * Real.pi * Complex.I * (y : ℂ))‖ = 1 := by
    rw [show (2 * Real.pi * Complex.I * (y : ℂ)) = ((2 * Real.pi * y : ℝ) : ℂ) * Complex.I by
      push_cast; ring]
    exact Complex.norm_exp_ofReal_mul_I _
  rw [e, norm_mul, hy, one_mul]
  refine h.trans ?_
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos (by positivity : (0:ℝ) < 2 * Real.pi)]

/-- Replacing the phase `f` by `p` with `|f − p| ≤ ε` on `0 ≤ k ≤ M` costs `(M+1) M^l 2π ε`. -/
theorem expSum_phase_replace (M l : ℕ) (P f p : ℕ → ℝ) (ε : ℝ)
    (h : ∀ k ∈ Finset.range (M + 1), |f k - p k| ≤ ε) :
    ‖∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * ((P k + f k : ℝ) : ℂ)) -
      ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * ((P k + p k : ℝ) : ℂ))‖ ≤
      ((M : ℝ) + 1) * (M : ℝ) ^ l * (2 * Real.pi * ε) := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have hk : ∀ k ∈ Finset.range (M + 1), ‖(k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * ((P k + f k : ℝ) : ℂ)) -
      (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * ((P k + p k : ℝ) : ℂ))‖ ≤
      (M : ℝ) ^ l * (2 * Real.pi * ε) := by
    intro k hk
    have hkle : (k : ℝ) ≤ M := by exact_mod_cast Nat.lt_succ_iff.1 (Finset.mem_range.1 hk)
    rw [← mul_sub, norm_mul, norm_pow, Complex.norm_natCast]
    refine mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg _) hkle l) ?_ (norm_nonneg _) (by positivity)
    refine (norm_e_sub_e _ _).trans ?_
    have : |P k + f k - (P k + p k)| ≤ ε := by rw [add_sub_add_left_eq_sub]; exact h k hk
    nlinarith [Real.pi_pos]
  calc _ ≤ ∑ k ∈ Finset.range (M + 1), (M : ℝ) ^ l * (2 * Real.pi * ε) := Finset.sum_le_sum hk
    _ = _ := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; push_cast; ring

theorem phasePoly_eval (S : ℕ) (β : ℕ → ℝ) (x : ℝ) :
    (phasePoly S β).eval x = ∑ s ∈ Finset.Icc 1 S, β s * x ^ s := by
  unfold phasePoly
  simp [Polynomial.eval_finsetSum]

/-- **Assembly of (4.42)**: an exponential sum whose phase is, up to `ε_r`, a constant plus a
degree-`S` table phase `A = phasePoly S β` plus a small polynomial `G'` (`|G'| ≤ G`) equals
`e(c₀) Σ_{m<n} (2πi)^m/m! Σ_j (G'^m)_j M^{l+j} expPolySum M (l+j) S β` with explicit error. -/
theorem expSum_assemble (M l n S : ℕ) (β : ℕ → ℝ) (c0 : ℝ) (G' : Polynomial ℝ) (f : ℕ → ℝ)
    (εr G : ℝ) (hM : M ≠ 0)
    (hf : ∀ k ∈ Finset.range (M + 1), |f k - (c0 + (phasePoly S β).eval (k : ℝ) + G'.eval (k : ℝ))| ≤ εr)
    (hG : ∀ k ∈ Finset.range (M + 1), |G'.eval (k : ℝ)| ≤ G)
    (hn : 2 * (2 * Real.pi * G) ≤ (n : ℝ) + 1) :
    ‖∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ)) -
      Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) *
        ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
          ∑ j ∈ Finset.range ((G' ^ m).natDegree + 1), (((G' ^ m).coeff j : ℝ) : ℂ) *
            ((M : ℂ) ^ (l + j) * expPolySum M (l + j) S β)‖ ≤
      ((M : ℝ) + 1) * (M : ℝ) ^ l *
        (2 * Real.pi * εr + 2 * (2 * Real.pi * G) ^ n / (n.factorial : ℝ)) := by
  set A := fun k : ℕ => (phasePoly S β).eval (k : ℝ) with hA
  have h1 := expSum_phase_replace M l (fun _ => 0) f (fun k => c0 + A k + G'.eval (k : ℝ)) εr
    (by simpa using hf)
  have h2 := expSum_perturb M l n (fun k => A k) (fun k => G'.eval (k : ℝ)) G hG hn
  have hphase : ∀ k : ℕ, Complex.exp (2 * Real.pi * Complex.I * ((0 + (c0 + A k + G'.eval (k : ℝ)) : ℝ) : ℂ)) =
      Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) *
        Complex.exp (2 * Real.pi * Complex.I * ((A k + G'.eval (k : ℝ) : ℝ) : ℂ)) := by
    intro k; rw [← Complex.exp_add]; congr 1; push_cast; ring
  simp only [hphase] at h1
  have hsum : ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l *
      (Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) *
        Complex.exp (2 * Real.pi * Complex.I * ((A k + G'.eval (k : ℝ) : ℝ) : ℂ))) =
      Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) * ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l *
        Complex.exp (2 * Real.pi * Complex.I * ((A k + G'.eval (k : ℝ) : ℝ) : ℂ)) := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [hsum] at h1
  simp only [zero_add] at h1
  have hpw : ∀ m : ℕ, ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((G'.eval (k : ℝ) : ℝ) : ℂ) ^ m *
        Complex.exp (2 * Real.pi * Complex.I * ((A k : ℝ) : ℂ)) =
      ∑ j ∈ Finset.range ((G' ^ m).natDegree + 1), (((G' ^ m).coeff j : ℝ) : ℂ) *
        ((M : ℂ) ^ (l + j) * expPolySum M (l + j) S β) := by
    intro m
    rw [← expSum_polyweight M l S β (G' ^ m) hM]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval_pow, hA]
    simp only [phasePoly_eval]
    push_cast; ring
  simp only [hpw] at h2
  -- combine: ‖Σe(f) − e(c0)·T‖ ≤ ‖Σe(f) − e(c0)Σe(A+G')‖ + ‖e(c0)‖·‖Σe(A+G') − T‖
  set Sf := ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ))
  set Sm := ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l *
        Complex.exp (2 * Real.pi * Complex.I * ((A k + G'.eval (k : ℝ) : ℝ) : ℂ))
  set T := ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
          ∑ j ∈ Finset.range ((G' ^ m).natDegree + 1), (((G' ^ m).coeff j : ℝ) : ℂ) *
            ((M : ℂ) ^ (l + j) * expPolySum M (l + j) S β)
  have hc0 : ‖Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ))‖ = 1 := by
    rw [show (2 * Real.pi * Complex.I * (c0 : ℂ)) = ((2 * Real.pi * c0 : ℝ) : ℂ) * Complex.I by
      push_cast; ring]
    exact Complex.norm_exp_ofReal_mul_I _
  have e : Sf - Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) * T =
      (Sf - Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) * Sm) +
        Complex.exp (2 * Real.pi * Complex.I * (c0 : ℂ)) * (Sm - T) := by ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, hc0, one_mul]
  nlinarith [h1, h2]

end ThreeTen
end DirichletDivisor

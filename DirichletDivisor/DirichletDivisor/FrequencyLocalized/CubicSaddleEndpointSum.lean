module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleMomentSum
public import Mathlib.Analysis.SpecialFunctions.Exponential

@[expose] public section

set_option linter.style.whitespace false

/-!
# Weighted coefficient sum of the endpoint polynomial (Hiary Lemma 5.5; hF)

`CoeffDom q r` says the complex polynomial `q` is coefficientwise dominated in norm by
the real polynomial `r`.  Domination is preserved by `+`, `-`, `*`, powers and finite
sums, which gives a closed bound on `∑ ‖coeff p‖ (p+1)!` for `endPolyP`.
-/

open Complex Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Coefficientwise norm domination. -/
def CoeffDom (q : ℂ[X]) (r : ℝ[X]) : Prop := ∀ p : ℕ, ‖q.coeff p‖ ≤ r.coeff p

theorem coeffDom_add {q q' : ℂ[X]} {r r' : ℝ[X]} (h : CoeffDom q r) (h' : CoeffDom q' r') :
    CoeffDom (q + q') (r + r') := by
  intro p
  rw [Polynomial.coeff_add, Polynomial.coeff_add]
  exact le_trans (norm_add_le _ _) (add_le_add (h p) (h' p))

theorem coeffDom_sub {q q' : ℂ[X]} {r r' : ℝ[X]} (h : CoeffDom q r) (h' : CoeffDom q' r') :
    CoeffDom (q - q') (r + r') := by
  intro p
  rw [Polynomial.coeff_sub, Polynomial.coeff_add]
  exact le_trans (norm_sub_le _ _) (add_le_add (h p) (h' p))

theorem coeffDom_C (a : ℂ) : CoeffDom (Polynomial.C a) (Polynomial.C ‖a‖) := by
  intro p
  rw [Polynomial.coeff_C, Polynomial.coeff_C]
  split_ifs <;> simp

theorem coeffDom_X : CoeffDom (Polynomial.X : ℂ[X]) (Polynomial.X : ℝ[X]) := by
  intro p
  rw [Polynomial.coeff_X, Polynomial.coeff_X]
  split_ifs <;> simp

theorem coeffDom_mul {q q' : ℂ[X]} {r r' : ℝ[X]} (h : CoeffDom q r) (h' : CoeffDom q' r') :
    CoeffDom (q * q') (r * r') := by
  intro p
  rw [Polynomial.coeff_mul, Polynomial.coeff_mul]
  refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum ?_)
  intro x _
  rw [norm_mul]
  exact mul_le_mul (h x.1) (h' x.2) (norm_nonneg _) (le_trans (norm_nonneg _) (h x.1))

theorem coeffDom_one : CoeffDom (1 : ℂ[X]) (1 : ℝ[X]) := by
  have h := coeffDom_C (1 : ℂ)
  simpa using h

theorem coeffDom_pow {q : ℂ[X]} {r : ℝ[X]} (h : CoeffDom q r) (k : ℕ) :
    CoeffDom (q ^ k) (r ^ k) := by
  induction k with
  | zero => simpa using coeffDom_one
  | succ k ih =>
    rw [pow_succ, pow_succ]
    exact coeffDom_mul ih h

theorem coeffDom_sum_range (f : ℕ → ℂ[X]) (g : ℕ → ℝ[X]) (h : ∀ m, CoeffDom (f m) (g m))
    (n : ℕ) : CoeffDom (∑ m ∈ Finset.range n, f m) (∑ m ∈ Finset.range n, g m) := by
  induction n with
  | zero =>
    intro p
    simp
  | succ k ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ]
    exact coeffDom_add ih (h k)

theorem coeffDom_nonneg {q : ℂ[X]} {r : ℝ[X]} (h : CoeffDom q r) (p : ℕ) : 0 ≤ r.coeff p :=
  le_trans (norm_nonneg _) (h p)

/-- Real majorant of `endKappaP`. -/
noncomputable def endKappaMaj (c β K : ℝ) : ℝ[X] :=
  Polynomial.C ‖(2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ)))‖ *
      Polynomial.X ^ 2 +
    Polynomial.C ‖(2 * (Real.pi : ℂ) * (c : ℂ))‖ * Polynomial.X ^ 3

/-- Real majorant of `endPolyP`. -/
noncomputable def endPolyMaj (i : ℕ) (c β K : ℝ) (n : ℕ) : ℝ[X] :=
  (Polynomial.C ‖(K : ℂ)‖ + Polynomial.C ‖Complex.I‖ * Polynomial.X) ^ i *
    ∑ m ∈ Finset.range n, (endKappaMaj c β K) ^ m * Polynomial.C ‖((m.factorial : ℂ)⁻¹)‖

theorem endKappaP_dom (c β K : ℝ) : CoeffDom (endKappaP c β K) (endKappaMaj c β K) := by
  unfold endKappaP endKappaMaj
  exact coeffDom_sub (coeffDom_mul (coeffDom_C _) (coeffDom_pow coeffDom_X 2))
    (coeffDom_mul (coeffDom_C _) (coeffDom_pow coeffDom_X 3))

theorem endPolyP_dom (i : ℕ) (c β K : ℝ) (n : ℕ) :
    CoeffDom (endPolyP i c β K n) (endPolyMaj i c β K n) := by
  unfold endPolyP endPolyMaj
  refine coeffDom_mul (coeffDom_pow ?_ i) ?_
  · exact coeffDom_sub (coeffDom_C _) (coeffDom_mul (coeffDom_C _) coeffDom_X)
  · exact coeffDom_sum_range _ _
      (fun m => coeffDom_mul (coeffDom_pow (endKappaP_dom c β K) m) (coeffDom_C _)) n

theorem endPolyP_natDegree_le (i : ℕ) (c β K : ℝ) (n : ℕ) :
    (endPolyP i c β K n).natDegree ≤ i + 3 * n := by
  unfold endPolyP
  have h1 : (Polynomial.C (K : ℂ) - Polynomial.C Complex.I * Polynomial.X).natDegree ≤ 1 := by
    compute_degree
  have h2 : (endKappaP c β K).natDegree ≤ 3 := by
    unfold endKappaP
    compute_degree
  have h3 : ((Polynomial.C (K : ℂ) - Polynomial.C Complex.I * Polynomial.X) ^ i).natDegree
      ≤ i := by
    calc _ ≤ i * (Polynomial.C (K : ℂ) - Polynomial.C Complex.I * Polynomial.X).natDegree :=
          Polynomial.natDegree_pow_le
      _ ≤ i * 1 := Nat.mul_le_mul_left i h1
      _ = i := mul_one i
  have h4 : (∑ m ∈ Finset.range n, (endKappaP c β K) ^ m *
      Polynomial.C ((m.factorial : ℂ)⁻¹)).natDegree ≤ 3 * n := by
    apply Polynomial.natDegree_sum_le_of_forall_le
    intro m hm
    have hm' : m < n := Finset.mem_range.mp hm
    have hmul := Polynomial.natDegree_mul_le (p := (endKappaP c β K) ^ m)
      (q := Polynomial.C ((m.factorial : ℂ)⁻¹))
    have hpow : ((endKappaP c β K) ^ m).natDegree ≤ m * 3 :=
      le_trans Polynomial.natDegree_pow_le (Nat.mul_le_mul_left m h2)
    rw [Polynomial.natDegree_C] at hmul
    omega
  have hmul := Polynomial.natDegree_mul_le
    (p := (Polynomial.C (K : ℂ) - Polynomial.C Complex.I * Polynomial.X) ^ i)
    (q := ∑ m ∈ Finset.range n, (endKappaP c β K) ^ m *
      Polynomial.C ((m.factorial : ℂ)⁻¹))
  omega

theorem endPolyMaj_eval_one (i : ℕ) (c β K : ℝ) (n : ℕ) :
    (endPolyMaj i c β K n).eval 1 =
      (‖(K : ℂ)‖ + ‖Complex.I‖) ^ i *
        ∑ m ∈ Finset.range n,
          (‖(2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ)))‖ +
            ‖(2 * (Real.pi : ℂ) * (c : ℂ))‖) ^ m * ‖((m.factorial : ℂ)⁻¹)‖ := by
  unfold endPolyMaj endKappaMaj
  simp only [Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_pow, Polynomial.eval_C,
    Polynomial.eval_X, Polynomial.eval_finsetSum, one_pow, mul_one]

theorem endPolyP_weighted_sum_le (i : ℕ) (c β K : ℝ) (n : ℕ) :
    ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ) ≤
      (((i + 3 * n + 1).factorial : ℕ) : ℝ) *
        ((‖(K : ℂ)‖ + ‖Complex.I‖) ^ i *
          ∑ m ∈ Finset.range n,
            (‖(2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ)))‖ +
              ‖(2 * (Real.pi : ℂ) * (c : ℂ))‖) ^ m * ‖((m.factorial : ℂ)⁻¹)‖) := by
  have hdom := endPolyP_dom i c β K n
  have hdeg := endPolyP_natDegree_le i c β K n
  set D := (endPolyP i c β K n).natDegree with hD
  set R := endPolyMaj i c β K n with hR
  have hstep1 : ∑ p ∈ Finset.range (D + 1),
        ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ) ≤
      ∑ p ∈ Finset.range (D + 1), R.coeff p * (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
    apply Finset.sum_le_sum
    intro p hp
    have hp' : p ≤ D := Nat.lt_succ_iff.mp (Finset.mem_range.mp hp)
    have hfac : (((p + 1).factorial : ℕ) : ℝ) ≤ (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
      exact_mod_cast Nat.factorial_le (by omega)
    exact mul_le_mul (hdom p) hfac (Nat.cast_nonneg _) (coeffDom_nonneg hdom p)
  have hstep2 : ∑ p ∈ Finset.range (D + 1), R.coeff p ≤ R.eval 1 := by
    have hlt : R.natDegree < max (D + 1) (R.natDegree + 1) :=
      lt_of_lt_of_le (Nat.lt_succ_self _) (le_max_right _ _)
    rw [Polynomial.eval_eq_sum_range' hlt]
    simp only [one_pow, mul_one]
    exact Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.range_subset_range.mpr (le_max_left _ _))
      (fun p _ _ => coeffDom_nonneg hdom p)
  have hF0 : (0 : ℝ) ≤ (((i + 3 * n + 1).factorial : ℕ) : ℝ) := Nat.cast_nonneg _
  have hev := endPolyMaj_eval_one i c β K n
  calc ∑ p ∈ Finset.range (D + 1),
        ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)
      ≤ ∑ p ∈ Finset.range (D + 1), R.coeff p * (((i + 3 * n + 1).factorial : ℕ) : ℝ) := hstep1
    _ = (∑ p ∈ Finset.range (D + 1), R.coeff p) * (((i + 3 * n + 1).factorial : ℕ) : ℝ) :=
        (Finset.sum_mul _ _ _).symm
    _ ≤ R.eval 1 * (((i + 3 * n + 1).factorial : ℕ) : ℝ) :=
        mul_le_mul_of_nonneg_right hstep2 hF0
    _ = (((i + 3 * n + 1).factorial : ℕ) : ℝ) * R.eval 1 := mul_comm _ _
    _ = _ := by rw [hev]

theorem norm_endA (c β K : ℝ) :
    ‖(2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ)))‖ =
      2 * Real.pi * |β - 3 * c * K| := by
  have h : (2 * (Real.pi : ℂ) * Complex.I * ((β : ℂ) - 3 * (c : ℂ) * (K : ℂ))) =
      ((2 * Real.pi * (β - 3 * c * K) : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [h, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]

theorem norm_endB (c : ℝ) : ‖(2 * (Real.pi : ℂ) * (c : ℂ))‖ = 2 * Real.pi * |c| := by
  have h : (2 * (Real.pi : ℂ) * (c : ℂ)) = ((2 * Real.pi * c : ℝ) : ℂ) := by
    push_cast
    ring
  rw [h, Complex.norm_real, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]

/-- Closed bound for the endpoint weighted coefficient sum. -/
theorem endPolyP_weighted_sum_closed (i : ℕ) (c β K : ℝ) (n : ℕ) (hK : 0 ≤ K) :
    ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ) ≤
      (((i + 3 * n + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) := by
  refine le_trans (endPolyP_weighted_sum_le i c β K n) ?_
  rw [norm_endA, norm_endB, Complex.norm_I, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hK]
  have hA : 0 ≤ 2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c| := by positivity
  have hsum : ∑ m ∈ Finset.range n,
      (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|) ^ m * ‖((m.factorial : ℂ)⁻¹)‖ ≤
        Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|) := by
    have h := Real.sum_le_exp_of_nonneg hA n
    refine le_trans (le_of_eq ?_) h
    refine Finset.sum_congr rfl (fun m _ => ?_)
    rw [norm_inv, Complex.norm_natCast, div_eq_mul_inv]
  have hF0 : (0 : ℝ) ≤ (((i + 3 * n + 1).factorial : ℕ) : ℝ) := Nat.cast_nonneg _
  have hK1 : 0 ≤ (K + 1) ^ i := by positivity
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsum hK1) hF0

/-- The `hF` condition of `saddleTotalErr_le_closed` follows from a closed-form one. -/
theorem saddle_hF_of_closed (i : ℕ) (c β K : ℝ) (n : ℕ) (hK : 0 ≤ K) (ε rhs : ℝ)
    (hε : 0 < ε) (h0 : 0 ≤ rhs)
    (hG : Real.log ((((i + 3 * n + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) /
        (ε / 6)) ≤ rhs) :
    Real.log ((∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ rhs := by
  have hS := endPolyP_weighted_sum_closed i c β K n hK
  have hε6 : 0 < ε / 6 := by positivity
  have hS0 : 0 ≤ ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
      ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ) :=
    Finset.sum_nonneg (fun p _ => mul_nonneg (norm_nonneg _) (Nat.cast_nonneg _))
  rcases hS0.eq_or_lt with h | h
  · rw [← h]
    simpa using h0
  · refine le_trans (Real.log_le_log (div_pos h hε6) ?_) hG
    exact div_le_div_of_nonneg_right hS hε6.le

/-- `saddleTotalErr ≤ ε` with every side condition in closed form. -/
theorem saddleTotalErr_le_closed_final (i : ℕ) (c β K R L : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R) (hL : 0 < L)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hT1 : Real.sqrt (L / (Real.pi * β)) ≤ 1)
    (hT'1 : 1 / Real.sqrt (8 * Real.pi * β) ≤ 1)
    (hn : 1 ≤ n) (hnE : 1 ≤ nE)
    (hb : 1 ≤ 2 * (2 * Real.pi * β))
    (hbT : 1 ≤ 2 * (2 * Real.pi * β) * Real.sqrt (L / (Real.pi * β)))
    (hpbK : 1 ≤ Real.pi * β * K)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ L)
    (hB : 24 ≤ ε * 2 ^ n)
    (hC : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ 2 * L)
    (hD : Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)))
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hG : Real.log ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) /
        (ε / 6)) ≤ endRate c β K * (1 / Real.sqrt (8 * Real.pi * β))) :
    saddleTotalErr i c β K R (Real.sqrt (L / (Real.pi * β)))
      (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hcKle : c * K ≤ β / 3 :=
    le_trans (mul_le_mul_of_nonneg_right (le_abs_self c) hK.le) hcK
  have hpos : 0 ≤ 2 * β - 3 * c * K := by linarith
  have hrate : 0 ≤ endRate c β K := by
    unfold endRate
    exact mul_nonneg (mul_nonneg (by positivity) hK.le) hpos
  have h0 : 0 ≤ endRate c β K * (1 / Real.sqrt (8 * Real.pi * β)) :=
    mul_nonneg hrate (by positivity)
  exact saddleTotalErr_le_closed i c β K R L n nE ε hε hβ hK hR hL hcK hTK hT1 hT'1 hn hnE hb
    hbT hpbK hA hB hC hD hE
    (saddle_hF_of_closed i c β K nE hK.le ε _ hε h0 hG)

end ThreeTen
end DirichletDivisor

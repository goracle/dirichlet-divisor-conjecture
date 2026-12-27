module

public import DirichletDivisor.FrequencyLocalized.MordellKernelBase
public import DirichletDivisor.FrequencyLocalized.MordellKernel
public import DirichletDivisor.FrequencyLocalized.MordellWatson
public import DirichletDivisor.FrequencyLocalized.QuadExpTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact pole / remainder split of the edge Mordell kernel

For `u = -1/2 + s` the integrand of `h(u,σ)` equals `2 N_s(y)` on `y > 0` plus a remainder with
uniform exponential decay: `N_u(y)/cosh(πθy) = 2 N_s(y) - N_s(y) e^{-w}/cosh w`, `w = πθy`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

theorem norm_mordellNum (σ u y : ℝ) :
    ‖mordellNum σ u y‖ = Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * u * (Real.sqrt 2 / 2) * y) := by
  unfold mordellNum
  rw [Complex.norm_exp]
  congr 1
  rw [mordellTheta_eq]
  simp [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, pow_two]
  ring

/-- The singular part: the half-line Gaussian. -/
noncomputable def edgeE (σ s : ℝ) : ℂ := 2 * mordellTheta * ∫ y in Ioi (0 : ℝ), mordellNum σ s y

/-- The remainder integrand. -/
noncomputable def edgeRint (σ s : ℝ) (y : ℝ) : ℂ :=
  mordellNum σ (-1 / 2 + s) y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) -
    (Ioi (0 : ℝ)).indicator (fun y => 2 * mordellNum σ s y) y

noncomputable def edgeR (σ s : ℝ) : ℂ := mordellTheta * ∫ y : ℝ, edgeRint σ s y

theorem mordellNum_edge_shift (σ s y : ℝ) :
    mordellNum σ (-1 / 2 + s) y =
      mordellNum σ s y * Complex.exp ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) := by
  unfold mordellNum
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem cosh_ne (y : ℝ) : Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) ≠ 0 := by
  intro h
  have := norm_cosh_mordell_ge y
  rw [h, norm_zero] at this
  have : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3 := by positivity
  linarith

theorem edgeRint_pos (σ s y : ℝ) (hy : 0 < y) :
    edgeRint σ s y = -(mordellNum σ s y * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) /
      Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) := by
  unfold edgeRint
  rw [Set.indicator_of_mem (Set.mem_Ioi.2 hy), mordellNum_edge_shift]
  have hc := cosh_ne y
  set w : ℂ := (Real.pi : ℂ) * mordellTheta * (y : ℂ)
  have e : Complex.cosh w = (Complex.exp w + Complex.exp (-w)) / 2 := by
    rw [Complex.cosh]
  field_simp
  rw [e]
  ring

theorem norm_edgeRint_le (σ s y : ℝ) (hσ : 0 ≤ σ) (hs : |s| ≤ 1 / 4) :
    ‖edgeRint σ s y‖ ≤ 3 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2)) * |y|) := by
  have h2 : (0 : ℝ) < Real.sqrt 2 / 2 := by positivity
  have hcg := norm_cosh_mordell_ge y
  have hcpos : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3 := by positivity
  rcases lt_or_ge 0 y with hy | hy
  · rw [edgeRint_pos σ s y hy, norm_neg, norm_div, norm_mul, norm_mordellNum, Complex.norm_exp]
    have hre : (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))).re = -(Real.pi * (Real.sqrt 2 / 2) * y) := by
      rw [mordellTheta_eq]; simp [Complex.mul_re]
    rw [hre, abs_of_pos hy] at *
    have hN : Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * s * (Real.sqrt 2 / 2) * y) ≤
        Real.exp (Real.pi * (Real.sqrt 2 / 2) * y / 2) := by
      apply Real.exp_le_exp.2
      have hs' := abs_le.1 hs
      have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
      nlinarith [Real.pi_pos, mul_pos Real.pi_pos h2, mul_pos (mul_pos Real.pi_pos h2) hy]
    set a : ℝ := Real.pi * (Real.sqrt 2 / 2) * y with ha
    have hcg' : Real.exp a / 3 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
      have : Real.pi * y * (Real.sqrt 2 / 2) = a := by rw [ha]; ring
      rwa [this] at hcg
    have hapos : 0 < a := by rw [ha]; positivity
    calc _ ≤ Real.exp (a / 2) * Real.exp (-a) / (Real.exp a / 3) := by
          apply div_le_div₀ (by positivity) (mul_le_mul hN le_rfl (by positivity) (by positivity)) (by positivity) hcg'
      _ = 3 * Real.exp (-(3 * a / 2)) := by
          rw [← Real.exp_add]; field_simp; rw [← Real.exp_add]; congr 1; ring
      _ ≤ 3 * Real.exp (-a) := by
          apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by norm_num)
      _ = _ := by rw [ha]; ring_nf
  · unfold edgeRint
    rw [Set.indicator_of_notMem (by simpa using hy), sub_zero, norm_div, norm_mordellNum]
    have hN : Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * (-1 / 2 + s) * (Real.sqrt 2 / 2) * y) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      have hs' := abs_le.1 hs
      have h1 : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
      have h3 : 0 ≤ (-1 / 2 + s) * y := by nlinarith
      have h4 : 0 ≤ Real.pi * (Real.sqrt 2 / 2) * ((-1 / 2 + s) * y) := by positivity
      nlinarith
    have hab : |y| = -y := abs_of_nonpos hy
    calc _ ≤ 1 / (Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3) :=
          div_le_div₀ zero_le_one hN (by positivity) hcg
      _ = 3 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2)) * |y|) := by
          rw [one_div, inv_div, div_eq_mul_inv, ← Real.exp_neg]; congr 2; ring

theorem mordellInt_edge_split (σ s : ℝ) (hσ : 0 < σ) :
    mordellInt σ (-1 / 2 + s) = edgeE σ s + edgeR σ s := by
  have hf := integrable_mordell_integrand σ (-1 / 2 + s) hσ
  have hN := integrable_mordellNum σ s hσ
  have hind : Integrable ((Ioi (0 : ℝ)).indicator (fun y => 2 * mordellNum σ s y)) :=
    (hN.const_mul 2).indicator measurableSet_Ioi
  have hR : Integrable (edgeRint σ s) := hf.sub hind
  have e1 : (fun y : ℝ => mordellNum σ (-1 / 2 + s) y /
      Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) =
      fun y => edgeRint σ s y + (Ioi (0 : ℝ)).indicator (fun y => 2 * mordellNum σ s y) y := by
    funext y; unfold edgeRint; ring
  unfold mordellInt edgeE edgeR
  rw [e1, integral_add hR hind, integral_indicator measurableSet_Ioi, integral_const_mul]
  ring

theorem integrable_comp_abs_of_Ioi {f : ℝ → ℝ} (hf : IntegrableOn (fun x => f |x|) (Ioi 0)) :
    Integrable (fun x => f |x|) := by
  have int_Iic : IntegrableOn (fun x ↦ f |x|) (Iic 0) := by
    rw [← Measure.map_neg_eq_self (volume : Measure ℝ)]
    let m : MeasurableEmbedding fun x : ℝ => -x := (Homeomorph.neg ℝ).measurableEmbedding
    rw [m.integrableOn_map_iff]
    simp_rw [Function.comp_def, abs_neg, neg_preimage, neg_Iic, neg_zero]
    exact Iff.mpr integrableOn_Ici_iff_integrableOn_Ioi hf
  rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
  exact int_Iic.union hf

theorem integrable_abs_pow_exp (c : ℝ) (hc : 0 < c) (k : ℕ) :
    Integrable (fun y : ℝ => |y| ^ k * Real.exp (-(c * |y|))) := by
  have h1 := integrableOn_real_pow_mul_exp_neg c hc k
  exact integrable_comp_abs_of_Ioi (f := fun y => y ^ k * Real.exp (-(c * y)))
    (h1.congr_fun (fun y hy => by simp [abs_of_pos (Set.mem_Ioi.1 hy)]) measurableSet_Ioi)

theorem integral_abs_pow_exp (c : ℝ) (hc : 0 < c) (k : ℕ) :
    ∫ y : ℝ, |y| ^ k * Real.exp (-(c * |y|)) = 2 * ((k.factorial : ℝ) / c ^ (k + 1)) := by
  rw [integral_comp_abs (f := fun y => y ^ k * Real.exp (-(c * y))), integral_real_pow_mul_exp_neg c hc k]

/-- The `k`-th Taylor coefficient (in `s`) of the remainder `R_σ` at `s0`. -/
noncomputable def edgeRcoef (σ s0 : ℝ) (k : ℕ) : ℂ :=
  mordellTheta * ∫ y : ℝ, ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k / (k.factorial : ℂ)) *
    edgeRint σ s0 y

theorem norm_edgeRcoef_le (σ s0 : ℝ) (k : ℕ) (hσ : 0 ≤ σ) (hs : |s0| ≤ 1 / 4) :
    ‖edgeRcoef σ s0 k‖ ≤ 6 * (2 * Real.pi) ^ k / (Real.pi * (Real.sqrt 2 / 2)) ^ (k + 1) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2) := by positivity
  have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  unfold edgeRcoef
  rw [norm_mul, norm_mordellTheta_one, one_mul]
  have hb : ∀ y : ℝ, ‖((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k / (k.factorial : ℂ)) *
      edgeRint σ s0 y‖ ≤ (3 * (2 * Real.pi) ^ k / (k.factorial : ℝ)) *
        (|y| ^ k * Real.exp (-(Real.pi * (Real.sqrt 2 / 2) * |y|))) := by
    intro y
    rw [norm_mul, norm_div, norm_pow, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one]
    simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    have h1 := norm_edgeRint_le σ s0 y hσ hs
    have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]; simp
    rw [h2]
    have e : (2 * Real.pi * |y|) ^ k / (k.factorial : ℝ) * ‖edgeRint σ s0 y‖ ≤
        (2 * Real.pi * |y|) ^ k / (k.factorial : ℝ) * (3 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2)) * |y|)) :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    refine e.trans (le_of_eq ?_)
    rw [mul_pow]
    have : -(Real.pi * (Real.sqrt 2 / 2)) * |y| = -(Real.pi * (Real.sqrt 2 / 2) * |y|) := by ring
    rw [this]; ring
  have hint := (integrable_abs_pow_exp _ hc k).const_mul (3 * (2 * Real.pi) ^ k / (k.factorial : ℝ))
  have hI := norm_integral_le_of_norm_le hint (Filter.Eventually.of_forall hb)
  refine hI.trans (le_of_eq ?_)
  rw [integral_const_mul, integral_abs_pow_exp _ hc k]
  field_simp
  norm_num

theorem expTail_le_pow_mul (r : ℝ) (hr : 0 ≤ r) (n : ℕ) :
    Real.exp r - ∑ m ∈ Finset.range n, r ^ m / m.factorial ≤ r ^ n / n.factorial * Real.exp r := by
  rw [expTail_eq]
  have hs := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) r).summable
  have hE : Real.exp r = ∑' m : ℕ, r ^ m / m.factorial := by
    have h := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) r
    rw [← Real.exp_eq_exp_ℝ] at h
    exact h.tsum_eq.symm
  rw [hE, ← tsum_mul_left]
  refine Summable.tsum_le_tsum (fun m => ?_) ((summable_nat_add_iff n).2 hs) (hs.mul_left _)
  have h1 : (n.factorial : ℝ) * m.factorial ≤ (m + n).factorial := by
    have := Nat.le_of_dvd (Nat.factorial_pos _) (Nat.factorial_mul_factorial_dvd_factorial_add n m)
    rw [add_comm m n]; exact_mod_cast this
  have hn : (0 : ℝ) < n.factorial := by exact_mod_cast Nat.factorial_pos n
  have hm : (0 : ℝ) < m.factorial := by exact_mod_cast Nat.factorial_pos m
  rw [pow_add, div_mul_div_comm, mul_comm (r ^ m)]
  exact div_le_div_of_nonneg_left (by positivity) (by positivity) h1

theorem edgeRint_shift (σ s0 t y : ℝ) :
    edgeRint σ (s0 + t) y = edgeRint σ s0 y *
      Complex.exp (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ) * (t : ℂ))) := by
  have key : ∀ (u : ℝ), mordellNum σ (u + t) y = mordellNum σ u y *
      Complex.exp (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ) * (t : ℂ))) := by
    intro u
    unfold mordellNum
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  unfold edgeRint
  have e1 : (-1 / 2 + (s0 + t) : ℝ) = (-1 / 2 + s0) + t := by ring
  rw [e1, key]
  have key2 : ∀ y' : ℝ, mordellNum σ (s0 + t) y' = mordellNum σ s0 y' *
      Complex.exp (-(2 * (Real.pi : ℂ) * mordellTheta * (y' : ℂ) * (t : ℂ))) := fun y' => by
    unfold mordellNum
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  by_cases hy : 0 < y
  · rw [Set.indicator_of_mem (Set.mem_Ioi.2 hy), Set.indicator_of_mem (Set.mem_Ioi.2 hy)]
    rw [key2]; ring
  · rw [Set.indicator_of_notMem (by simpa using hy), Set.indicator_of_notMem (by simpa using hy)]
    ring

theorem integrable_edgeRint (σ s : ℝ) (hσ : 0 < σ) : Integrable (edgeRint σ s) := by
  have hf := integrable_mordell_integrand σ (-1 / 2 + s) hσ
  have hN := integrable_mordellNum σ s hσ
  exact hf.sub ((hN.const_mul 2).indicator measurableSet_Ioi)

theorem edgeR_taylor (σ s0 t : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : |s0| ≤ 1 / 4)
    (ht : 2 * Real.pi * |t| < Real.pi * (Real.sqrt 2 / 2)) :
    ‖edgeR σ (s0 + t) - ∑ k ∈ Finset.range n, edgeRcoef σ s0 k * (t : ℂ) ^ k‖ ≤
      6 * (2 * Real.pi * |t|) ^ n / (Real.pi * (Real.sqrt 2 / 2) - 2 * Real.pi * |t|) ^ (n + 1) := by
  set c : ℝ := Real.pi * (Real.sqrt 2 / 2) with hcdef
  set c' : ℝ := c - 2 * Real.pi * |t| with hc'
  have hc : 0 < c := by positivity
  have hc'0 : 0 < c' := by rw [hc']; linarith
  have hR := integrable_edgeRint σ s0 hσ
  set X : ℝ → ℂ := fun y => -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ) * (t : ℂ)) with hX
  have hXn : ∀ y, ‖X y‖ = 2 * Real.pi * |t| * |y| := by
    intro y
    rw [hX]; simp only [norm_neg, norm_mul, norm_mordellTheta_one, mul_one, Complex.norm_real,
      Real.norm_eq_abs]
    rw [abs_of_pos Real.pi_pos]; simp; ring
  have hRb : ∀ y, ‖edgeRint σ s0 y‖ ≤ 3 * Real.exp (-(c * |y|)) := by
    intro y
    have := norm_edgeRint_le σ s0 y hσ.le hs
    rw [hcdef, show -(Real.pi * (Real.sqrt 2 / 2) * |y|) = -(Real.pi * (Real.sqrt 2 / 2)) * |y| by ring]
    exact this
  -- pointwise tail bound
  have hpt : ∀ y, ‖edgeRint σ s0 y * (Complex.exp (X y) - ∑ m ∈ Finset.range n, (X y) ^ m / (m.factorial : ℂ))‖ ≤
      (3 * (2 * Real.pi * |t|) ^ n / (n.factorial : ℝ)) * (|y| ^ n * Real.exp (-(c' * |y|))) := by
    intro y
    rw [norm_mul]
    have h1 := (Complex.norm_exp_sub_sum_le_exp_norm_sub_sum (X y) n).trans
      (expTail_le_pow_mul ‖X y‖ (norm_nonneg _) n)
    rw [hXn y] at h1
    have h2 : ‖edgeRint σ s0 y‖ * ((2 * Real.pi * |t| * |y|) ^ n / n.factorial *
        Real.exp (2 * Real.pi * |t| * |y|)) ≤ 3 * Real.exp (-(c * |y|)) *
        ((2 * Real.pi * |t| * |y|) ^ n / n.factorial * Real.exp (2 * Real.pi * |t| * |y|)) :=
      mul_le_mul_of_nonneg_right (hRb y) (by positivity)
    refine (mul_le_mul_of_nonneg_left h1 (norm_nonneg _)).trans (h2.trans (le_of_eq ?_))
    have : Real.exp (-(c * |y|)) * Real.exp (2 * Real.pi * |t| * |y|) = Real.exp (-(c' * |y|)) := by
      rw [← Real.exp_add]; congr 1; rw [hc']; ring
    rw [mul_pow]
    calc _ = 3 * (2 * Real.pi * |t|) ^ n / n.factorial * |y| ^ n *
          (Real.exp (-(c * |y|)) * Real.exp (2 * Real.pi * |t| * |y|)) := by ring
      _ = _ := by rw [this]; ring
  have hint := (integrable_abs_pow_exp c' hc'0 n).const_mul (3 * (2 * Real.pi * |t|) ^ n / (n.factorial : ℝ))
  -- integrability of the finite sum pieces
  have hk : ∀ k : ℕ, Integrable (fun y : ℝ => (X y) ^ k / (k.factorial : ℂ) * edgeRint σ s0 y) := by
    intro k
    have hb := (integrable_abs_pow_exp c hc k).const_mul (3 * (2 * Real.pi * |t|) ^ k / (k.factorial : ℝ))
    refine hb.mono' ?_ (Filter.Eventually.of_forall (fun y => ?_))
    · exact ((Continuous.aestronglyMeasurable (by fun_prop))).mul hR.aestronglyMeasurable
    · rw [norm_mul, norm_div, norm_pow, hXn y, Complex.norm_natCast]
      have := hRb y
      calc _ ≤ (2 * Real.pi * |t| * |y|) ^ k / k.factorial * (3 * Real.exp (-(c * |y|))) := by
            gcongr
        _ = _ := by rw [mul_pow]; ring
  have hshift : edgeR σ (s0 + t) = mordellTheta * ∫ y : ℝ, edgeRint σ s0 y * Complex.exp (X y) := by
    unfold edgeR; congr 1
    exact integral_congr_ae (Filter.Eventually.of_forall (fun y => edgeRint_shift σ s0 t y))
  have hI2 : Integrable (fun y : ℝ => edgeRint σ s0 y * Complex.exp (X y)) := by
    have := integrable_edgeRint σ (s0 + t) hσ
    exact this.congr (Filter.Eventually.of_forall (fun y => edgeRint_shift σ s0 t y))
  have hkc : ∀ k : ℕ, edgeRcoef σ s0 k * (t : ℂ) ^ k =
      mordellTheta * ∫ y : ℝ, (X y) ^ k / (k.factorial : ℂ) * edgeRint σ s0 y := by
    intro k
    unfold edgeRcoef
    calc _ = mordellTheta * ((∫ y : ℝ, ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
          (k.factorial : ℂ)) * edgeRint σ s0 y) * (t : ℂ) ^ k) := by ring
      _ = mordellTheta * ∫ y : ℝ, ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
          (k.factorial : ℂ)) * edgeRint σ s0 y * (t : ℂ) ^ k := by rw [integral_mul_const]
      _ = _ := by
          congr 1
          refine integral_congr_ae (Filter.Eventually.of_forall (fun y => ?_))
          have : X y = (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * (t : ℂ) := by
            rw [hX]; ring
          simp only [this, mul_pow]; ring
  have hsum : ∑ k ∈ Finset.range n, edgeRcoef σ s0 k * (t : ℂ) ^ k =
      mordellTheta * ∫ y : ℝ, ∑ k ∈ Finset.range n, (X y) ^ k / (k.factorial : ℂ) * edgeRint σ s0 y := by
    rw [MeasureTheory.integral_finsetSum _ (fun k _ => hk k), Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => hkc k)
  have hdiff : edgeR σ (s0 + t) - ∑ k ∈ Finset.range n, edgeRcoef σ s0 k * (t : ℂ) ^ k =
      mordellTheta * ∫ y : ℝ, edgeRint σ s0 y *
        (Complex.exp (X y) - ∑ m ∈ Finset.range n, (X y) ^ m / (m.factorial : ℂ)) := by
    rw [hshift, hsum, ← mul_sub, ← integral_sub hI2 (MeasureTheory.integrable_finsetSum _ (fun k _ => hk k))]
    congr 2; funext y
    rw [mul_sub, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [hdiff, norm_mul, norm_mordellTheta_one, one_mul]
  refine (norm_integral_le_of_norm_le hint (Filter.Eventually.of_forall hpt)).trans (le_of_eq ?_)
  rw [integral_const_mul, integral_abs_pow_exp c' hc'0 n]
  have hF : (0 : ℝ) < n.factorial := by exact_mod_cast Nat.factorial_pos n
  field_simp
  ring

/-- Taylor coefficients of the singular part `E_σ` at `s0`. -/
noncomputable def edgeEcoef (σ s0 : ℝ) (k : ℕ) : ℂ :=
  2 * mordellTheta * ∫ y in Ioi (0 : ℝ), ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
    (k.factorial : ℂ)) * mordellNum σ s0 y

theorem norm_mordellNum_le_pos (σ s0 y : ℝ) (hσ : 0 ≤ σ) (hs : 0 ≤ s0) (hy : 0 ≤ y) :
    ‖mordellNum σ s0 y‖ ≤ Real.exp (-(Real.pi * Real.sqrt 2 * s0 * y)) := by
  rw [norm_mordellNum]
  apply Real.exp_le_exp.2
  have h1 : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
  have h2 : 2 * Real.pi * s0 * (Real.sqrt 2 / 2) * y = Real.pi * Real.sqrt 2 * s0 * y := by ring
  nlinarith

theorem norm_edgeEcoef_le (σ s0 : ℝ) (k : ℕ) (hσ : 0 ≤ σ) (hs : 0 < s0) :
    ‖edgeEcoef σ s0 k‖ ≤ 2 * (2 * Real.pi) ^ k / (Real.pi * Real.sqrt 2 * s0) ^ (k + 1) := by
  have hc : 0 < Real.pi * Real.sqrt 2 * s0 := by positivity
  have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  unfold edgeEcoef
  rw [norm_mul, norm_mul, norm_mordellTheta_one, mul_one]
  have hb : ∀ y ∈ Ioi (0 : ℝ), ‖((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
      (k.factorial : ℂ)) * mordellNum σ s0 y‖ ≤ ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-((Real.pi * Real.sqrt 2 * s0) * y))) := by
    intro y hy
    have hy0 : 0 < y := hy
    rw [norm_mul, norm_div, norm_pow, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one]
    simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]; simp
    have := norm_mordellNum_le_pos σ s0 y hσ hs.le hy0.le
    rw [h2, abs_of_pos hy0]
    calc (2 * Real.pi * y) ^ k / (k.factorial : ℝ) * ‖mordellNum σ s0 y‖
        ≤ (2 * Real.pi * y) ^ k / (k.factorial : ℝ) * Real.exp (-(Real.pi * Real.sqrt 2 * s0 * y)) :=
          mul_le_mul_of_nonneg_left this (by positivity)
      _ = _ := by rw [mul_pow]; ring
  have hint : IntegrableOn (fun y : ℝ => ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
      (y ^ k * Real.exp (-((Real.pi * Real.sqrt 2 * s0) * y)))) (Ioi 0) :=
    (integrableOn_real_pow_mul_exp_neg _ hc k).const_mul _
  have hI := norm_integral_le_of_norm_le hint (ae_restrict_of_forall_mem measurableSet_Ioi hb)
  have hv : ∫ y in Ioi (0 : ℝ), ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
      (y ^ k * Real.exp (-((Real.pi * Real.sqrt 2 * s0) * y))) =
      ((2 * Real.pi) ^ k / (k.factorial : ℝ)) * ((k.factorial : ℝ) / (Real.pi * Real.sqrt 2 * s0) ^ (k + 1)) := by
    rw [integral_const_mul, integral_real_pow_mul_exp_neg _ hc k]
  rw [hv] at hI
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  rw [h2]
  refine (mul_le_mul_of_nonneg_left hI (by norm_num)).trans (le_of_eq ?_)
  field_simp

theorem mordellNum_shift_t (σ u t y : ℝ) : mordellNum σ (u + t) y = mordellNum σ u y *
    Complex.exp (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ) * (t : ℂ))) := by
  unfold mordellNum
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem edgeE_taylor (σ s0 t : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : 0 < s0)
    (ht : 2 * Real.pi * |t| < Real.pi * Real.sqrt 2 * s0) :
    ‖edgeE σ (s0 + t) - ∑ k ∈ Finset.range n, edgeEcoef σ s0 k * (t : ℂ) ^ k‖ ≤
      2 * (2 * Real.pi * |t|) ^ n / (Real.pi * Real.sqrt 2 * s0 - 2 * Real.pi * |t|) ^ (n + 1) := by
  set c : ℝ := Real.pi * Real.sqrt 2 * s0 with hcdef
  set c' : ℝ := c - 2 * Real.pi * |t| with hc'
  have hc : 0 < c := by positivity
  have hc'0 : 0 < c' := by rw [hc']; linarith
  have hN : IntegrableOn (mordellNum σ s0) (Ioi 0) := (integrable_mordellNum σ s0 hσ).integrableOn
  set X : ℝ → ℂ := fun y => -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ) * (t : ℂ)) with hX
  have hXn : ∀ y, ‖X y‖ = 2 * Real.pi * |t| * |y| := by
    intro y
    rw [hX]; simp only [norm_neg, norm_mul, norm_mordellTheta_one, mul_one, Complex.norm_real,
      Real.norm_eq_abs]
    rw [abs_of_pos Real.pi_pos]; simp; ring
  have hNb : ∀ y ∈ Ioi (0 : ℝ), ‖mordellNum σ s0 y‖ ≤ Real.exp (-(c * y)) := fun y hy =>
    norm_mordellNum_le_pos σ s0 y hσ.le hs.le (le_of_lt hy)
  have hpt : ∀ y ∈ Ioi (0 : ℝ), ‖mordellNum σ s0 y * (Complex.exp (X y) -
      ∑ m ∈ Finset.range n, (X y) ^ m / (m.factorial : ℂ))‖ ≤
      ((2 * Real.pi * |t|) ^ n / (n.factorial : ℝ)) * (y ^ n * Real.exp (-(c' * y))) := by
    intro y hy
    have hy0 : 0 < y := hy
    rw [norm_mul]
    have h1 := (Complex.norm_exp_sub_sum_le_exp_norm_sub_sum (X y) n).trans
      (expTail_le_pow_mul ‖X y‖ (norm_nonneg _) n)
    rw [hXn y, abs_of_pos hy0] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (norm_nonneg (mordellNum σ s0 y))
    refine h2.trans ?_
    have h3 : ‖mordellNum σ s0 y‖ * ((2 * Real.pi * |t| * y) ^ n / n.factorial *
        Real.exp (2 * Real.pi * |t| * y)) ≤ Real.exp (-(c * y)) *
        ((2 * Real.pi * |t| * y) ^ n / n.factorial * Real.exp (2 * Real.pi * |t| * y)) :=
      mul_le_mul_of_nonneg_right (hNb y hy) (by positivity)
    refine h3.trans (le_of_eq ?_)
    have : Real.exp (-(c * y)) * Real.exp (2 * Real.pi * |t| * y) = Real.exp (-(c' * y)) := by
      rw [← Real.exp_add]; congr 1; rw [hc']; ring
    rw [mul_pow]
    calc _ = (2 * Real.pi * |t|) ^ n / n.factorial * y ^ n *
          (Real.exp (-(c * y)) * Real.exp (2 * Real.pi * |t| * y)) := by ring
      _ = _ := by rw [this]; ring
  have hint : IntegrableOn (fun y : ℝ => ((2 * Real.pi * |t|) ^ n / (n.factorial : ℝ)) *
      (y ^ n * Real.exp (-(c' * y)))) (Ioi 0) :=
    (integrableOn_real_pow_mul_exp_neg c' hc'0 n).const_mul _
  have hk : ∀ k : ℕ, IntegrableOn (fun y : ℝ => (X y) ^ k / (k.factorial : ℂ) * mordellNum σ s0 y) (Ioi 0) := by
    intro k
    have hb := (integrableOn_real_pow_mul_exp_neg c hc k).const_mul ((2 * Real.pi * |t|) ^ k / (k.factorial : ℝ))
    refine hb.mono' ?_ ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_)))
    · exact ((Continuous.aestronglyMeasurable (by fun_prop))).mul hN.aestronglyMeasurable
    · rw [norm_mul, norm_div, norm_pow, hXn y, Complex.norm_natCast, abs_of_pos (Set.mem_Ioi.1 hy)]
      calc _ ≤ (2 * Real.pi * |t| * y) ^ k / k.factorial * Real.exp (-(c * y)) := by
            have hy0 : 0 < y := hy
            exact mul_le_mul_of_nonneg_left (hNb y hy) (by positivity)
        _ = _ := by rw [mul_pow]; ring
  have hshift : edgeE σ (s0 + t) = 2 * mordellTheta * ∫ y in Ioi (0 : ℝ), mordellNum σ s0 y * Complex.exp (X y) := by
    unfold edgeE; congr 1
    exact setIntegral_congr_fun measurableSet_Ioi (fun y _ => mordellNum_shift_t σ s0 t y)
  have hI2 : IntegrableOn (fun y : ℝ => mordellNum σ s0 y * Complex.exp (X y)) (Ioi 0) := by
    have := (integrable_mordellNum σ (s0 + t) hσ).integrableOn (s := Ioi 0)
    exact this.congr_fun (fun y _ => mordellNum_shift_t σ s0 t y) measurableSet_Ioi
  have hkc : ∀ k : ℕ, edgeEcoef σ s0 k * (t : ℂ) ^ k =
      2 * mordellTheta * ∫ y in Ioi (0 : ℝ), (X y) ^ k / (k.factorial : ℂ) * mordellNum σ s0 y := by
    intro k
    unfold edgeEcoef
    calc _ = 2 * mordellTheta * ((∫ y in Ioi (0 : ℝ), ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
          (k.factorial : ℂ)) * mordellNum σ s0 y) * (t : ℂ) ^ k) := by ring
      _ = 2 * mordellTheta * ∫ y in Ioi (0 : ℝ), ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
          (k.factorial : ℂ)) * mordellNum σ s0 y * (t : ℂ) ^ k := by rw [integral_mul_const]
      _ = _ := by
          congr 1
          refine setIntegral_congr_fun measurableSet_Ioi (fun y _ => ?_)
          have : X y = (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * (t : ℂ) := by
            rw [hX]; ring
          simp only [this, mul_pow]; ring
  have hsum : ∑ k ∈ Finset.range n, edgeEcoef σ s0 k * (t : ℂ) ^ k =
      2 * mordellTheta * ∫ y in Ioi (0 : ℝ), ∑ k ∈ Finset.range n, (X y) ^ k / (k.factorial : ℂ) * mordellNum σ s0 y := by
    rw [MeasureTheory.integral_finsetSum _ (fun k _ => hk k), Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => hkc k)
  have hdiff : edgeE σ (s0 + t) - ∑ k ∈ Finset.range n, edgeEcoef σ s0 k * (t : ℂ) ^ k =
      2 * mordellTheta * ∫ y in Ioi (0 : ℝ), mordellNum σ s0 y *
        (Complex.exp (X y) - ∑ m ∈ Finset.range n, (X y) ^ m / (m.factorial : ℂ)) := by
    rw [hshift, hsum, ← mul_sub, ← integral_sub hI2 (MeasureTheory.integrable_finsetSum _ (fun k _ => hk k))]
    congr 2; funext y
    rw [mul_sub, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [hdiff, norm_mul, norm_mul, norm_mordellTheta_one, mul_one]
  have hI := norm_integral_le_of_norm_le hint (ae_restrict_of_forall_mem measurableSet_Ioi hpt)
  rw [integral_const_mul, integral_real_pow_mul_exp_neg c' hc'0 n] at hI
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  rw [h2]
  refine (mul_le_mul_of_nonneg_left hI (by norm_num)).trans (le_of_eq ?_)
  have hF : (0 : ℝ) < n.factorial := by exact_mod_cast Nat.factorial_pos n
  field_simp

/-- Dyadic (ratio `3/2`) window cover toward the pole: every `s ∈ [a, b]` lies within `1/4`
of its center of some window `c_j = (5/4) a (3/2)^j`, `j ≤ ⌊log_{3/2}(b/a)⌋`. -/
theorem exists_dyadic_window (a b s : ℝ) (ha : 0 < a) (hs : a ≤ s) (hsb : s ≤ b) :
    ∃ j : ℕ, j ≤ ⌊Real.logb (3 / 2) (b / a)⌋₊ ∧
      |s - 5 / 4 * a * (3 / 2) ^ j| ≤ (5 / 4 * a * (3 / 2) ^ j) / 4 := by
  have h32 : (1 : ℝ) < 3 / 2 := by norm_num
  have hsa : 1 ≤ s / a := by rw [le_div_iff₀ ha]; linarith
  set L := Real.logb (3 / 2) (s / a) with hL
  have hL0 : 0 ≤ L := Real.logb_nonneg h32 hsa
  refine ⟨⌊L⌋₊, ?_, ?_⟩
  · apply Nat.floor_le_floor
    exact Real.logb_le_logb_of_le h32 (by positivity) (div_le_div_of_nonneg_right hsb ha.le)
  · have h1 : ((3 / 2 : ℝ)) ^ (⌊L⌋₊ : ℝ) ≤ s / a := by
      calc (3 / 2 : ℝ) ^ (⌊L⌋₊ : ℝ) ≤ (3 / 2 : ℝ) ^ L :=
            Real.rpow_le_rpow_of_exponent_le h32.le (Nat.floor_le hL0)
        _ = s / a := Real.rpow_logb (by norm_num) (by norm_num) (by positivity)
    have h2 : s / a < (3 / 2 : ℝ) ^ ((⌊L⌋₊ : ℝ) + 1) := by
      calc s / a = (3 / 2 : ℝ) ^ L := (Real.rpow_logb (by norm_num) (by norm_num) (by positivity)).symm
        _ < _ := Real.rpow_lt_rpow_of_exponent_lt h32 (Nat.lt_floor_add_one L)
    rw [Real.rpow_natCast] at h1
    rw [Real.rpow_add (by norm_num), Real.rpow_natCast, Real.rpow_one] at h2
    set x : ℝ := (3 / 2 : ℝ) ^ ⌊L⌋₊ with hx
    have hx0 : 0 < x := by positivity
    rw [le_div_iff₀ ha] at h1
    rw [div_lt_iff₀ ha] at h2
    rw [abs_le]
    constructor <;> nlinarith

end ThreeTen
end DirichletDivisor

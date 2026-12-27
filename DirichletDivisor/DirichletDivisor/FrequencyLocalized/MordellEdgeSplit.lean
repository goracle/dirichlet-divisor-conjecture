module

public import DirichletDivisor.FrequencyLocalized.MordellKernelBase
public import DirichletDivisor.FrequencyLocalized.MordellKernel
public import DirichletDivisor.FrequencyLocalized.MordellWatson
public import DirichletDivisor.FrequencyLocalized.QuadExpTaylor
public import DirichletDivisor.FrequencyLocalized.MordellPeelSplit
public import DirichletDivisor.FrequencyLocalized.MordellEdgeExplicit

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

theorem integrableOn_pow_gauss (b : ℝ) (hb : 0 < b) (k : ℕ) :
    IntegrableOn (fun y : ℝ => y ^ k * Real.exp (-(b * y ^ 2))) (Ioi 0) := by
  have := integrableOn_rpow_mul_exp_neg_mul_sq hb (s := (k : ℝ)) (by
    have : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    linarith)
  refine this.congr_fun (fun y _ => ?_) measurableSet_Ioi
  simp only [Real.rpow_natCast]
  rw [neg_mul]

theorem pow_two_le_gauss (b y : ℝ) (hb : 0 < b) (m : ℕ) :
    y ^ (2 * m) * Real.exp (-(b * y ^ 2)) ≤
      (m.factorial : ℝ) * (2 / b) ^ m * Real.exp (-(b / 2 * y ^ 2)) := by
  have hx : 0 ≤ b * y ^ 2 / 2 := by positivity
  have h1 : (b * y ^ 2 / 2) ^ m ≤ m.factorial * Real.exp (b * y ^ 2 / 2) := by
    have := Real.pow_div_factorial_le_exp (b * y ^ 2 / 2) hx m
    rw [div_le_iff₀ (by exact_mod_cast Nat.factorial_pos m)] at this
    linarith
  have e1 : y ^ (2 * m) = (b * y ^ 2 / 2) ^ m * (2 / b) ^ m := by
    rw [← mul_pow, pow_mul]; congr 1; field_simp
  have e2 : Real.exp (-(b * y ^ 2)) = Real.exp (-(b / 2 * y ^ 2)) * Real.exp (-(b * y ^ 2 / 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e3 : Real.exp (b * y ^ 2 / 2) * Real.exp (-(b * y ^ 2 / 2)) = 1 := by
    rw [← Real.exp_add]; simp
  rw [e1, e2]
  calc (b * y ^ 2 / 2) ^ m * (2 / b) ^ m * (Real.exp (-(b / 2 * y ^ 2)) * Real.exp (-(b * y ^ 2 / 2)))
      ≤ (m.factorial * Real.exp (b * y ^ 2 / 2)) * (2 / b) ^ m *
        (Real.exp (-(b / 2 * y ^ 2)) * Real.exp (-(b * y ^ 2 / 2))) := by gcongr
    _ = _ := by
      calc _ = (m.factorial : ℝ) * (2 / b) ^ m * Real.exp (-(b / 2 * y ^ 2)) *
            (Real.exp (b * y ^ 2 / 2) * Real.exp (-(b * y ^ 2 / 2))) := by ring
        _ = _ := by rw [e3]; ring

theorem edgeE0_taylor (σ t : ℝ) (m : ℕ) (hσ : 0 < σ) :
    ‖edgeE σ (0 + t) - ∑ k ∈ Finset.range (2 * m), edgeEcoef σ 0 k * (t : ℂ) ^ k‖ ≤
      2 * ((2 * Real.pi * |t|) ^ (2 * m) / ((2 * m).factorial : ℝ)) * Real.exp (2 * Real.pi * t ^ 2 / σ) *
        ((m.factorial : ℝ) * (4 / (Real.pi * σ)) ^ m) * (1 / Real.sqrt σ) := by
  set n := 2 * m with hn
  have hb : 0 < Real.pi * σ := by positivity
  have hN : IntegrableOn (mordellNum σ 0) (Ioi 0) := (integrable_mordellNum σ 0 hσ).integrableOn
  set X : ℝ → ℂ := fun y => -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ) * (t : ℂ)) with hX
  have hXn : ∀ y, ‖X y‖ = 2 * Real.pi * |t| * |y| := by
    intro y
    rw [hX]; simp only [norm_neg, norm_mul, norm_mordellTheta_one, mul_one, Complex.norm_real,
      Real.norm_eq_abs]
    rw [abs_of_pos Real.pi_pos]; simp; ring
  have hNn : ∀ y : ℝ, ‖mordellNum σ 0 y‖ = Real.exp (-(Real.pi * σ * y ^ 2)) := by
    intro y; rw [norm_mordellNum]; simp
  have hF : (0 : ℝ) < n.factorial := by exact_mod_cast Nat.factorial_pos n
  -- AM-GM
  have hamgm : ∀ y : ℝ, 2 * Real.pi * |t| * y ≤ Real.pi * σ / 2 * y ^ 2 + 2 * Real.pi * t ^ 2 / σ := by
    intro y
    have h0 : Real.pi * σ / 2 * y ^ 2 + 2 * Real.pi * t ^ 2 / σ - 2 * Real.pi * |t| * y =
        Real.pi / (2 * σ) * (σ * y - 2 * |t|) ^ 2 := by
      have : t ^ 2 = |t| ^ 2 := (sq_abs t).symm
      rw [this]; field_simp; ring
    have : 0 ≤ Real.pi / (2 * σ) * (σ * y - 2 * |t|) ^ 2 := by positivity
    linarith
  have hpt : ∀ y ∈ Ioi (0 : ℝ), ‖mordellNum σ 0 y * (Complex.exp (X y) -
      ∑ k ∈ Finset.range n, (X y) ^ k / (k.factorial : ℂ))‖ ≤
      ((2 * Real.pi * |t|) ^ n / (n.factorial : ℝ) * Real.exp (2 * Real.pi * t ^ 2 / σ) *
        ((m.factorial : ℝ) * (4 / (Real.pi * σ)) ^ m)) *
        Real.exp (-(Real.pi * σ / 4 * y ^ 2)) := by
    intro y hy
    have hy0 : 0 < y := hy
    rw [norm_mul, hNn]
    have h1 := (Complex.norm_exp_sub_sum_le_exp_norm_sub_sum (X y) n).trans
      (expTail_le_pow_mul ‖X y‖ (norm_nonneg _) n)
    rw [hXn y, abs_of_pos hy0] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (-(Real.pi * σ * y ^ 2))).le
    refine h2.trans ?_
    have h3 : Real.exp (2 * Real.pi * |t| * y) ≤ Real.exp (Real.pi * σ / 2 * y ^ 2) *
        Real.exp (2 * Real.pi * t ^ 2 / σ) := by
      rw [← Real.exp_add]; exact Real.exp_le_exp.2 (hamgm y)
    have hg := pow_two_le_gauss (Real.pi * σ / 2) y (by positivity) m
    have e1 : Real.exp (-(Real.pi * σ * y ^ 2)) * Real.exp (Real.pi * σ / 2 * y ^ 2) =
        Real.exp (-(Real.pi * σ / 2 * y ^ 2)) := by rw [← Real.exp_add]; congr 1; ring
    have e2 : (2 / (Real.pi * σ / 2)) = 4 / (Real.pi * σ) := by field_simp; norm_num
    rw [e2, show Real.pi * σ / 2 / 2 = Real.pi * σ / 4 by ring] at hg
    have key : Real.exp (-(Real.pi * σ * y ^ 2)) * ((2 * Real.pi * |t| * y) ^ n / n.factorial *
        Real.exp (2 * Real.pi * |t| * y)) ≤
        (2 * Real.pi * |t|) ^ n / n.factorial * Real.exp (2 * Real.pi * t ^ 2 / σ) *
          (y ^ n * Real.exp (-(Real.pi * σ / 2 * y ^ 2))) := by
      have hh : Real.exp (-(Real.pi * σ * y ^ 2)) * ((2 * Real.pi * |t| * y) ^ n / n.factorial *
          Real.exp (2 * Real.pi * |t| * y)) ≤ Real.exp (-(Real.pi * σ * y ^ 2)) *
          ((2 * Real.pi * |t| * y) ^ n / n.factorial *
          (Real.exp (Real.pi * σ / 2 * y ^ 2) * Real.exp (2 * Real.pi * t ^ 2 / σ))) := by
        gcongr
      refine hh.trans (le_of_eq ?_)
      rw [mul_pow]
      calc _ = (2 * Real.pi * |t|) ^ n / n.factorial * Real.exp (2 * Real.pi * t ^ 2 / σ) * y ^ n *
            (Real.exp (-(Real.pi * σ * y ^ 2)) * Real.exp (Real.pi * σ / 2 * y ^ 2)) := by ring
        _ = _ := by rw [e1]; ring
    refine key.trans ?_
    have := mul_le_mul_of_nonneg_left hg (by positivity :
      0 ≤ (2 * Real.pi * |t|) ^ n / (n.factorial : ℝ) * Real.exp (2 * Real.pi * t ^ 2 / σ))
    refine this.trans (le_of_eq ?_)
    ring
  set Cc : ℝ := (2 * Real.pi * |t|) ^ n / (n.factorial : ℝ) * Real.exp (2 * Real.pi * t ^ 2 / σ) *
        ((m.factorial : ℝ) * (4 / (Real.pi * σ)) ^ m) with hCc
  have hint : IntegrableOn (fun y : ℝ => Cc * Real.exp (-(Real.pi * σ / 4 * y ^ 2))) (Ioi 0) := by
    have := integrableOn_pow_gauss (Real.pi * σ / 4) (by positivity) 0
    have h2 := this.const_mul Cc
    simp only [pow_zero, one_mul] at h2
    exact h2
  have hk : ∀ k : ℕ, IntegrableOn (fun y : ℝ => (X y) ^ k / (k.factorial : ℂ) * mordellNum σ 0 y) (Ioi 0) := by
    intro k
    have hb := (integrableOn_pow_gauss (Real.pi * σ) hb k).const_mul ((2 * Real.pi * |t|) ^ k / (k.factorial : ℝ))
    refine hb.mono' ?_ ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_)))
    · exact ((Continuous.aestronglyMeasurable (by fun_prop))).mul hN.aestronglyMeasurable
    · rw [norm_mul, norm_div, norm_pow, hXn y, Complex.norm_natCast, abs_of_pos (Set.mem_Ioi.1 hy), hNn]
      rw [mul_pow]
      refine le_of_eq ?_
      rw [show Real.pi * σ * y ^ 2 = Real.pi * σ * y ^ 2 from rfl]; ring
  have hshift : edgeE σ (0 + t) = 2 * mordellTheta * ∫ y in Ioi (0 : ℝ), mordellNum σ 0 y * Complex.exp (X y) := by
    unfold edgeE; congr 1
    exact setIntegral_congr_fun measurableSet_Ioi (fun y _ => mordellNum_shift_t σ 0 t y)
  have hI2 : IntegrableOn (fun y : ℝ => mordellNum σ 0 y * Complex.exp (X y)) (Ioi 0) := by
    have := (integrable_mordellNum σ (0 + t) hσ).integrableOn (s := Ioi 0)
    exact this.congr_fun (fun y _ => mordellNum_shift_t σ 0 t y) measurableSet_Ioi
  have hkc : ∀ k : ℕ, edgeEcoef σ 0 k * (t : ℂ) ^ k =
      2 * mordellTheta * ∫ y in Ioi (0 : ℝ), (X y) ^ k / (k.factorial : ℂ) * mordellNum σ 0 y := by
    intro k
    unfold edgeEcoef
    calc _ = 2 * mordellTheta * ((∫ y in Ioi (0 : ℝ), ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
          (k.factorial : ℂ)) * mordellNum σ 0 y) * (t : ℂ) ^ k) := by ring
      _ = 2 * mordellTheta * ∫ y in Ioi (0 : ℝ), ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
          (k.factorial : ℂ)) * mordellNum σ 0 y * (t : ℂ) ^ k := by rw [integral_mul_const]
      _ = _ := by
          congr 1
          refine setIntegral_congr_fun measurableSet_Ioi (fun y _ => ?_)
          have : X y = (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * (t : ℂ) := by
            rw [hX]; ring
          simp only [this, mul_pow]; ring
  have hsum : ∑ k ∈ Finset.range n, edgeEcoef σ 0 k * (t : ℂ) ^ k =
      2 * mordellTheta * ∫ y in Ioi (0 : ℝ), ∑ k ∈ Finset.range n, (X y) ^ k / (k.factorial : ℂ) * mordellNum σ 0 y := by
    rw [MeasureTheory.integral_finsetSum _ (fun k _ => hk k), Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => hkc k)
  have hdiff : edgeE σ (0 + t) - ∑ k ∈ Finset.range n, edgeEcoef σ 0 k * (t : ℂ) ^ k =
      2 * mordellTheta * ∫ y in Ioi (0 : ℝ), mordellNum σ 0 y *
        (Complex.exp (X y) - ∑ m ∈ Finset.range n, (X y) ^ m / (m.factorial : ℂ)) := by
    rw [hshift, hsum, ← mul_sub, ← integral_sub hI2 (MeasureTheory.integrable_finsetSum _ (fun k _ => hk k))]
    congr 2; funext y
    rw [mul_sub, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [hdiff, norm_mul, norm_mul, norm_mordellTheta_one, mul_one]
  have hI := norm_integral_le_of_norm_le hint (ae_restrict_of_forall_mem measurableSet_Ioi hpt)
  have hG : ∫ y in Ioi (0 : ℝ), Cc * Real.exp (-(Real.pi * σ / 4 * y ^ 2)) = Cc * (1 / Real.sqrt σ) := by
    rw [integral_const_mul]
    congr 1
    have := integral_gaussian_Ioi (Real.pi * σ / 4)
    simp only [neg_mul] at this
    rw [show ∫ y in Ioi (0 : ℝ), Real.exp (-(Real.pi * σ / 4 * y ^ 2)) =
      ∫ y in Ioi (0 : ℝ), Real.exp (-(Real.pi * σ / 4) * y ^ 2) from by simp only [neg_mul]] 
    rw [integral_gaussian_Ioi]
    have e : Real.pi / (Real.pi * σ / 4) = 2 ^ 2 / σ := by field_simp; norm_num
    rw [e, Real.sqrt_div (by norm_num), Real.sqrt_sq (by norm_num)]
    ring
  rw [hG] at hI
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  rw [h2]
  refine (mul_le_mul_of_nonneg_left hI (by norm_num)).trans (le_of_eq ?_)
  rw [hCc]; ring

/-- **Edge window expansion (dyadic windows).**  Coefficients `edgeEcoef + edgeRcoef`. -/
theorem edge_window_taylor (σ s0 t : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : 0 < s0) (hs4 : s0 ≤ 1 / 4)
    (ht : |t| ≤ s0 / 4) :
    ‖mordellInt σ (-1 / 2 + (s0 + t)) -
        ∑ k ∈ Finset.range n, (edgeEcoef σ s0 k + edgeRcoef σ s0 k) * (t : ℂ) ^ k‖ ≤
      2 * (2 * Real.pi * |t|) ^ n / (Real.pi * Real.sqrt 2 * s0 - 2 * Real.pi * |t|) ^ (n + 1) +
      6 * (2 * Real.pi * |t|) ^ n / (Real.pi * (Real.sqrt 2 / 2) - 2 * Real.pi * |t|) ^ (n + 1) := by
  have hpi := Real.pi_pos
  have hsq : (1 : ℝ) < Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have hsq2 : Real.sqrt 2 < 2 := by
    rw [show (2 : ℝ) = Real.sqrt 4 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num]; simp]
    exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have hE := edgeE_taylor σ s0 t n hσ hs (by
    have h1 : 2 * Real.pi * |t| ≤ Real.pi * s0 / 2 := by nlinarith
    have h2 : 0 < Real.pi * s0 := by positivity
    nlinarith [mul_pos h2 (sub_pos.2 hsq)])
  have hR := edgeR_taylor σ s0 t n hσ (by rw [abs_of_pos hs]; linarith) (by
    have : |t| ≤ 1 / 16 := by linarith
    nlinarith)
  have hsplit := mordellInt_edge_split σ (s0 + t) hσ
  rw [hsplit]
  have : edgeE σ (s0 + t) + edgeR σ (s0 + t) -
      ∑ k ∈ Finset.range n, (edgeEcoef σ s0 k + edgeRcoef σ s0 k) * (t : ℂ) ^ k =
      (edgeE σ (s0 + t) - ∑ k ∈ Finset.range n, edgeEcoef σ s0 k * (t : ℂ) ^ k) +
      (edgeR σ (s0 + t) - ∑ k ∈ Finset.range n, edgeRcoef σ s0 k * (t : ℂ) ^ k) := by
    simp only [add_mul, Finset.sum_add_distrib]; ring
  rw [this]
  exact (norm_add_le _ _).trans (add_le_add hE hR)

/-- **Edge window expansion at the pole** (`s0 = 0`, degree `2m`). -/
theorem edge_pole_taylor (σ t : ℝ) (m : ℕ) (hσ : 0 < σ) (ht : |t| ≤ 1 / 16) :
    ‖mordellInt σ (-1 / 2 + (0 + t)) -
        ∑ k ∈ Finset.range (2 * m), (edgeEcoef σ 0 k + edgeRcoef σ 0 k) * (t : ℂ) ^ k‖ ≤
      2 * ((2 * Real.pi * |t|) ^ (2 * m) / ((2 * m).factorial : ℝ)) * Real.exp (2 * Real.pi * t ^ 2 / σ) *
        ((m.factorial : ℝ) * (4 / (Real.pi * σ)) ^ m) * (1 / Real.sqrt σ) +
      6 * (2 * Real.pi * |t|) ^ (2 * m) / (Real.pi * (Real.sqrt 2 / 2) - 2 * Real.pi * |t|) ^ (2 * m + 1) := by
  have hpi := Real.pi_pos
  have hsq : (1 : ℝ) < Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have hE := edgeE0_taylor σ t m hσ
  have hR := edgeR_taylor σ 0 t (2 * m) hσ (by simp) (by nlinarith)
  have hsplit := mordellInt_edge_split σ (0 + t) hσ
  rw [hsplit]
  have : edgeE σ (0 + t) + edgeR σ (0 + t) -
      ∑ k ∈ Finset.range (2 * m), (edgeEcoef σ 0 k + edgeRcoef σ 0 k) * (t : ℂ) ^ k =
      (edgeE σ (0 + t) - ∑ k ∈ Finset.range (2 * m), edgeEcoef σ 0 k * (t : ℂ) ^ k) +
      (edgeR σ (0 + t) - ∑ k ∈ Finset.range (2 * m), edgeRcoef σ 0 k * (t : ℂ) ^ k) := by
    simp only [add_mul, Finset.sum_add_distrib]; ring
  rw [this]
  exact (norm_add_le _ _).trans (add_le_add hE hR)

theorem norm_mordellNum_le_gauss (σ s y : ℝ) (hσ : 0 ≤ σ) (hs : 0 ≤ s) (hy : 0 ≤ y) :
    ‖mordellNum σ s y‖ ≤ Real.exp (-(Real.pi * σ * y ^ 2)) := by
  rw [norm_mordellNum]
  apply Real.exp_le_exp.2
  have : 0 ≤ 2 * Real.pi * s * (Real.sqrt 2 / 2) * y := by positivity
  linarith

theorem integrableOn_pow_mordellNum (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (k : ℕ) :
    IntegrableOn (fun y : ℝ => (y : ℂ) ^ k * mordellNum σ s y) (Ioi 0) := by
  have hb := integrableOn_pow_gauss (Real.pi * σ) (by positivity) k
  refine hb.mono' ?_ ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_)))
  · exact ((Continuous.aestronglyMeasurable (by fun_prop))).mul
      (integrable_mordellNum σ s hσ).aestronglyMeasurable.restrict
  · have hy0 : 0 ≤ y := le_of_lt hy
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hy0]
    exact mul_le_mul_of_nonneg_left (norm_mordellNum_le_gauss σ s y hσ.le hs hy0) (by positivity)

theorem hasDerivAt_mordellNum_y (σ s y : ℝ) :
    HasDerivAt (fun y : ℝ => mordellNum σ s y)
      (mordellNum σ s y * (-(2 * (Real.pi * σ : ℝ) : ℂ) * (y : ℂ) - ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta)) y := by
  unfold mordellNum
  have h1 : HasDerivAt (fun y : ℝ => (y : ℂ)) 1 y := (hasDerivAt_id y).ofReal_comp
  have h2 := ((h1.pow 2).const_mul (-((Real.pi * σ : ℝ) : ℂ))).add (h1.const_mul (-(((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta)))
  have h3 := (h2.add_const (0 : ℂ)).cexp
  convert h3 using 1
  simp; ring

/-- Half-line moments of the Mordell numerator. -/
noncomputable def edgeMoment (σ s : ℝ) (k : ℕ) : ℂ :=
  ∫ y in Ioi (0 : ℝ), (y : ℂ) ^ k * mordellNum σ s y

theorem tendsto_pow_mordellNum (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (j : ℕ) :
    Filter.Tendsto (fun y : ℝ => (y : ℂ) ^ j * mordellNum σ s y) Filter.atTop (nhds 0) := by
  rw [tendsto_zero_iff_norm_tendsto_zero]
  have hb : 0 < Real.pi * σ := by positivity
  have h1 := Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero j
  refine squeeze_zero' (Filter.Eventually.of_forall (fun _ => norm_nonneg _)) ?_ h1
  filter_upwards [Filter.eventually_ge_atTop (1 / (Real.pi * σ)), Filter.eventually_ge_atTop (0 : ℝ)]
    with y hy hy0
  rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hy0]
  refine mul_le_mul_of_nonneg_left ((norm_mordellNum_le_gauss σ s y hσ.le hs hy0).trans ?_) (by positivity)
  apply Real.exp_le_exp.2
  have : 1 ≤ Real.pi * σ * y := by rwa [div_le_iff₀ hb, mul_comm] at hy
  nlinarith

theorem mordell_ibp (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (j : ℕ) :
    (j : ℂ) * edgeMoment σ s (j - 1) -
      (2 * (Real.pi * σ : ℝ) : ℂ) * edgeMoment σ s (j + 1) -
      ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta * edgeMoment σ s j = -(0 : ℂ) ^ j := by
  set A : ℂ := (2 * (Real.pi * σ : ℝ) : ℂ) with hA
  set B : ℂ := ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta with hB
  have hderiv : ∀ y ∈ Ici (0 : ℝ), HasDerivAt (fun y : ℝ => (y : ℂ) ^ j * mordellNum σ s y)
      ((j : ℂ) * (y : ℂ) ^ (j - 1) * mordellNum σ s y +
        (y : ℂ) ^ j * (mordellNum σ s y * (-A * (y : ℂ) - B))) y := by
    intro y _
    have h1 : HasDerivAt (fun y : ℝ => (y : ℂ)) 1 y := (hasDerivAt_id y).ofReal_comp
    have h2 := (h1.pow j).mul (hasDerivAt_mordellNum_y σ s y)
    convert h2 using 1
    simp [hA, hB]
  have hint : IntegrableOn (fun y : ℝ => (j : ℂ) * (y : ℂ) ^ (j - 1) * mordellNum σ s y +
        (y : ℂ) ^ j * (mordellNum σ s y * (-A * (y : ℂ) - B))) (Ioi 0) := by
    have i0 := (integrableOn_pow_mordellNum σ s hσ hs (j - 1)).const_mul (j : ℂ)
    have i1 := (integrableOn_pow_mordellNum σ s hσ hs (j + 1)).const_mul (-A)
    have i2 := (integrableOn_pow_mordellNum σ s hσ hs j).const_mul (-B)
    have i3 : IntegrableOn (fun y : ℝ => (j : ℂ) * ((y : ℂ) ^ (j - 1) * mordellNum σ s y) +
        (-A * ((y : ℂ) ^ (j + 1) * mordellNum σ s y) + -B * ((y : ℂ) ^ j * mordellNum σ s y))) (Ioi 0) :=
      i0.add (i1.add i2)
    refine i3.congr_fun (fun y _ => ?_) measurableSet_Ioi
    simp only; ring
  have := integral_Ioi_of_hasDerivAt_of_tendsto' hderiv hint (tendsto_pow_mordellNum σ s hσ hs j)
  have hN0 : mordellNum σ s 0 = 1 := by simp [mordellNum]
  rw [Complex.ofReal_zero, hN0, mul_one] at this
  have i0 := (integrableOn_pow_mordellNum σ s hσ hs (j - 1)).const_mul (j : ℂ)
  have i1 := (integrableOn_pow_mordellNum σ s hσ hs (j + 1)).const_mul (-A)
  have i2 := (integrableOn_pow_mordellNum σ s hσ hs j).const_mul (-B)
  have e : ∫ x in Ioi (0 : ℝ), ((j : ℂ) * (x : ℂ) ^ (j - 1) * mordellNum σ s x +
      (x : ℂ) ^ j * (mordellNum σ s x * (-A * (x : ℂ) - B))) =
      (j : ℂ) * edgeMoment σ s (j - 1) + (-A * edgeMoment σ s (j + 1) + -B * edgeMoment σ s j) := by
    unfold edgeMoment
    rw [← integral_const_mul, ← integral_const_mul, ← integral_const_mul,
      ← integral_add i1 i2]
    have i12 : IntegrableOn (fun x : ℝ => -A * ((x : ℂ) ^ (j + 1) * mordellNum σ s x) +
        -B * ((x : ℂ) ^ j * mordellNum σ s x)) (Ioi 0) := i1.add i2
    rw [← integral_add i0 i12]
    exact setIntegral_congr_fun measurableSet_Ioi (fun y _ => by ring)
  rw [e] at this
  linear_combination this

theorem edgeEcoef_eq_moment (σ s : ℝ) (k : ℕ) :
    edgeEcoef σ s k = 2 * mordellTheta * ((-(2 * (Real.pi : ℂ) * mordellTheta)) ^ k /
      (k.factorial : ℂ)) * edgeMoment σ s k := by
  unfold edgeEcoef edgeMoment
  have h : ∫ y in Ioi (0 : ℝ), ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
      (k.factorial : ℂ)) * mordellNum σ s y =
      ((-(2 * (Real.pi : ℂ) * mordellTheta)) ^ k / (k.factorial : ℂ)) *
        ∫ y in Ioi (0 : ℝ), (y : ℂ) ^ k * mordellNum σ s y := by
    rw [← MeasureTheory.integral_const_mul]
    refine MeasureTheory.setIntegral_congr_fun (measurableSet_Ioi (a := (0 : ℝ))) (fun y _ => ?_)
    rw [show -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) =
      (-(2 * (Real.pi : ℂ) * mordellTheta)) * (y : ℂ) by ring, mul_pow]; ring
  rw [h]; ring

/-- Exact start of the `E_σ` coefficient recurrence. -/
theorem edgeEcoef_rec0 (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) :
    (2 * (Real.pi * σ : ℝ) : ℂ) * edgeEcoef σ s 1 +
      ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta * (-(2 * (Real.pi : ℂ) * mordellTheta)) *
        edgeEcoef σ s 0 = 2 * mordellTheta * (-(2 * (Real.pi : ℂ) * mordellTheta)) := by
  have h := mordell_ibp σ s hσ hs 0
  rw [edgeEcoef_eq_moment, edgeEcoef_eq_moment]
  simp only [pow_zero, pow_one, Nat.factorial_zero, Nat.factorial_one, Nat.cast_one, div_one,
    Nat.cast_zero, zero_mul, zero_sub] at h ⊢
  have hr : (-(2 * (Real.pi : ℂ) * mordellTheta)) ≠ 0 := by
    have : mordellTheta ≠ 0 := by unfold mordellTheta; exact Complex.exp_ne_zero _
    simp [Real.pi_ne_zero, this]
  rw [zero_add] at h
  linear_combination (-(2 * mordellTheta * (-(2 * (Real.pi : ℂ) * mordellTheta)))) * h

/-- Three-term recurrence for the `E_σ` Taylor coefficients (`r = -2πθ`):
`2πσ (k+2) e_{k+2} = r² e_k - (2πsθ) r e_{k+1}`. -/
theorem edgeEcoef_rec (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (k : ℕ) :
    (2 * (Real.pi * σ : ℝ) : ℂ) * ((k : ℂ) + 2) * edgeEcoef σ s (k + 2) =
      (-(2 * (Real.pi : ℂ) * mordellTheta)) ^ 2 * edgeEcoef σ s k -
        ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta * (-(2 * (Real.pi : ℂ) * mordellTheta)) *
          edgeEcoef σ s (k + 1) := by
  have h := mordell_ibp σ s hσ hs (k + 1)
  simp only [Nat.add_sub_cancel] at h
  rw [edgeEcoef_eq_moment, edgeEcoef_eq_moment, edgeEcoef_eq_moment]
  set A : ℂ := (2 * (Real.pi * σ : ℝ) : ℂ) with hA
  set B : ℂ := ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta with hB
  set r : ℂ := -(2 * (Real.pi : ℂ) * mordellTheta) with hr
  set θ := mordellTheta with hθ
  set M0 := edgeMoment σ s k
  set M1 := edgeMoment σ s (k + 1)
  set M2 := edgeMoment σ s (k + 2)
  have hk : (k.factorial : ℂ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos k).ne'
  have hk1 : ((k : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero k
  have hk2 : ((k : ℂ) + 2) ≠ 0 := by
    have : ((k + 2 : ℕ) : ℂ) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero (k + 1)
    simpa using this
  have h0 : ((0 : ℂ)) ^ (k + 1) = 0 := by simp
  rw [h0, neg_zero] at h
  have key : A * M2 = ((k : ℂ) + 1) * M0 - B * M1 := by
    push_cast at h
    linear_combination (-1 : ℂ) * h
  have f2 : ((k + 2).factorial : ℂ) = ((k : ℂ) + 2) * (((k : ℂ) + 1) * (k.factorial : ℂ)) := by
    rw [Nat.factorial_succ, Nat.factorial_succ]; push_cast; ring
  have f1 : ((k + 1).factorial : ℂ) = ((k : ℂ) + 1) * (k.factorial : ℂ) := by
    rw [Nat.factorial_succ]; push_cast; ring
  rw [f2, f1]
  calc A * ((k : ℂ) + 2) * (2 * θ * (r ^ (k + 2) / (((k : ℂ) + 2) * (((k : ℂ) + 1) * (k.factorial : ℂ)))) * M2)
      = 2 * θ * r ^ (k + 2) / (((k : ℂ) + 1) * (k.factorial : ℂ)) * (A * M2) := by
        field_simp
    _ = 2 * θ * r ^ (k + 2) / (((k : ℂ) + 1) * (k.factorial : ℂ)) * (((k : ℂ) + 1) * M0 - B * M1) := by
        rw [key]
    _ = _ := by field_simp; ring

/-- Exact polynomial recentering: `Σ_{k<n} a_k (d+y)^k = Σ_{j<n} b_j y^j` with
`b_j = Σ_{j≤k<n} a_k C(k,j) d^{k-j}`. -/
theorem recenter_poly (a : ℕ → ℂ) (d y : ℂ) (n : ℕ) :
    ∑ k ∈ Finset.range n, a k * (d + y) ^ k =
      ∑ j ∈ Finset.range n, (∑ k ∈ Finset.Ico j n, a k * (k.choose j : ℂ) * d ^ (k - j)) * y ^ j := by
  have h1 : ∀ k ∈ Finset.range n, a k * (d + y) ^ k =
      ∑ j ∈ Finset.range (k + 1), a k * (k.choose j : ℂ) * d ^ (k - j) * y ^ j := by
    intro k _
    rw [add_comm d y, add_pow, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  rw [Finset.sum_congr rfl h1]
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_sigma', Finset.sum_sigma']
  refine Finset.sum_bij' (fun x _ => ⟨x.2, x.1⟩) (fun x _ => ⟨x.2, x.1⟩) ?_ ?_ ?_ ?_ ?_
  · rintro ⟨k, j⟩ h
    simp only [Finset.mem_sigma, Finset.mem_range, Finset.mem_Ico] at h ⊢
    omega
  · rintro ⟨j, k⟩ h
    simp only [Finset.mem_sigma, Finset.mem_range, Finset.mem_Ico] at h ⊢
    omega
  · rintro ⟨k, j⟩ _; rfl
  · rintro ⟨j, k⟩ _; rfl
  · rintro ⟨k, j⟩ _; rfl

/-- Polynomial in the window variable `x` (coefficients of the recentered `E_σ` Taylor series). -/
noncomputable def edgeEwinCoef (σ c d β : ℝ) (n j : ℕ) : ℂ :=
  (∑ k ∈ Finset.Ico j n, edgeEcoef σ c k * (k.choose j : ℂ) * (d : ℂ) ^ (k - j)) * (β : ℂ) ^ j

theorem edgeE_window_poly (σ c d β w x : ℝ) (n : ℕ) (hσ : 0 < σ) (hc : 0 < c)
    (hx0 : 0 ≤ x) (hxw : x ≤ w) (hdw : |d| + |β| * w ≤ c / 4) :
    ‖edgeE σ (c + (d + β * x)) - ∑ j ∈ Finset.range n, edgeEwinCoef σ c d β n j * (x : ℂ) ^ j‖ ≤
      2 * (Real.pi * c / 2) ^ n / (Real.pi * c * (Real.sqrt 2 - 1 / 2)) ^ (n + 1) := by
  have hpi := Real.pi_pos
  have hsq : (1 : ℝ) < Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  set t : ℝ := d + β * x with ht
  have hbx : |β * x| ≤ |β| * w := by
    rw [abs_mul, abs_of_nonneg hx0]; exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)
  have htc : |t| ≤ c / 4 := by
    rw [ht]; exact (abs_add_le _ _).trans (by linarith)
  have hcpos : 0 < Real.pi * c := by positivity
  have hmain := edgeE_taylor σ c t n hσ hc (by
    have h1 : 2 * Real.pi * |t| ≤ Real.pi * c / 2 := by nlinarith
    nlinarith [mul_pos hcpos (sub_pos.2 hsq)])
  have hpoly : ∑ k ∈ Finset.range n, edgeEcoef σ c k * (t : ℂ) ^ k =
      ∑ j ∈ Finset.range n, edgeEwinCoef σ c d β n j * (x : ℂ) ^ j := by
    have := recenter_poly (fun k => edgeEcoef σ c k) (d : ℂ) ((β : ℂ) * (x : ℂ)) n
    have e : (t : ℂ) = (d : ℂ) + (β : ℂ) * (x : ℂ) := by rw [ht]; push_cast; ring
    rw [e, this]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    unfold edgeEwinCoef
    rw [mul_pow]; ring
  rw [hpoly] at hmain
  refine hmain.trans ?_
  have hn : 0 < Real.pi * c * Real.sqrt 2 - 2 * Real.pi * |t| := by
    nlinarith [mul_pos hcpos (sub_pos.2 hsq)]
  have hN : 2 * Real.pi * |t| ≤ Real.pi * c / 2 := by nlinarith
  have hD : Real.pi * c * (Real.sqrt 2 - 1 / 2) ≤ Real.pi * Real.sqrt 2 * c - 2 * Real.pi * |t| := by
    nlinarith
  have hD0 : 0 < Real.pi * c * (Real.sqrt 2 - 1 / 2) := by
    have : 0 < Real.sqrt 2 - 1 / 2 := by linarith
    positivity
  gcongr

theorem edgeE0_window_poly (σ d β w x : ℝ) (m : ℕ) (hσ : 0 < σ)
    (hx0 : 0 ≤ x) (hxw : x ≤ w) (hdw : |d| + |β| * w ≤ Real.sqrt σ / 8) :
    ‖edgeE σ (0 + (d + β * x)) -
        ∑ j ∈ Finset.range (2 * m), edgeEwinCoef σ 0 d β (2 * m) j * (x : ℂ) ^ j‖ ≤
      6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt σ := by
  have hpi := Real.pi_pos
  have hs0 : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hss : Real.sqrt σ ^ 2 = σ := Real.sq_sqrt hσ.le
  set t : ℝ := d + β * x with ht
  have hbx : |β * x| ≤ |β| * w := by
    rw [abs_mul, abs_of_nonneg hx0]; exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)
  have htc : |t| ≤ Real.sqrt σ / 8 := by
    rw [ht]; exact (abs_add_le _ _).trans (by linarith)
  have ht2 : t ^ 2 ≤ σ / 64 := by
    have : |t| ^ 2 ≤ (Real.sqrt σ / 8) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) htc 2
    rw [sq_abs] at this
    nlinarith
  have hmain := edgeE0_taylor σ t m hσ
  have hpoly : ∑ k ∈ Finset.range (2 * m), edgeEcoef σ 0 k * (t : ℂ) ^ k =
      ∑ j ∈ Finset.range (2 * m), edgeEwinCoef σ 0 d β (2 * m) j * (x : ℂ) ^ j := by
    have := recenter_poly (fun k => edgeEcoef σ 0 k) (d : ℂ) ((β : ℂ) * (x : ℂ)) (2 * m)
    have e : (t : ℂ) = (d : ℂ) + (β : ℂ) * (x : ℂ) := by rw [ht]; push_cast; ring
    rw [e, this]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    unfold edgeEwinCoef
    rw [mul_pow]; ring
  rw [hpoly] at hmain
  refine hmain.trans ?_
  have hF : (0 : ℝ) < m.factorial := by exact_mod_cast Nat.factorial_pos m
  have hF2 : (m.factorial : ℝ) * m.factorial ≤ (2 * m).factorial := by
    have := Nat.le_of_dvd (Nat.factorial_pos _) (Nat.factorial_mul_factorial_dvd_factorial_add m m)
    rw [← two_mul] at this
    exact_mod_cast this
  have hF3 : (0 : ℝ) < (2 * m).factorial := by exact_mod_cast Nat.factorial_pos _
  have he : Real.exp (2 * Real.pi * t ^ 2 / σ) ≤ 3 := by
    have h1 : 2 * Real.pi * t ^ 2 / σ ≤ 1 := by
      rw [div_le_one hσ]; nlinarith [Real.pi_lt_four]
    calc _ ≤ Real.exp 1 := Real.exp_le_exp.2 h1
      _ ≤ 3 := (Real.exp_one_lt_d9).le.trans (by norm_num)
  have hp : (2 * Real.pi * |t|) ^ (2 * m) ≤ (Real.pi ^ 2 * σ / 16) ^ m := by
    rw [pow_mul]
    apply pow_le_pow_left₀ (by positivity)
    have : (2 * Real.pi * |t|) ^ 2 = 4 * Real.pi ^ 2 * t ^ 2 := by rw [mul_pow, sq_abs]; ring
    rw [this]; nlinarith [sq_nonneg Real.pi]
  have key : (2 * Real.pi * |t|) ^ (2 * m) * (4 / (Real.pi * σ)) ^ m ≤ (Real.pi / 4) ^ m := by
    calc _ ≤ (Real.pi ^ 2 * σ / 16) ^ m * (4 / (Real.pi * σ)) ^ m := by gcongr
      _ = (Real.pi / 4) ^ m := by rw [← mul_pow]; congr 1; field_simp; ring
  calc 2 * ((2 * Real.pi * |t|) ^ (2 * m) / ((2 * m).factorial : ℝ)) * Real.exp (2 * Real.pi * t ^ 2 / σ) *
        ((m.factorial : ℝ) * (4 / (Real.pi * σ)) ^ m) * (1 / Real.sqrt σ)
      = 2 * Real.exp (2 * Real.pi * t ^ 2 / σ) * (m.factorial : ℝ) / ((2 * m).factorial : ℝ) *
        ((2 * Real.pi * |t|) ^ (2 * m) * (4 / (Real.pi * σ)) ^ m) / Real.sqrt σ := by ring
    _ ≤ 2 * 3 * (1 / (m.factorial : ℝ)) * (Real.pi / 4) ^ m / Real.sqrt σ := by
        have h1 : (m.factorial : ℝ) / ((2 * m).factorial : ℝ) ≤ 1 / (m.factorial : ℝ) := by
          rw [div_le_div_iff₀ hF3 hF]; nlinarith
        have h2 : 0 ≤ (2 * Real.pi * |t|) ^ (2 * m) * (4 / (Real.pi * σ)) ^ m := by positivity
        have h3 : 2 * Real.exp (2 * Real.pi * t ^ 2 / σ) ≤ 2 * 3 := by linarith
        have : 2 * Real.exp (2 * Real.pi * t ^ 2 / σ) * (m.factorial : ℝ) / ((2 * m).factorial : ℝ) ≤
            2 * 3 * (1 / (m.factorial : ℝ)) := by
          rw [mul_div_assoc]
          exact mul_le_mul h3 h1 (by positivity) (by norm_num)
        gcongr
    _ = _ := by ring

theorem mordellNumC_ofReal (σ u y : ℝ) : mordellNumC σ (u : ℂ) y = mordellNum σ u y := by
  unfold mordellNumC mordellNum
  congr 1
  push_cast
  ring

theorem mordellInt_eq_theta_momentC (σ u : ℝ) :
    mordellInt σ u = mordellTheta * mordellMomentC σ (u : ℂ) := by
  unfold mordellInt mordellMomentC
  simp only [mordellNumC_ofReal]

theorem edgeE_eq_halfE (σ u : ℝ) :
    edgeE σ (u + 1 / 2) = 2 * mordellTheta * mordellHalfE σ (u : ℂ) := by
  unfold edgeE mordellHalfE
  congr 1
  rw [← MeasureTheory.integral_indicator (measurableSet_Ioi (a := (0 : ℝ)))]
  refine integral_congr_ae (Filter.Eventually.of_forall (fun y => ?_))
  by_cases hy : 0 < y
  · simp only [if_pos hy]
    rw [Set.indicator_of_mem (Set.mem_Ioi.2 hy), mordellNumC_ofReal, mordellNum_shift_t]
    congr 1
    push_cast
    ring_nf
  · simp only [if_neg hy]
    rw [Set.indicator_of_notMem (by simpa using hy)]

/-- Edge-window coefficients with the `E` part from the exact recurrence (dyadic centre `c`). -/
noncomputable def mordellEdgeCoeffD (σ u0 β Yp c : ℝ) (Np n k : ℕ) : ℂ :=
  (k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k * iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ)) +
    mordellTheta⁻¹ * edgeEwinCoef σ c (u0 + 1 / 2 - c) β n k

theorem mordellMoment_edge_dyadic (σ u0 β w ρ r δ c : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hρ : 0 < ρ) (hr : 2 * r < Real.sqrt 2 / 2)
    (ha : |u0 + 1 / 2| + ρ ≤ r) (hs : |β| * w < ρ) (hc : 0 < c)
    (hdw : |u0 + 1 / 2 - c| + |β| * w ≤ c / 4)
    (n : ℕ) (Yp : ℝ) (Np : ℕ) (hYp : 0 ≤ Yp) (hNp : 0 < Np)
    (hPe : ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (|β| * w / ρ) ^ n +
        peeledQuadErr σ r Yp Np) / (1 - |β| * w / ρ) ≤ δ / 2)
    (hE : 2 * (Real.pi * c / 2) ^ n / (Real.pi * c * (Real.sqrt 2 - 1 / 2)) ^ (n + 1) ≤ δ / 2) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ Finset.range n, mordellEdgeCoeffD σ u0 β Yp c Np n k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have hmem : ‖(((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ)‖ ≤ r := by
    have : (((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ) = (((u0 + 1 / 2 + β * x : ℝ)) : ℂ) := by
      push_cast; ring
    rw [this, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    have : |β * x| ≤ |β| * w := by
      rw [abs_mul, abs_of_nonneg hx0]; exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)
    linarith
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr _ hmem
  have hq1 : |β| * w / ρ < 1 := by rw [div_lt_one hρ]; exact hs
  have hTay := mordellPeeled_taylorR σ r Yp u0 ρ (|β| * w) hσ hYp hr hρ ha (by positivity) hs Np hNp
    (((u0 + β * x : ℝ)) : ℂ) (by
      rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
      rw [show u0 + β * x - u0 = β * x by ring, abs_mul, abs_of_nonneg hx0]
      exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)) n
  have hpolyP : ∑ k ∈ Finset.range n, ((k.factorial : ℂ))⁻¹ • (((((u0 + β * x : ℝ)) : ℂ) - (u0 : ℂ))) ^ k •
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ) =
      ∑ k ∈ Finset.range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have : (((u0 + β * x : ℝ)) : ℂ) - (u0 : ℂ) = (β : ℂ) * (x : ℂ) := by push_cast; ring
    rw [this]; simp only [smul_eq_mul, mul_pow]; ring
  rw [hpolyP] at hTay
  have hEw := edgeE_window_poly σ c (u0 + 1 / 2 - c) β w x n hσ hc hx0 hxw hdw
  have hcx : c + ((u0 + 1 / 2 - c) + β * x) = u0 + β * x + 1 / 2 := by ring
  rw [hcx] at hEw
  have hHE := edgeE_eq_halfE σ (u0 + β * x)
  have hθ : mordellTheta ≠ 0 := by unfold mordellTheta; exact Complex.exp_ne_zero _
  have e1 : 2 * mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) =
      mordellTheta⁻¹ * edgeE σ (u0 + β * x + 1 / 2) := by
    rw [hHE]; field_simp
  have hdist : (∑ k ∈ Finset.range n, mordellEdgeCoeffD σ u0 β Yp c Np n k * (x : ℂ) ^ k) =
      (∑ k ∈ Finset.range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      mordellTheta⁻¹ * ∑ j ∈ Finset.range n, edgeEwinCoef σ c (u0 + 1 / 2 - c) β n j * (x : ℂ) ^ j := by
    unfold mordellEdgeCoeffD
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  rw [hsplit, hdist, e1]
  have e : mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) + mordellTheta⁻¹ * edgeE σ (u0 + β * x + 1 / 2) -
      ((∑ k ∈ Finset.range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      mordellTheta⁻¹ * ∑ j ∈ Finset.range n, edgeEwinCoef σ c (u0 + 1 / 2 - c) β n j * (x : ℂ) ^ j) =
      (mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ Finset.range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      mordellTheta⁻¹ * (edgeE σ (u0 + β * x + 1 / 2) -
        ∑ j ∈ Finset.range n, edgeEwinCoef σ c (u0 + 1 / 2 - c) β n j * (x : ℂ) ^ j) := by ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_inv, norm_mordellTheta_one, inv_one, one_mul]
  linarith [hTay.trans hPe]


theorem mordellMoment_edge_pole (σ u0 β w ρ r δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hρ : 0 < ρ) (hr : 2 * r < Real.sqrt 2 / 2)
    (ha : |u0 + 1 / 2| + ρ ≤ r) (hs : |β| * w < ρ)
    (hdw : |u0 + 1 / 2| + |β| * w ≤ Real.sqrt σ / 8)
    (m : ℕ) (Yp : ℝ) (Np : ℕ) (hYp : 0 ≤ Yp) (hNp : 0 < Np)
    (hPe : ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (|β| * w / ρ) ^ (2 * m) +
        peeledQuadErr σ r Yp Np) / (1 - |β| * w / ρ) ≤ δ / 2)
    (hE : 6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt σ ≤ δ / 2) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ Finset.range (2 * m), mordellEdgeCoeffD σ u0 β Yp 0 Np (2 * m) k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have hmem : ‖(((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ)‖ ≤ r := by
    have : (((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ) = (((u0 + 1 / 2 + β * x : ℝ)) : ℂ) := by
      push_cast; ring
    rw [this, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    have : |β * x| ≤ |β| * w := by
      rw [abs_mul, abs_of_nonneg hx0]; exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)
    linarith
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr _ hmem
  have hq1 : |β| * w / ρ < 1 := by rw [div_lt_one hρ]; exact hs
  have hTay := mordellPeeled_taylorR σ r Yp u0 ρ (|β| * w) hσ hYp hr hρ ha (by positivity) hs Np hNp
    (((u0 + β * x : ℝ)) : ℂ) (by
      rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
      rw [show u0 + β * x - u0 = β * x by ring, abs_mul, abs_of_nonneg hx0]
      exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)) (2 * m)
  have hpolyP : ∑ k ∈ Finset.range (2 * m), ((k.factorial : ℂ))⁻¹ • (((((u0 + β * x : ℝ)) : ℂ) - (u0 : ℂ))) ^ k •
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ) =
      ∑ k ∈ Finset.range (2 * m), ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have : (((u0 + β * x : ℝ)) : ℂ) - (u0 : ℂ) = (β : ℂ) * (x : ℂ) := by push_cast; ring
    rw [this]; simp only [smul_eq_mul, mul_pow]; ring
  rw [hpolyP] at hTay
  have hEw := edgeE0_window_poly σ (u0 + 1 / 2 - 0) β w x m hσ hx0 hxw (by simpa using hdw)
  have hcx : 0 + ((u0 + 1 / 2 - 0) + β * x) = u0 + β * x + 1 / 2 := by ring
  rw [hcx] at hEw
  have hHE := edgeE_eq_halfE σ (u0 + β * x)
  have hθ : mordellTheta ≠ 0 := by unfold mordellTheta; exact Complex.exp_ne_zero _
  have e1 : 2 * mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) =
      mordellTheta⁻¹ * edgeE σ (u0 + β * x + 1 / 2) := by
    rw [hHE]; field_simp
  have hdist : (∑ k ∈ Finset.range (2 * m), mordellEdgeCoeffD σ u0 β Yp 0 Np (2 * m) k * (x : ℂ) ^ k) =
      (∑ k ∈ Finset.range (2 * m), ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      mordellTheta⁻¹ * ∑ j ∈ Finset.range (2 * m), edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β (2 * m) j * (x : ℂ) ^ j := by
    unfold mordellEdgeCoeffD
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  rw [hsplit, hdist, e1]
  have e : mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) + mordellTheta⁻¹ * edgeE σ (u0 + β * x + 1 / 2) -
      ((∑ k ∈ Finset.range (2 * m), ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      mordellTheta⁻¹ * ∑ j ∈ Finset.range (2 * m), edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β (2 * m) j * (x : ℂ) ^ j) =
      (mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ Finset.range (2 * m), ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      mordellTheta⁻¹ * (edgeE σ (u0 + β * x + 1 / 2) -
        ∑ j ∈ Finset.range (2 * m), edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β (2 * m) j * (x : ℂ) ^ j) := by ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_inv, norm_mordellTheta_one, inv_one, one_mul]
  linarith [hTay.trans hPe]

/-- **Window splitting away from the pole.**  An interval `[p, q] ⊂ (0, ∞)` with
`q ≤ p (5/4)^N` is cut into `N + 1` pieces `[f i, f (i+1)]`, each of length `≤ f i / 4`
(so each piece lies in the dyadic cell centred at its left end: `|0| + len ≤ c/4`). -/
theorem exists_split_pieces (N : ℕ) : ∀ (p q : ℝ), 0 < p → p ≤ q → q ≤ p * (5 / 4) ^ N →
    ∃ f : ℕ → ℝ, f 0 = p ∧ f (N + 1) = q ∧ (∀ i ≤ N, f i ≤ f (i + 1) ∧
      f (i + 1) - f i ≤ f i / 4 ∧ p ≤ f i) := by
  induction N with
  | zero =>
    intro p q hp hpq hq
    have : q = p := by simpa using le_antisymm hq (by simpa using hpq)
    subst this
    refine ⟨fun _ => q, rfl, rfl, fun i hi => ?_⟩
    exact ⟨le_rfl, by linarith, le_rfl⟩
  | succ N ih =>
    intro p q hp hpq hq
    by_cases h : q ≤ 5 / 4 * p
    · refine ⟨fun i => Nat.casesOn i p (fun _ => q), rfl, rfl, fun i hi => ?_⟩
      rcases i with _ | j
      · show p ≤ q ∧ q - p ≤ p / 4 ∧ p ≤ p
        exact ⟨hpq, by linarith, le_rfl⟩
      · show q ≤ q ∧ q - q ≤ q / 4 ∧ p ≤ q
        exact ⟨le_rfl, by linarith, hpq⟩
    · rw [not_le] at h
      obtain ⟨f, h0, hN, hf⟩ := ih (5 / 4 * p) q (by positivity) h.le
        (by calc q ≤ p * (5 / 4) ^ (N + 1) := hq
              _ = 5 / 4 * p * (5 / 4) ^ N := by ring)
      refine ⟨fun i => Nat.casesOn i p (fun j => f j), rfl, hN, fun i hi => ?_⟩
      rcases i with _ | j
      · show p ≤ f 0 ∧ f 0 - p ≤ p / 4 ∧ p ≤ p
        rw [h0]; exact ⟨by linarith, by linarith, le_rfl⟩
      · have := hf j (by omega)
        show f j ≤ f (j + 1) ∧ f (j + 1) - f j ≤ f j / 4 ∧ p ≤ f j
        exact ⟨this.1, this.2.1, by linarith [this.2.2]⟩

theorem le_pow_ceil_logb (x : ℝ) (hx : 0 < x) : x ≤ (5 / 4 : ℝ) ^ ⌈Real.logb (5 / 4) x⌉₊ := by
  have h54 : (1 : ℝ) < 5 / 4 := by norm_num
  calc x = (5 / 4 : ℝ) ^ Real.logb (5 / 4) x := (Real.rpow_logb (by norm_num) (by norm_num) hx).symm
    _ ≤ (5 / 4 : ℝ) ^ (⌈Real.logb (5 / 4) x⌉₊ : ℝ) :=
        Real.rpow_le_rpow_of_exponent_le h54.le (Nat.le_ceil _)
    _ = _ := Real.rpow_natCast _ _

/-- **Edge window cover**: `[p,q]` (`0 ≤ p ≤ q`) is cut into at most `⌈log_{5/4}(q/a)⌉ + 2` pieces,
each either inside the pole cell (`f (i+1) ≤ a`) or a dyadic piece (`a ≤ f i`, length `≤ f i/4`). -/
theorem exists_edge_cover (a p q : ℝ) (ha : 0 < a) (hp : 0 ≤ p) (hpq : p ≤ q) :
    ∃ (M : ℕ) (f : ℕ → ℝ), M ≤ ⌈Real.logb (5 / 4) (q / a)⌉₊ + 1 ∧ f 0 = p ∧ f (M + 1) = q ∧
      ∀ i ≤ M, f i ≤ f (i + 1) ∧ (f (i + 1) ≤ a ∨ (a ≤ f i ∧ f (i + 1) - f i ≤ f i / 4)) := by
  by_cases hqa : q ≤ a
  · exact ⟨0, fun i => Nat.casesOn i p (fun _ => q), by omega, rfl, rfl, fun i hi => by
      rcases i with _ | j
      · exact ⟨hpq, Or.inl hqa⟩
      · omega⟩
  · rw [not_le] at hqa
    by_cases hpa : a ≤ p
    · obtain ⟨f, h0, hN, hf⟩ := exists_split_pieces ⌈Real.logb (5 / 4) (q / a)⌉₊ p q (by linarith) hpq (by
        calc q = a * (q / a) := by field_simp
          _ ≤ a * (5 / 4 : ℝ) ^ ⌈Real.logb (5 / 4) (q / a)⌉₊ :=
              mul_le_mul_of_nonneg_left (le_pow_ceil_logb _ (div_pos (by linarith) ha)) ha.le
          _ ≤ p * _ := by gcongr)
      refine ⟨_, f, by omega, h0, hN, fun i hi => ?_⟩
      have := hf i hi
      exact ⟨this.1, Or.inr ⟨hpa.trans this.2.2, this.2.1⟩⟩
    · rw [not_le] at hpa
      obtain ⟨f, h0, hN, hf⟩ := exists_split_pieces ⌈Real.logb (5 / 4) (q / a)⌉₊ a q ha hqa.le (by
        calc q = a * (q / a) := by field_simp
          _ ≤ a * (5 / 4 : ℝ) ^ ⌈Real.logb (5 / 4) (q / a)⌉₊ :=
              mul_le_mul_of_nonneg_left (le_pow_ceil_logb _ (div_pos (by linarith) ha)) ha.le)
      refine ⟨⌈Real.logb (5 / 4) (q / a)⌉₊ + 1, fun i => Nat.casesOn i p (fun j => f j), by omega, rfl,
        hN, fun i hi => ?_⟩
      rcases i with _ | j
      · show p ≤ f 0 ∧ (f 0 ≤ a ∨ _)
        rw [h0]; exact ⟨hpa.le, Or.inl le_rfl⟩
      · have := hf j (by omega)
        show f j ≤ f (j + 1) ∧ (f (j + 1) ≤ a ∨ (a ≤ f j ∧ f (j + 1) - f j ≤ f j / 4))
        exact ⟨this.1, Or.inr ⟨this.2.2, this.2.1⟩⟩

end ThreeTen
end DirichletDivisor

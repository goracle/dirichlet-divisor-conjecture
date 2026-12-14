module

public import DirichletDivisor.ThreeTen.SincTail

set_option linter.style.whitespace false

@[expose] public section

/-!
# Chain rule for `F (α ρ⁻²)` and the sinc-power estimate (5)

With `u(ρ) = α (ρ⁻¹)^2` one has `u' = -2 α (ρ⁻¹)^3 = -2 u ρ⁻¹`, so repeated
differentiation of `F ∘ u` has the closed form
`(F∘u)^{(j)}(ρ) = ∑_{k ≤ j} c_{j,k} α^k (ρ⁻¹)^{j+2k} F^{(k)}(u(ρ))`
with the two-term recurrence
`c_{j+1,k} = -(j+2k) c_{j,k} - 2 c_{j,k-1}`.  This avoids Faà di Bruno.

Combined with `u^k |F^{(k)}(u)| ≤ (L+2)^k r^k` for `F = sinc^r`
(uniform bound for `u ≤ L+2`, tail bound for `u ≥ L+2`), this gives
`|(sinc(α ρ⁻²)^r)^{(j)}| ≤ C_j r^j ρ^{-j}` for all `ρ > 0`, `α ≥ 0`, `j ≤ r`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Coefficients of the chain-rule expansion of `F (α ρ⁻²)`. -/
noncomputable def chainCoeff : ℕ → ℕ → ℝ
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | j + 1, 0 => -(j : ℝ) * chainCoeff j 0
  | j + 1, k + 1 =>
      -((j + 2 * (k + 1) : ℕ) : ℝ) * chainCoeff j (k + 1) - 2 * chainCoeff j k

theorem chainCoeff_succ_zero (j : ℕ) :
    chainCoeff (j + 1) 0 = -(j : ℝ) * chainCoeff j 0 := rfl

theorem chainCoeff_succ_succ (j k : ℕ) :
    chainCoeff (j + 1) (k + 1) =
      -((j + 2 * (k + 1) : ℕ) : ℝ) * chainCoeff j (k + 1) - 2 * chainCoeff j k :=
  rfl

theorem chainCoeff_eq_zero_of_lt (j k : ℕ) (h : j < k) : chainCoeff j k = 0 := by
  induction j generalizing k with
  | zero =>
      cases k with
      | zero => omega
      | succ k => rfl
  | succ j ih =>
      cases k with
      | zero => omega
      | succ k =>
          rw [chainCoeff_succ_succ, ih (k + 1) (by omega), ih k (by omega)]
          simp

/-- Pure algebra: the reindexing step of the chain-rule recurrence. -/
theorem chain_sum_shift (j : ℕ) (Y : ℕ → ℝ) :
    ∑ k ∈ Finset.range (j + 1),
        chainCoeff j k * (-((j + 2 * k : ℕ) : ℝ) * Y k - 2 * Y (k + 1)) =
      ∑ k ∈ Finset.range (j + 1 + 1), chainCoeff (j + 1) k * Y k := by
  have h0 : chainCoeff j (j + 1) = 0 := chainCoeff_eq_zero_of_lt j (j + 1) (by omega)
  have hsplit : ∑ k ∈ Finset.range (j + 1),
        chainCoeff j k * (-((j + 2 * k : ℕ) : ℝ) * Y k - 2 * Y (k + 1)) =
      ∑ k ∈ Finset.range (j + 1),
          (-((j + 2 * k : ℕ) : ℝ) * chainCoeff j k) * Y k +
        ∑ k ∈ Finset.range (j + 1), (-2 * chainCoeff j k) * Y (k + 1) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hext : ∑ k ∈ Finset.range (j + 1),
        (-((j + 2 * k : ℕ) : ℝ) * chainCoeff j k) * Y k =
      ∑ k ∈ Finset.range (j + 1 + 1),
        (-((j + 2 * k : ℕ) : ℝ) * chainCoeff j k) * Y k := by
    rw [Finset.sum_range_succ _ (j + 1)]
    simp [h0]
  have hshift : ∑ k ∈ Finset.range (j + 1 + 1),
        (-((j + 2 * k : ℕ) : ℝ) * chainCoeff j k) * Y k =
      ∑ k ∈ Finset.range (j + 1),
          (-((j + 2 * (k + 1) : ℕ) : ℝ) * chainCoeff j (k + 1)) * Y (k + 1) +
        (-((j + 2 * 0 : ℕ) : ℝ) * chainCoeff j 0) * Y 0 :=
    Finset.sum_range_succ' (fun k => (-((j + 2 * k : ℕ) : ℝ) * chainCoeff j k) * Y k)
      (j + 1)
  have hR : ∑ k ∈ Finset.range (j + 1 + 1), chainCoeff (j + 1) k * Y k =
      ∑ k ∈ Finset.range (j + 1), chainCoeff (j + 1) (k + 1) * Y (k + 1) +
        chainCoeff (j + 1) 0 * Y 0 :=
    Finset.sum_range_succ' (fun k => chainCoeff (j + 1) k * Y k) (j + 1)
  have hR2 : ∑ k ∈ Finset.range (j + 1), chainCoeff (j + 1) (k + 1) * Y (k + 1) =
      ∑ k ∈ Finset.range (j + 1),
          (-((j + 2 * (k + 1) : ℕ) : ℝ) * chainCoeff j (k + 1)) * Y (k + 1) +
        ∑ k ∈ Finset.range (j + 1), (-2 * chainCoeff j k) * Y (k + 1) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [chainCoeff_succ_succ]
    ring
  rw [hsplit, hext, hshift, hR, hR2, chainCoeff_succ_zero]
  push_cast
  ring

/-- The `(ρ⁻¹)^n` derivative, in a form without `n - 1`. -/
theorem hasDerivAt_inv_pow' (n : ℕ) (ρ : ℝ) (hρ : ρ ≠ 0) :
    HasDerivAt (fun x : ℝ => (x⁻¹) ^ n) (-(n : ℝ) * (ρ⁻¹) ^ (n + 1)) ρ := by
  have hinv : HasDerivAt (fun x : ℝ => x⁻¹) (-(ρ⁻¹) ^ 2) ρ := by
    have h := hasDerivAt_inv hρ
    exact h.congr_deriv (by rw [inv_pow])
  cases n with
  | zero => simpa using hasDerivAt_const ρ (1 : ℝ)
  | succ m =>
      have h := hinv.pow (m + 1)
      refine h.congr_deriv ?_
      push_cast
      simp only [Nat.add_sub_cancel]
      ring

/-- The `j,k` term of the chain-rule expansion. -/
noncomputable def chainX (F : ℝ → ℝ) (α : ℝ) (j k : ℕ) (ρ : ℝ) : ℝ :=
  α ^ k * (ρ⁻¹) ^ (j + 2 * k) * iteratedDeriv k F (α * (ρ⁻¹) ^ 2)

theorem hasDerivAt_chainX (F : ℝ → ℝ)
    (hF : ∀ k : ℕ, Differentiable ℝ (iteratedDeriv k F)) (α : ℝ) (j k : ℕ)
    (ρ : ℝ) (hρ : ρ ≠ 0) :
    HasDerivAt (chainX F α j k)
      (-((j + 2 * k : ℕ) : ℝ) * chainX F α (j + 1) k ρ -
        2 * chainX F α (j + 1) (k + 1) ρ) ρ := by
  have hp := hasDerivAt_inv_pow' (j + 2 * k) ρ hρ
  have hu : HasDerivAt (fun x : ℝ => α * (x⁻¹) ^ 2)
      (α * (-((2 : ℕ) : ℝ) * (ρ⁻¹) ^ (2 + 1))) ρ :=
    (hasDerivAt_inv_pow' 2 ρ hρ).const_mul α
  have hD : HasDerivAt (iteratedDeriv k F)
      (iteratedDeriv (k + 1) F (α * (ρ⁻¹) ^ 2)) (α * (ρ⁻¹) ^ 2) := by
    rw [iteratedDeriv_succ]
    exact (hF k _).hasDerivAt
  have hcomp := hD.comp ρ hu
  have hprod := (hp.const_mul (α ^ k)).mul hcomp
  refine hprod.congr_deriv ?_
  unfold chainX
  simp only [Function.comp_apply]
  push_cast
  ring

/-- Closed form of the iterated derivative of `F (α ρ⁻²)`. -/
theorem iteratedDeriv_comp_inv_sq (F : ℝ → ℝ)
    (hF : ∀ k : ℕ, Differentiable ℝ (iteratedDeriv k F)) (α : ℝ) (j : ℕ) :
    ∀ ρ : ℝ, 0 < ρ →
      iteratedDeriv j (fun x : ℝ => F (α * (x⁻¹) ^ 2)) ρ =
        ∑ k ∈ Finset.range (j + 1), chainCoeff j k * chainX F α j k ρ := by
  induction j with
  | zero =>
      intro ρ _
      simp [chainCoeff, chainX]
  | succ j ih =>
      intro ρ hρ
      rw [iteratedDeriv_succ]
      have hev : iteratedDeriv j (fun x : ℝ => F (α * (x⁻¹) ^ 2)) =ᶠ[nhds ρ]
          fun x => ∑ k ∈ Finset.range (j + 1), chainCoeff j k * chainX F α j k x := by
        filter_upwards [Ioi_mem_nhds hρ] with x hx
        exact ih x hx
      rw [hev.deriv_eq]
      have hs : HasDerivAt
          (fun x => ∑ k ∈ Finset.range (j + 1), chainCoeff j k * chainX F α j k x)
          (∑ k ∈ Finset.range (j + 1), chainCoeff j k *
            (-((j + 2 * k : ℕ) : ℝ) * chainX F α (j + 1) k ρ -
              2 * chainX F α (j + 1) (k + 1) ρ)) ρ := by
        have h := HasDerivAt.sum (u := Finset.range (j + 1)) (x := ρ)
          (A := fun k x => chainCoeff j k * chainX F α j k x)
          (A' := fun k => chainCoeff j k *
            (-((j + 2 * k : ℕ) : ℝ) * chainX F α (j + 1) k ρ -
              2 * chainX F α (j + 1) (k + 1) ρ))
          (fun k _ => (hasDerivAt_chainX F hF α j k ρ hρ.ne').const_mul (chainCoeff j k))
        rwa [Finset.sum_fn] at h
      rw [hs.deriv]
      exact chain_sum_shift j (fun k => chainX F α (j + 1) k ρ)

/-- Weighted bound: `u^k |(sinc^r)^{(k)}(u)| ≤ (L+2)^k r^k` for `k ≤ L ≤ r`. -/
theorem pow_mul_abs_iteratedDeriv_sinc_pow_le (L r k : ℕ) (hr : 1 ≤ r)
    (hk : k ≤ L) (hLr : L ≤ r) (u : ℝ) (hu : 0 ≤ u) :
    u ^ k * |iteratedDeriv k (fun u : ℝ => Real.sinc u ^ r) u| ≤
      ((L : ℝ) + 2) ^ k * (r : ℝ) ^ k := by
  have hB : (0 : ℝ) < (L : ℝ) + 2 := by positivity
  by_cases h : u ≤ (L : ℝ) + 2
  · exact mul_le_mul (pow_le_pow_left₀ hu h k) (abs_iteratedDeriv_sinc_pow_le r hr k u)
      (abs_nonneg _) (by positivity)
  · push_neg at h
    have hu' : 0 < u := by linarith
    have hu0 : u ≠ 0 := hu'.ne'
    have h1 := abs_iteratedDeriv_sinc_pow_tail L u hu' r hr k hk
    have hq : ((L : ℝ) + 2) / u ≤ 1 := (div_le_one hu').2 h.le
    have hq0 : 0 ≤ ((L : ℝ) + 2) / u := by positivity
    have h2 : (((L : ℝ) + 2) / u) ^ r ≤ (((L : ℝ) + 2) / u) ^ k :=
      pow_le_pow_of_le_one hq0 hq (by omega)
    calc u ^ k * |iteratedDeriv k (fun u : ℝ => Real.sinc u ^ r) u|
        ≤ u ^ k * ((r : ℝ) ^ k * (((L : ℝ) + 2) / u) ^ r) :=
          mul_le_mul_of_nonneg_left h1 (by positivity)
      _ ≤ u ^ k * ((r : ℝ) ^ k * (((L : ℝ) + 2) / u) ^ k) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left h2 (by positivity)) (by positivity)
      _ = ((L : ℝ) + 2) ^ k * (r : ℝ) ^ k := by
          rw [div_pow]
          field_simp

theorem differentiable_iteratedDeriv_sinc_pow (r k : ℕ) :
    Differentiable ℝ (iteratedDeriv k (fun u : ℝ => Real.sinc u ^ r)) :=
  ((contDiff_sinc_nat (k + 1)).pow r).differentiable_iteratedDeriv k
    (by exact_mod_cast Nat.lt_succ_self k)

/-- Estimate (5): for every `j` there is `C` with
`|(sinc(α ρ⁻²)^r)^{(j)}(ρ)| ≤ C r^j ρ^{-j}` for all `ρ > 0`, `α ≥ 0`, `j ≤ r`. -/
theorem abs_iteratedDeriv_sinc_pow_inv_sq_le (j : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (r : ℕ) (α ρ : ℝ), 1 ≤ r → j ≤ r → 0 ≤ α → 0 < ρ →
      |iteratedDeriv j (fun x : ℝ => Real.sinc (α * (x⁻¹) ^ 2) ^ r) ρ| ≤
        C * (r : ℝ) ^ j * (ρ⁻¹) ^ j := by
  refine ⟨∑ k ∈ Finset.range (j + 1), |chainCoeff j k| * ((j : ℝ) + 2) ^ k,
    Finset.sum_nonneg fun k _ => by positivity, ?_⟩
  intro r α ρ hr hjr hα hρ
  have hF := differentiable_iteratedDeriv_sinc_pow r
  have h : iteratedDeriv j (fun x : ℝ => Real.sinc (α * (x⁻¹) ^ 2) ^ r) ρ =
      ∑ k ∈ Finset.range (j + 1), chainCoeff j k *
        chainX (fun u : ℝ => Real.sinc u ^ r) α j k ρ :=
    iteratedDeriv_comp_inv_sq (fun u : ℝ => Real.sinc u ^ r) hF α j ρ hρ
  rw [h]
  have hρi : 0 < ρ⁻¹ := inv_pos.2 hρ
  have hu0 : 0 ≤ α * (ρ⁻¹) ^ 2 := by positivity
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.sum_mul, Finset.sum_mul]
  refine Finset.sum_le_sum fun k hk => ?_
  have hkj : k ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
  have hw := pow_mul_abs_iteratedDeriv_sinc_pow_le j r k hr hkj hjr _ hu0
  have hrk : (r : ℝ) ^ k ≤ (r : ℝ) ^ j :=
    pow_le_pow_right₀ (by exact_mod_cast hr) hkj
  have hX : |chainX (fun u : ℝ => Real.sinc u ^ r) α j k ρ| =
      (ρ⁻¹) ^ j * ((α * (ρ⁻¹) ^ 2) ^ k *
        |iteratedDeriv k (fun u : ℝ => Real.sinc u ^ r) (α * (ρ⁻¹) ^ 2)|) := by
    unfold chainX
    rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ α ^ k * (ρ⁻¹) ^ (j + 2 * k))]
    ring
  rw [abs_mul, hX]
  have hc : 0 ≤ |chainCoeff j k| := abs_nonneg _
  calc |chainCoeff j k| * ((ρ⁻¹) ^ j * ((α * (ρ⁻¹) ^ 2) ^ k *
          |iteratedDeriv k (fun u : ℝ => Real.sinc u ^ r) (α * (ρ⁻¹) ^ 2)|))
      ≤ |chainCoeff j k| * ((ρ⁻¹) ^ j * (((j : ℝ) + 2) ^ k * (r : ℝ) ^ k)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hw (by positivity)) hc
    _ ≤ |chainCoeff j k| * ((ρ⁻¹) ^ j * (((j : ℝ) + 2) ^ k * (r : ℝ) ^ j)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left hrk (by positivity)) (by positivity)) hc
    _ = |chainCoeff j k| * ((j : ℝ) + 2) ^ k * (r : ℝ) ^ j * (ρ⁻¹) ^ j := by ring

end ThreeTen
end DirichletDivisor

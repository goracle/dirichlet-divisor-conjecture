module

public import DirichletDivisor.ThreeTen.PDeriv
public import DirichletDivisor.ThreeTen.SincChain
public import DirichletDivisor.ThreeTen.RhoChain

set_option linter.style.whitespace false

@[expose] public section

/-!
# The global symbol in the `ρ`-coordinate: derivative bounds and smoothness

`symG α R ρ = P(ρ) · sinc(α ρ⁻²)^R` is `g̃_{α,R}` of
`notes/old_notes/3-10_global_symbol_rho_coordinate.md`.  This file proves

* `abs_iteratedDeriv_symG_le`: for `j ≤ R`,
  `|G^{(j)}(ρ)| ≤ C_j R^j (1+ρ)^4 (ρ⁻¹)^j` for **all** `ρ > 0`, `α ≥ 0`;
* `differentiableAt_iteratedDeriv_symG`: every `G^{(j)}` is differentiable at
  every `ρ > 0`, the hypothesis of `abs_iteratedDeriv_comp_r_le`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Pick one constant working for all orders `i ≤ j`. -/
theorem exists_uniform (Q : ℕ → ℝ → Prop)
    (hmono : ∀ i C C', C ≤ C' → Q i C → Q i C')
    (h : ∀ i, ∃ C, 0 ≤ C ∧ Q i C) (j : ℕ) :
    ∃ C, 0 ≤ C ∧ ∀ i ≤ j, Q i C := by
  choose Cf hC0 hQ using h
  refine ⟨∑ i ∈ Finset.range (j + 1), Cf i,
    Finset.sum_nonneg fun i _ => hC0 i, fun i hi => hmono i _ _ ?_ (hQ i)⟩
  exact Finset.single_le_sum (f := Cf) (fun k _ => hC0 k)
    (Finset.mem_range.2 (Nat.lt_succ_of_le hi))

/-- The sinc-power factor `H(ρ) = sinc(α ρ⁻²)^R`. -/
noncomputable abbrev symH (α : ℝ) (R : ℕ) : ℝ → ℝ :=
  fun x => Real.sinc (α * (x⁻¹) ^ 2) ^ R

/-- The transformed symbol `G = P · H`. -/
noncomputable abbrev symG (α : ℝ) (R : ℕ) : ℝ → ℝ := symP * symH α R

theorem contDiff_symP (n : ℕ) : ContDiff ℝ n symP := by
  show ContDiff ℝ n (fun x : ℝ => 2 * x ^ 5 / (1 + x ^ 2))
  refine (contDiff_const.mul (contDiff_id.pow 5)).div
    (contDiff_const.add (contDiff_id.pow 2)) ?_
  intro x
  show (1 : ℝ) + x ^ 2 ≠ 0
  positivity

theorem contDiffAt_symH (α : ℝ) (R n : ℕ) (x : ℝ) (hx : x ≠ 0) :
    ContDiffAt ℝ n (symH α R) x := by
  have hinv : ContDiffAt ℝ n (fun y : ℝ => y⁻¹) x :=
    ContDiffAt.inv (contDiffAt_id (𝕜 := ℝ) (x := x) (n := n)) hx
  have hpow : ContDiffAt ℝ n (fun y : ℝ => (y⁻¹) ^ 2) x := hinv.pow 2
  have hu : ContDiffAt ℝ n (fun x : ℝ => α * (x⁻¹) ^ 2) x :=
    contDiffAt_const.mul hpow
  have hs : ContDiffAt ℝ n Real.sinc ((fun x : ℝ => α * (x⁻¹) ^ 2) x) :=
    (contDiff_sinc_nat n).contDiffAt
  exact (hs.comp x hu).pow R

theorem differentiable_iteratedDeriv_symP (i : ℕ) :
    Differentiable ℝ (iteratedDeriv i symP) :=
  (contDiff_symP (i + 1)).differentiable_iteratedDeriv i
    (by exact_mod_cast Nat.lt_succ_self i)

theorem differentiableAt_iteratedDeriv_symH (α : ℝ) (R i : ℕ) (ρ : ℝ) (hρ : 0 < ρ) :
    DifferentiableAt ℝ (iteratedDeriv i (symH α R)) ρ := by
  have hF := differentiable_iteratedDeriv_sinc_pow R
  have hev : iteratedDeriv i (symH α R) =ᶠ[nhds ρ]
      fun x => ∑ k ∈ Finset.range (i + 1),
        chainCoeff i k * chainX (fun u : ℝ => Real.sinc u ^ R) α i k x := by
    filter_upwards [Ioi_mem_nhds hρ] with x hx
    exact iteratedDeriv_comp_inv_sq (fun u : ℝ => Real.sinc u ^ R) hF α i x hx
  have hs : HasDerivAt
      (fun x => ∑ k ∈ Finset.range (i + 1),
        chainCoeff i k * chainX (fun u : ℝ => Real.sinc u ^ R) α i k x)
      (∑ k ∈ Finset.range (i + 1), chainCoeff i k *
        (-((i + 2 * k : ℕ) : ℝ) *
            chainX (fun u : ℝ => Real.sinc u ^ R) α (i + 1) k ρ -
          2 * chainX (fun u : ℝ => Real.sinc u ^ R) α (i + 1) (k + 1) ρ)) ρ := by
    have h := HasDerivAt.sum (u := Finset.range (i + 1)) (x := ρ)
      (A := fun k x => chainCoeff i k *
        chainX (fun u : ℝ => Real.sinc u ^ R) α i k x)
      (A' := fun k => chainCoeff i k *
        (-((i + 2 * k : ℕ) : ℝ) *
            chainX (fun u : ℝ => Real.sinc u ^ R) α (i + 1) k ρ -
          2 * chainX (fun u : ℝ => Real.sinc u ^ R) α (i + 1) (k + 1) ρ))
      (fun k _ => (hasDerivAt_chainX (fun u : ℝ => Real.sinc u ^ R) hF α i k ρ
        hρ.ne').const_mul (chainCoeff i k))
    rwa [Finset.sum_fn] at h
  exact hs.differentiableAt.congr_of_eventuallyEq hev

theorem differentiableAt_iteratedDeriv_symG (α : ℝ) (R j : ℕ) (ρ : ℝ) (hρ : 0 < ρ) :
    DifferentiableAt ℝ (iteratedDeriv j (symG α R)) ρ := by
  have hev : iteratedDeriv j (symG α R) =ᶠ[nhds ρ]
      fun x => ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) *
        iteratedDeriv i symP x * iteratedDeriv (j - i) (symH α R) x := by
    filter_upwards [Ioi_mem_nhds hρ] with x hx
    exact iteratedDeriv_mul (contDiff_symP j).contDiffAt
      (contDiffAt_symH α R j x (Set.mem_Ioi.mp hx).ne')
  have hd : DifferentiableAt ℝ
      (fun x => ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) *
        iteratedDeriv i symP x * iteratedDeriv (j - i) (symH α R) x) ρ := by
    have h := DifferentiableAt.sum (u := Finset.range (j + 1)) (x := ρ)
      (A := fun i x => (j.choose i : ℝ) * iteratedDeriv i symP x *
        iteratedDeriv (j - i) (symH α R) x)
      (fun i _ => (((differentiable_iteratedDeriv_symP i) ρ).const_mul
        (j.choose i : ℝ)).mul (differentiableAt_iteratedDeriv_symH α R (j - i) ρ hρ))
    rwa [Finset.sum_fn] at h
  exact hd.congr_of_eventuallyEq hev

/-- **Estimate for `G^{(j)}`.**  For `j ≤ R`, all `α ≥ 0`, all `ρ > 0`:
`|G^{(j)}(ρ)| ≤ C_j R^j (1+ρ)^4 (ρ⁻¹)^j`. -/
theorem abs_iteratedDeriv_symG_le (j : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (R : ℕ) (α ρ : ℝ), 1 ≤ R → j ≤ R → 0 ≤ α → 0 < ρ →
      |iteratedDeriv j (symG α R) ρ| ≤
        C * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j) := by
  obtain ⟨CP, hCP0, hCP⟩ := exists_uniform
    (fun i C => ∀ ρ : ℝ, 0 < ρ →
      |iteratedDeriv i symP ρ| ≤ C * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ i))
    (fun i C C' hCC' h ρ hρ =>
      (h ρ hρ).trans (mul_le_mul_of_nonneg_right hCC' (by positivity)))
    abs_iteratedDeriv_symP_le j
  obtain ⟨CH, hCH0, hCH⟩ := exists_uniform
    (fun i C => ∀ (R : ℕ) (α ρ : ℝ), 1 ≤ R → i ≤ R → 0 ≤ α → 0 < ρ →
      |iteratedDeriv i (symH α R) ρ| ≤ C * (R : ℝ) ^ i * (ρ⁻¹) ^ i)
    (fun i C C' hCC' h R α ρ hR hiR hα hρ =>
      (h R α ρ hR hiR hα hρ).trans
        (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_right hCC' (by positivity)) (by positivity)))
    abs_iteratedDeriv_sinc_pow_inv_sq_le j
  refine ⟨CP * CH * 2 ^ j, by positivity, ?_⟩
  intro R α ρ hR hjR hα hρ
  rw [show symG α R = symP * symH α R from rfl,
    iteratedDeriv_mul (contDiff_symP j).contDiffAt
      (contDiffAt_symH α R j ρ hρ.ne')]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have hsum : ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) = 2 ^ j := by
    exact_mod_cast Nat.sum_range_choose j
  have hB : 0 ≤ (1 + ρ) ^ 4 * (ρ⁻¹) ^ j := by positivity
  calc ∑ i ∈ Finset.range (j + 1), |(j.choose i : ℝ) * iteratedDeriv i symP ρ *
          iteratedDeriv (j - i) (symH α R) ρ|
      ≤ ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) *
          (CP * CH * ((R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j))) := by
        refine Finset.sum_le_sum fun i hi => ?_
        have hiℓ : i ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
        rw [abs_mul, abs_mul, Nat.abs_cast]
        have h1 := hCP i hiℓ ρ hρ
        have h2 := hCH (j - i) (by omega) R α ρ hR (by omega) hα hρ
        have hc : (0 : ℝ) ≤ (j.choose i : ℝ) := Nat.cast_nonneg _
        have e : (ρ⁻¹) ^ i * (ρ⁻¹) ^ (j - i) = (ρ⁻¹) ^ j := by
          rw [← pow_add]
          congr 1
          omega
        have hR' : (R : ℝ) ^ (j - i) ≤ (R : ℝ) ^ j :=
          pow_le_pow_right₀ (by exact_mod_cast hR) (by omega)
        calc (j.choose i : ℝ) * |iteratedDeriv i symP ρ| *
              |iteratedDeriv (j - i) (symH α R) ρ|
            ≤ (j.choose i : ℝ) * (CP * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ i)) *
                (CH * (R : ℝ) ^ (j - i) * (ρ⁻¹) ^ (j - i)) :=
              mul_le_mul (mul_le_mul_of_nonneg_left h1 hc) h2 (abs_nonneg _)
                (by positivity)
          _ = (j.choose i : ℝ) * (CP * CH * ((R : ℝ) ^ (j - i) *
                ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j))) := by
              rw [← e]
              ring
          _ ≤ (j.choose i : ℝ) * (CP * CH * ((R : ℝ) ^ j *
                ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j))) :=
              mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_left
                  (mul_le_mul_of_nonneg_right hR' hB) (by positivity)) hc
    _ = CP * CH * 2 ^ j * (R : ℝ) ^ j * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ j) := by
        rw [← Finset.sum_mul, hsum]
        ring

end ThreeTen
end DirichletDivisor

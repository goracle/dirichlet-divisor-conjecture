module

public import DirichletDivisor.ThreeTen.FmRowBound
public import DirichletDivisor.ThreeTen.UniversalPhase
public import DirichletDivisor.ThreeTen.PairedEndpoints

set_option linter.style.whitespace false

@[expose] public section

/-!
# Pairing the first-order endpoint terms of the `±k` halves at an integer endpoint

At an integer endpoint `t = Y` the two halves of the `k`-th Poisson row have phases
`Fphase (nN) k = −nN/t − kt` and `phaseM (nN) k = kt − nN/t`, and since `kY ∈ ℤ`

  `e(Fphase(Y)) = e(phaseM(Y)) = e(−nN/Y)`        (`eF_Fphase_nat`, `eF_phaseM_nat`).

Their first-order Lemma A endpoint terms are `Φ/(2πi F'(Y))` with `F'(Y) = x − k` and
`x + k` respectively (`x = nN/Y²`).  Paired, they sum over `k` in closed form
(`paired_first_endpoint`):

  `Σ_{k ≥ 1} [Φ/(2πi(x − k)) + Φ/(2πi(x + k))] = Φ/(2πi) · (π cot πx − 1/x)`,  `x ∉ ℤ`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex

theorem eF_Fphase_nat (c : ℝ) (k Y : ℕ) :
    eF (Fphase c k) Y = Complex.exp (2 * Real.pi * I * ((-c / Y : ℝ) : ℂ)) := by
  have harg : 2 * (Real.pi : ℂ) * I * ((Fphase c k Y : ℝ) : ℂ)
      = 2 * Real.pi * I * ((-c / Y : ℝ) : ℂ) + ((-((k * Y : ℕ) : ℤ) : ℤ) : ℂ) * (2 * Real.pi * I) := by
    unfold Fphase
    push_cast
    ring
  unfold eF
  rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

theorem eF_phaseM_nat (c : ℝ) (k Y : ℕ) :
    eF (phaseM c k) Y = Complex.exp (2 * Real.pi * I * ((-c / Y : ℝ) : ℂ)) := by
  have harg : 2 * (Real.pi : ℂ) * I * ((phaseM c k Y : ℝ) : ℂ)
      = 2 * Real.pi * I * ((-c / Y : ℝ) : ℂ) + (((k * Y : ℕ) : ℤ) : ℂ) * (2 * Real.pi * I) := by
    unfold phaseM
    push_cast
    ring
  unfold eF
  rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- **Paired first-order endpoint sum.** -/
theorem paired_first_endpoint (Φ : ℂ) (x : ℝ) (hx : ∀ m : ℤ, x ≠ m) :
    HasSum (fun k : ℕ => Φ / (2 * Real.pi * I * ((x - (k + 1) : ℝ) : ℂ))
        + Φ / (2 * Real.pi * I * ((x + (k + 1) : ℝ) : ℂ)))
      (Φ / (2 * Real.pi * I)
        * ((Real.pi : ℂ) * Complex.cot ((Real.pi : ℂ) * x) - 1 / x)) := by
  have key := (hasSum_paired_inv (mem_integerComplement_of_real hx)).mul_left
    (Φ / (2 * Real.pi * I))
  convert key using 1
  funext k
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have h1 : (x : ℂ) - (k + 1) ≠ 0 := by
    have : x - (k + 1) ≠ 0 := by
      intro h0
      apply hx ((k : ℤ) + 1)
      push_cast
      linarith
    exact_mod_cast this
  have h2 : (x : ℂ) + (k + 1) ≠ 0 := by
    have : x + (k + 1) ≠ 0 := by
      intro h0
      apply hx (-((k : ℤ) + 1))
      push_cast
      linarith
    exact_mod_cast this
  have hI : (2 * (Real.pi : ℂ) * I) ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero hπ) Complex.I_ne_zero
  push_cast
  first
    | (field_simp; ring)
    | field_simp
    | (rw [div_mul_eq_mul_div, mul_add]; field_simp)

end ThreeTen
end DirichletDivisor

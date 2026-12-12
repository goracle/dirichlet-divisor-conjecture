module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

open Finset

namespace DirichletDivisor
namespace EndpointAlgebra

/-!
# Lemma-A endpoint coefficients at arbitrary order

This module formalises the *algebra* of the iterated-integration-by-parts endpoint
sequence, with no analysis in it at all.

The analytic situation it models: `Oscillatory.osc_ibp_iter` produces an endpoint
sequence from the recurrence

  `q 0 = A / (c₀ * F')`,   `q (j+1) = - (q j)' / (c₀ * F')`,   `c₀ = 2πi`,

and in the row decomposition of `RowSplit.row_integral_split` the two phases
`Fphase (nN) k = -nN/t - k*t` and `FmR (nN) k = k*t - nN/t` have derivatives

  `D₊ = x - k`,   `D₋ = x + k`,   `x(T) = nN/T²`,

so that `∂_T D₊ = ∂_T D₋ = x'` — the *same* function, independent of the sign.

The point of this module is that everything used in deriving the closed form of
`q j` is that single fact plus the Leibniz rule. So we work over an arbitrary field
with an arbitrary derivation, and the sign-independence of the coefficients becomes
a theorem rather than a computation: `Cf` below does not mention `D` at all.

Main results:

* `Q_eq_sum` : `Q j = ∑_{m < 2j+2} Cf j m * D⁻¹ ^ m`, for every `j`, with the
  coefficients given by the recurrence
  `Cf (j+1) (m+2) = (-(d (Cf j (m+1))) + m * d x * Cf j m) / c`.
* `Cf_eq_zero_of_le`, `Cf_eq_zero_of_gt` : the support is `j+1 ≤ m ≤ 2j+1`.
* `Q_add_eq_sum` : the paired form. One coefficient family, two evaluations —
  the algebraic content of the `Q_j^+ + Q_j^-` pairing.

Nothing here is order-restricted: `j` is arbitrary, not `j ≤ 7`.

Deliberately *not* in this module, and tracked in
`notes/3-10_endpoint_pairing_all_orders.md`:

* the bridge from `Q` to `Oscillatory.qA` (a change-of-variable statement);
* the lattice evaluator `S_m` and its cotangent closed form;
* the high-`α` row remainder (obligation O-HA);
* the transition-band subtraction.
-/

/-- A derivation on a field: additive, and satisfying the Leibniz rule.

We do not use `Derivation` from Mathlib, which carries module data we have no use
for here; this is the minimal interface the endpoint algebra needs. -/
structure FieldDeriv (F : Type*) [Field F] where
  /-- The underlying function. -/
  toFun : F → F
  /-- Additivity. -/
  map_add' : ∀ a b, toFun (a + b) = toFun a + toFun b
  /-- The Leibniz rule. -/
  leibniz' : ∀ a b, toFun (a * b) = toFun a * b + a * toFun b

namespace FieldDeriv

variable {F : Type*} [Field F]

instance : CoeFun (FieldDeriv F) (fun _ => F → F) := ⟨FieldDeriv.toFun⟩

@[simp] lemma map_add (d : FieldDeriv F) (a b : F) : d (a + b) = d a + d b :=
  d.map_add' a b

lemma leibniz (d : FieldDeriv F) (a b : F) : d (a * b) = d a * b + a * d b :=
  d.leibniz' a b

@[simp] lemma map_zero (d : FieldDeriv F) : d (0 : F) = 0 := by
  have hadd : d ((0 : F) + 0) = d (0 : F) + d (0 : F) := d.map_add' 0 0
  rw [add_zero] at hadd
  exact (self_eq_add_left.mp hadd)

@[simp] lemma map_one (d : FieldDeriv F) : d (1 : F) = 0 := by
  have hmul : d ((1 : F) * 1) = d (1 : F) * 1 + 1 * d (1 : F) := d.leibniz' 1 1
  simp only [mul_one, one_mul] at hmul
  exact (self_eq_add_left.mp hmul)

/-- Packaging as an additive monoid hom, so that `map_sum` is available. -/
def toAddMonoidHom (d : FieldDeriv F) : F →+ F where
  toFun := d
  map_zero' := d.map_zero
  map_add' := d.map_add

lemma map_sum (d : FieldDeriv F) {ι : Type*} (s : Finset ι) (f : ι → F) :
    d (∑ i ∈ s, f i) = ∑ i ∈ s, d (f i) :=
  _root_.map_sum d.toAddMonoidHom f s

@[simp] lemma map_neg (d : FieldDeriv F) (a : F) : d (-a) = -d a :=
  d.toAddMonoidHom.map_neg a

/-- The quotient rule in the only form we need. -/
lemma map_inv (d : FieldDeriv F) {a : F} (ha : a ≠ 0) :
    d a⁻¹ = -(d a) * (a⁻¹) ^ 2 := by
  have hmul : d (a * a⁻¹) = d a * a⁻¹ + a * d a⁻¹ := d.leibniz a a⁻¹
  rw [mul_inv_cancel₀ ha, d.map_one] at hmul
  have key : a * d a⁻¹ = -(d a * a⁻¹) := by linear_combination -hmul
  have hinv : a⁻¹ * a = 1 := inv_mul_cancel₀ ha
  calc d a⁻¹ = a⁻¹ * (a * d a⁻¹) := by rw [← mul_assoc, hinv, one_mul]
    _ = a⁻¹ * (-(d a * a⁻¹)) := by rw [key]
    _ = -(d a) * (a⁻¹) ^ 2 := by ring

/-- The power rule for inverse powers. The `m = 0` case is consistent: both sides
vanish, the right-hand side because of its factor `m`. -/
lemma map_inv_pow (d : FieldDeriv F) {a : F} (ha : a ≠ 0) (m : ℕ) :
    d ((a⁻¹) ^ m) = -(m : F) * d a * (a⁻¹) ^ (m + 1) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hsplit : (a⁻¹) ^ (m + 1) = (a⁻¹) ^ m * a⁻¹ := by ring
    rw [hsplit, d.leibniz, ih, d.map_inv ha]
    push_cast
    ring

end FieldDeriv

variable {F : Type*} [Field F]

/-- The Lemma-A coefficient family `C_{j,m}`.

`Cf d A x c j m` is the coefficient of `D⁻¹ ^ m` in the order-`j` endpoint term.
It is a function of the amplitude `A`, the phase-derivative profile `x`, and the
constant `c` only: **`D` does not appear**. That is the sign-independence. -/
def Cf (d : FieldDeriv F) (A x c : F) : ℕ → ℕ → F
  | 0, m => if m = 1 then A / c else 0
  | _ + 1, 0 => 0
  | _ + 1, 1 => 0
  | j + 1, p + 2 =>
      (-(d (Cf d A x c j (p + 1))) + (p : F) * d x * Cf d A x c j p) / c

/-- The Lemma-A endpoint sequence for one phase, whose derivative is `D`. -/
def Q (d : FieldDeriv F) (A D c : F) : ℕ → F
  | 0 => A / (c * D)
  | j + 1 => -(d (Q d A D c j)) / (c * D)

@[simp] lemma Cf_zero_right (d : FieldDeriv F) (A x c : F) (j : ℕ) :
    Cf d A x c j 0 = 0 := by
  cases j with
  | zero => simp [Cf]
  | succ j => simp [Cf]

/-- Lower end of the support: `Cf j m = 0` for `m ≤ j`. -/
lemma Cf_eq_zero_of_le (d : FieldDeriv F) (A x c : F) :
    ∀ j m : ℕ, m ≤ j → Cf d A x c j m = 0 := by
  intro j
  induction j with
  | zero =>
    intro m hm
    have hm0 : m = 0 := by omega
    subst hm0
    simp [Cf]
  | succ j ih =>
    intro m hm
    match m with
    | 0 => simp [Cf]
    | 1 => simp [Cf]
    | (p + 2) =>
      have hp1 : p + 1 ≤ j := by omega
      have hp0 : p ≤ j := by omega
      simp [Cf, ih (p + 1) hp1, ih p hp0]

/-- Upper end of the support: `Cf j m = 0` for `2j+2 ≤ m`. -/
lemma Cf_eq_zero_of_gt (d : FieldDeriv F) (A x c : F) :
    ∀ j m : ℕ, 2 * j + 2 ≤ m → Cf d A x c j m = 0 := by
  intro j
  induction j with
  | zero =>
    intro m hm
    have hne : m ≠ 1 := by omega
    simp [Cf, hne]
  | succ j ih =>
    intro m hm
    match m with
    | 0 => simp [Cf]
    | 1 => simp [Cf]
    | (p + 2) =>
      have hp1 : 2 * j + 2 ≤ p + 1 := by omega
      have hp0 : 2 * j + 2 ≤ p := by omega
      simp [Cf, ih (p + 1) hp1, ih p hp0]

/-- The support statement in the form it is quoted in the notes. -/
theorem Cf_support (d : FieldDeriv F) (A x c : F) (j m : ℕ)
    (hne : Cf d A x c j m ≠ 0) : j + 1 ≤ m ∧ m ≤ 2 * j + 1 := by
  constructor
  · by_contra hcon
    exact hne (Cf_eq_zero_of_le d A x c j m (by omega))
  · by_contra hcon
    exact hne (Cf_eq_zero_of_gt d A x c j m (by omega))

/-- The reindexing step: the order-`(j+1)` coefficient sum is what one gets by
differentiating the order-`j` sum and dividing by `c * D`.

The two boundary terms that the shift would otherwise leave behind both vanish —
`Cf j 0 = 0` at the bottom and `Cf j (2j+2) = 0` at the top — which is why the
range can stay `2j+2` wide on both sides. -/
lemma sum_shift (d : FieldDeriv F) (A x c D : F) (j : ℕ) :
    ∑ m ∈ range (2 * (j + 1) + 2), Cf d A x c (j + 1) m * (D⁻¹) ^ m
      = ∑ m ∈ range (2 * j + 2),
          (-(d (Cf d A x c j m)) / c * (D⁻¹) ^ (m + 1)
            + (m : F) * d x * Cf d A x c j m / c * (D⁻¹) ^ (m + 2)) := by
  have hn : 2 * (j + 1) + 2 = (2 * j + 2) + 1 + 1 := by ring
  rw [hn, Finset.sum_range_succ', Finset.sum_range_succ']
  simp only [Cf, pow_zero, mul_one, pow_one, zero_mul, add_zero]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_ |>.trans ?_
  · intro i _
    rfl
  -- split the combined summand, then shift the first piece by one
  rw [show (∑ i ∈ range (2 * j + 2),
        ((-(d (Cf d A x c j (i + 1))) + (i : F) * d x * Cf d A x c j i) / c
          * (D⁻¹) ^ (i + 2)))
      = (∑ i ∈ range (2 * j + 2),
          (-(d (Cf d A x c j (i + 1))) / c * (D⁻¹) ^ (i + 2)))
        + (∑ i ∈ range (2 * j + 2),
          ((i : F) * d x * Cf d A x c j i / c * (D⁻¹) ^ (i + 2))) from by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    field_simp
    ring]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_ |>.symm.trans ?_
  · intro i _
    rfl
  -- the shifted first piece equals the unshifted one
  have hshift :
      (∑ i ∈ range (2 * j + 2), (-(d (Cf d A x c j (i + 1))) / c * (D⁻¹) ^ (i + 2)))
        = ∑ m ∈ range (2 * j + 2), (-(d (Cf d A x c j m)) / c * (D⁻¹) ^ (m + 1)) := by
    set g : ℕ → F := fun m => -(d (Cf d A x c j m)) / c * (D⁻¹) ^ (m + 1) with hg
    have hbot : g 0 = 0 := by simp [hg]
    have htop : g (2 * j + 2) = 0 := by
      simp [hg, Cf_eq_zero_of_gt d A x c j (2 * j + 2) (by omega)]
    have h1 : ∑ i ∈ range (2 * j + 2 + 1), g i
        = (∑ i ∈ range (2 * j + 2), g (i + 1)) + g 0 := Finset.sum_range_succ' g _
    have h2 : ∑ i ∈ range (2 * j + 2 + 1), g i
        = (∑ i ∈ range (2 * j + 2), g i) + g (2 * j + 2) := Finset.sum_range_succ g _
    have hgoal : (∑ i ∈ range (2 * j + 2), g (i + 1)) = ∑ i ∈ range (2 * j + 2), g i := by
      rw [hbot, add_zero] at h1
      rw [htop, add_zero] at h2
      rw [← h1, h2]
    simpa [hg] using hgoal
  rw [hshift]

/-- **The expansion, at arbitrary order.**

The Lemma-A endpoint sequence is a finite Laurent polynomial in the phase
derivative, with coefficients that do not depend on which phase is being used. -/
theorem Q_eq_sum (d : FieldDeriv F) (A x D c : F) (hc : c ≠ 0) (hD : D ≠ 0)
    (hdD : d D = d x) :
    ∀ j : ℕ, Q d A D c j = ∑ m ∈ range (2 * j + 2), Cf d A x c j m * (D⁻¹) ^ m := by
  intro j
  induction j with
  | zero =>
    show A / (c * D) = _
    rw [show 2 * 0 + 2 = 1 + 1 from by ring, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_zero]
    simp [Cf]
    field_simp
  | succ j ih =>
    have hQ : Q d A D c (j + 1) = -(d (Q d A D c j)) / (c * D) := rfl
    have hder : d (Q d A D c j)
        = ∑ m ∈ range (2 * j + 2),
            (d (Cf d A x c j m) * (D⁻¹) ^ m
              - (m : F) * d x * Cf d A x c j m * (D⁻¹) ^ (m + 1)) := by
      rw [ih, d.map_sum]
      refine Finset.sum_congr rfl ?_
      intro m _
      rw [d.leibniz, d.map_inv_pow hD m, hdD]
      ring
    have hterm : Q d A D c (j + 1)
        = ∑ m ∈ range (2 * j + 2),
            (-(d (Cf d A x c j m)) / c * (D⁻¹) ^ (m + 1)
              + (m : F) * d x * Cf d A x c j m / c * (D⁻¹) ^ (m + 2)) := by
      rw [hQ, hder, ← Finset.sum_neg_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl ?_
      intro m _
      have hDinv : (D : F)⁻¹ * D = 1 := inv_mul_cancel₀ hD
      field_simp
      ring
    rw [hterm, sum_shift d A x c D j]

/-- **The paired form.**

Two phase derivatives with the same derivative — which is exactly the situation of
`D₊ = x - k` and `D₋ = x + k`, since `∂_T D₊ = ∂_T D₋ = x'` — share one coefficient
family. The pairing is therefore a sum of two evaluations of a single Laurent
polynomial, not two unrelated expansions.

This is the algebraic half of the all-order plus-pairing. The analytic half (that
the two rows enter with equal positive sign, and with the common endpoint phase
`e(-c/Y)`) is the content of `row_integral_split`, `gcol_poisson` and
`eF_Fphase_nat`, and is not formalised here. -/
theorem Q_add_eq_sum (d : FieldDeriv F) (A x Dp Dm c : F) (hc : c ≠ 0)
    (hDp : Dp ≠ 0) (hDm : Dm ≠ 0) (hdDp : d Dp = d x) (hdDm : d Dm = d x) (j : ℕ) :
    Q d A Dp c j + Q d A Dm c j
      = ∑ m ∈ range (2 * j + 2),
          Cf d A x c j m * ((Dp⁻¹) ^ m + (Dm⁻¹) ^ m) := by
  rw [Q_eq_sum d A x Dp c hc hDp hdDp j, Q_eq_sum d A x Dm c hc hDm hdDm j,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro m _
  ring

end EndpointAlgebra
end DirichletDivisor

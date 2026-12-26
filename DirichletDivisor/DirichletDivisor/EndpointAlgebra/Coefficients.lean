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

Everything used in deriving the closed form of `q j` is the Leibniz rule plus that
one fact, so we work over an arbitrary **commutative ring** with an arbitrary
derivation. Two deliberate choices make this usable rather than merely general:

* We never divide. The reciprocal of the phase derivative enters as an element `u`
  satisfying `hdu : d u = -(d x) * u ^ 2`, which is exactly the statement "`u` is
  the reciprocal of something whose derivative is `x'`" (`inv_satisfies_hdu` derives
  it in a field). The constant `1/c₀` enters as an element `v`. So there are no
  `field_simp` steps anywhere, only `ring`.
* A commutative ring, not a field, because the ring this has to be instantiated at
  is a ring of *functions* — `ℝ → ℂ` and its smooth subring, where `d = deriv`
  lives. Function rings have zero divisors and are never fields, so a
  field-based version could not be connected to `osc_ibp_iter` at all.

The sign-independence of the coefficients is then true by construction: `Cf` takes
`A`, `x` and `v`, and **does not mention `u`**. Both `u₊ = 1/(x-k)` and
`u₋ = 1/(x+k)` satisfy the same `hdu`, since both denominators have derivative `x'`,
so they share one coefficient family.

Main results:

* `Q_eq_sum` : `Q j = ∑_{m < 2j+2} Cf j m * u ^ m`, for every `j`.
* `Cf_eq_zero_of_le`, `Cf_eq_zero_of_gt`, `Cf_support` : the support is
  `j+1 ≤ m ≤ 2j+1`.
* `Q_add_eq_sum` : the paired form. One coefficient family, two evaluations —
  the algebraic content of the `Q_j^+ + Q_j^-` pairing.

Nothing here is order-restricted: `j` is arbitrary, not `j ≤ 7`.

Deliberately *not* in this module, and tracked in
`notes/old_notes/3-10_endpoint_pairing_all_orders.md`: the high-`α` row remainder
(obligation O-HA) and the transition-band subtraction. The change of variable
taking this sequence to the incomplete-chirp coefficients `B_j` is in
`EndpointAlgebra.ChangeOfVar`; the lattice evaluation of the endpoint sum is in
`EndpointAlgebra.Lattice`.
-/

/-- A derivation on a commutative ring: additive, and satisfying the Leibniz rule.

We do not use `Derivation` from Mathlib, which carries module data we have no use
for here; this is the minimal interface the endpoint algebra needs. -/
structure RingDeriv (F : Type*) [CommRing F] where
  /-- The underlying function. -/
  toFun : F → F
  /-- Additivity. -/
  map_add' : ∀ a b, toFun (a + b) = toFun a + toFun b
  /-- The Leibniz rule. -/
  leibniz' : ∀ a b, toFun (a * b) = toFun a * b + a * toFun b

namespace RingDeriv

variable {F : Type*} [CommRing F]

instance : CoeFun (RingDeriv F) (fun _ => F → F) := ⟨RingDeriv.toFun⟩

@[simp] lemma map_add (d : RingDeriv F) (a b : F) : d (a + b) = d a + d b :=
  d.map_add' a b

lemma leibniz (d : RingDeriv F) (a b : F) : d (a * b) = d a * b + a * d b :=
  d.leibniz' a b

@[simp] lemma map_zero (d : RingDeriv F) : d (0 : F) = 0 := by
  have hadd : d ((0 : F) + 0) = d (0 : F) + d (0 : F) := d.map_add' 0 0
  rw [add_zero] at hadd
  linear_combination -hadd

@[simp] lemma map_one (d : RingDeriv F) : d (1 : F) = 0 := by
  have hmul : d ((1 : F) * 1) = d (1 : F) * 1 + 1 * d (1 : F) := d.leibniz' 1 1
  simp only [mul_one, one_mul] at hmul
  linear_combination -hmul

/-- Packaging as an additive monoid hom, so that `map_sum` is available. -/
def toAddMonoidHom (d : RingDeriv F) : F →+ F where
  toFun := d
  map_zero' := d.map_zero
  map_add' := d.map_add

lemma map_sum (d : RingDeriv F) {ι : Type*} (s : Finset ι) (f : ι → F) :
    d (∑ i ∈ s, f i) = ∑ i ∈ s, d (f i) :=
  _root_.map_sum d.toAddMonoidHom f s

@[simp] lemma map_neg (d : RingDeriv F) (a : F) : d (-a) = -d a :=
  d.toAddMonoidHom.map_neg a

/-- The quotient rule, without division: if `u` is a two-sided inverse of `a` then
`d u = -(d a) * u ^ 2`. -/
lemma map_inv_of_mul_eq_one (d : RingDeriv F) {a u : F} (hu : u * a = 1) :
    d u = -(d a) * u ^ 2 := by
  have hmul : d (u * a) = d u * a + u * d a := d.leibniz u a
  rw [hu, d.map_one] at hmul
  have hstep : d u * a = -(u * d a) := by linear_combination -hmul
  calc d u = d u * (u * a) := by rw [hu, mul_one]
    _ = u * (d u * a) := by ring
    _ = u * (-(u * d a)) := by rw [hstep]
    _ = -(d a) * u ^ 2 := by ring

/-- The power rule for powers of `u`, from `hdu` alone. The `m = 0` case is
consistent: both sides vanish, the right-hand side because of its factor `m`. -/
lemma map_pow_of_hdu (d : RingDeriv F) {x u : F} (hdu : d u = -(d x) * u ^ 2)
    (m : ℕ) : d (u ^ m) = -(m : F) * d x * u ^ (m + 1) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hsplit : u ^ (m + 1) = u ^ m * u := by ring
    rw [hsplit, d.leibniz, ih, hdu]
    push_cast
    ring

/-- A derivation kills natural-number casts. -/
lemma map_natCast (d : RingDeriv F) (n : ℕ) : d (n : F) = 0 := by
  induction n with
  | zero =>
      rw [Nat.cast_zero]
      exact d.map_zero
  | succ n ih =>
      rw [Nat.cast_succ, d.map_add, ih, d.map_one, add_zero]

/-- A derivation kills every power of an element it kills. -/
lemma map_pow_of_map_zero (d : RingDeriv F) {a : F}
    (ha : d a = 0) (n : ℕ) : d (a ^ n) = 0 := by
  induction n with
  | zero =>
      rw [pow_zero]
      exact d.map_one
  | succ n ih =>
      rw [pow_succ, d.leibniz, ih, ha]
      simp

end RingDeriv

section CentralCorrection

variable {F : Type*} [CommRing F]

/-- The odd double factorial (2n - 1)!!, with (-1)!! = 1. -/
def oddDoubleFactorial : ℕ → ℕ
  | 0 => 1
  | n + 1 => (2 * n + 1) * oddDoubleFactorial n

@[simp] lemma oddDoubleFactorial_zero : oddDoubleFactorial 0 = 1 := rfl

@[simp] lemma oddDoubleFactorial_succ (n : ℕ) :
    oddDoubleFactorial (n + 1) =
      (2 * n + 1) * oddDoubleFactorial n := rfl

/-- The coefficient of u^(2(i+1)) in the order-j saddle correction.
Here u represents the reciprocal of the nonresonant endpoint coordinate. -/
def centralCorrectionTerm (g : ℕ → F) (u : F) (j i : ℕ) : F :=
  (-1 : F) ^ i * (oddDoubleFactorial (i + 1) : F) *
    g (j - (i + 1)) * u ^ (2 * (i + 1))

/-- The explicit finite central correction
Σ_{i<j} (-1)^i (2i+1)!! g_(j-i-1) u^(2i+2). -/
def centralCorrection (g : ℕ → F) (u : F) (j : ℕ) : F :=
  ∑ i ∈ Finset.range j, centralCorrectionTerm g u j i

/-- The central correction satisfies the same peel recurrence as the
difference between the divided-difference tower and the ordinary operator
tower. This is the all-order double-factorial identity, stated in a form
that works in any commutative ring with a derivation. The hypotheses say
that x is the coordinate (d x = 1), u is its reciprocal
(d u = -u²), and the saddle values g j are constants. -/
theorem centralCorrection_succ
    (d : RingDeriv F) (x u : F) (g : ℕ → F)
    (hdx : d x = 1)
    (hdu : d u = -(d x) * u ^ 2)
    (hg : ∀ j, d (g j) = 0) (j : ℕ) :
    d (centralCorrection g u j * u) + g j * u ^ 2 =
      centralCorrection g u (j + 1) := by
  have hminus : d (-1 : F) = 0 := by
    rw [d.map_neg, d.map_one]
    simp
  have hcoeff (i : ℕ) :
      d ((-1 : F) ^ i * (oddDoubleFactorial (i + 1) : F) *
        g (j - (i + 1))) = 0 := by
    rw [d.leibniz, d.leibniz,
      d.map_pow_of_map_zero hminus i,
      d.map_natCast, hg]
    simp
  have hderivTerm (i : ℕ) :
      d (centralCorrectionTerm g u j i * u) =
        ((-1 : F) ^ i * (oddDoubleFactorial (i + 1) : F) *
          g (j - (i + 1))) *
          (-((2 * (i + 1) + 1 : ℕ) : F) *
            u ^ (2 * (i + 1) + 2)) := by
    have hpower :
        centralCorrectionTerm g u j i * u =
          ((-1 : F) ^ i * (oddDoubleFactorial (i + 1) : F) *
            g (j - (i + 1))) *
            u ^ (2 * (i + 1) + 1) := by
      simp [centralCorrectionTerm, pow_succ, mul_assoc]
    rw [hpower, d.leibniz, hcoeff i, zero_mul,
      d.map_pow_of_hdu hdu (2 * (i + 1) + 1), hdx]
    push_cast
    ring
  have hsumMul :
      centralCorrection g u j * u =
        ∑ i ∈ Finset.range j, centralCorrectionTerm g u j i * u := by
    simp [centralCorrection, Finset.sum_mul]
  have hderiv :
      d (centralCorrection g u j * u) =
        ∑ i ∈ Finset.range j,
          d (centralCorrectionTerm g u j i * u) := by
    rw [hsumMul, d.map_sum]
  have hshift (i : ℕ) :
      centralCorrectionTerm g u (j + 1) (i + 1) =
        d (centralCorrectionTerm g u j i * u) := by
    rw [hderivTerm]
    unfold centralCorrectionTerm
    have hidx : j + 1 - ((i + 1) + 1) = j - (i + 1) := by omega
    have hdouble :
        oddDoubleFactorial ((i + 1) + 1) =
          (2 * (i + 1) + 1) * oddDoubleFactorial (i + 1) := by
      simpa [Nat.add_assoc] using oddDoubleFactorial_succ (i + 1)
    have hexp : 2 * ((i + 1) + 1) = 2 * (i + 1) + 2 := by omega
    rw [hidx, hdouble, hexp, pow_succ]
    push_cast
    ring
  have hsplit :
      centralCorrection g u (j + 1) =
        (∑ i ∈ Finset.range j,
          centralCorrectionTerm g u (j + 1) (i + 1)) +
          g j * u ^ 2 := by
    unfold centralCorrection
    calc
      (∑ i ∈ Finset.range (j + 1),
          centralCorrectionTerm g u (j + 1) i) =
        (∑ i ∈ Finset.range j,
          centralCorrectionTerm g u (j + 1) (i + 1)) +
            centralCorrectionTerm g u (j + 1) 0 :=
        Finset.sum_range_succ' _ _
      _ = _ := by
        simp [centralCorrectionTerm, oddDoubleFactorial]
  calc
    d (centralCorrection g u j * u) + g j * u ^ 2
        = (∑ i ∈ Finset.range j,
            centralCorrectionTerm g u (j + 1) (i + 1)) +
              g j * u ^ 2 := by
          rw [hderiv]
          apply congrArg (fun z : F => z + g j * u ^ 2)
          apply Finset.sum_congr rfl
          intro i hi
          exact (hshift i).symm
    _ = centralCorrection g u (j + 1) := hsplit.symm

end CentralCorrection

section Field

variable {F : Type*} [Field F]

/-- In a field, `u = D⁻¹` satisfies the hypothesis `hdu` as soon as `d D = d x`.

This is the bridge back to the familiar reading: `hdu` says exactly that `u` is the
reciprocal of a phase derivative whose own derivative is `x'`. Both `D₊ = x - k`
and `D₋ = x + k` qualify. -/
lemma inv_satisfies_hdu (d : RingDeriv F) {x D : F} (hD : D ≠ 0)
    (hdD : d D = d x) : d (D⁻¹) = -(d x) * (D⁻¹) ^ 2 := by
  rw [← hdD]
  exact d.map_inv_of_mul_eq_one (inv_mul_cancel₀ hD)

end Field

variable {F : Type*} [CommRing F]

/-- The Lemma-A coefficient family `C_{j,m}`.

`Cf d A x v j m` is the coefficient of `u ^ m` in the order-`j` endpoint term, with
`v` standing for `1/c₀`. It is a function of the amplitude `A`, the phase-derivative
profile `x`, and `v` only: **`u` does not appear**. That is the
sign-independence. -/
def Cf (d : RingDeriv F) (A x v : F) : ℕ → ℕ → F
  | 0, m => if m = 1 then A * v else 0
  | _ + 1, 0 => 0
  | _ + 1, 1 => 0
  | j + 1, p + 2 =>
      (-(d (Cf d A x v j (p + 1))) + (p : F) * d x * Cf d A x v j p) * v

/-- The Lemma-A endpoint sequence, for a phase derivative with reciprocal `u`. -/
def Q (d : RingDeriv F) (A v u : F) : ℕ → F
  | 0 => A * v * u
  | j + 1 => -(d (Q d A v u j)) * v * u

@[simp] lemma Cf_zero_zero (d : RingDeriv F) (A x v : F) (m : ℕ) :
    Cf d A x v 0 m = if m = 1 then A * v else 0 := rfl

@[simp] lemma Cf_succ_zero (d : RingDeriv F) (A x v : F) (j : ℕ) :
    Cf d A x v (j + 1) 0 = 0 := rfl

@[simp] lemma Cf_succ_one (d : RingDeriv F) (A x v : F) (j : ℕ) :
    Cf d A x v (j + 1) 1 = 0 := rfl

lemma Cf_succ_succ (d : RingDeriv F) (A x v : F) (j p : ℕ) :
    Cf d A x v (j + 1) (p + 2)
      = (-(d (Cf d A x v j (p + 1))) + (p : F) * d x * Cf d A x v j p) * v := rfl

@[simp] lemma Cf_right_zero (d : RingDeriv F) (A x v : F) (j : ℕ) :
    Cf d A x v j 0 = 0 := by
  cases j with
  | zero => simp
  | succ j => simp

lemma Q_zero (d : RingDeriv F) (A v u : F) : Q d A v u 0 = A * v * u := rfl

lemma Q_succ (d : RingDeriv F) (A v u : F) (j : ℕ) :
    Q d A v u (j + 1) = -(d (Q d A v u j)) * v * u := rfl

/-- Lower end of the support: `Cf j m = 0` for `m ≤ j`. -/
lemma Cf_eq_zero_of_le (d : RingDeriv F) (A x v : F) :
    ∀ j m : ℕ, m ≤ j → Cf d A x v j m = 0 := by
  intro j
  induction j with
  | zero =>
    intro m hm
    have hm0 : m = 0 := by omega
    subst hm0
    simp
  | succ j ih =>
    intro m hm
    match m with
    | 0 => simp
    | 1 => simp
    | (p + 2) =>
      have hp1 : p + 1 ≤ j := by omega
      have hp0 : p ≤ j := by omega
      rw [Cf_succ_succ, ih (p + 1) hp1, ih p hp0]
      simp

/-- Upper end of the support: `Cf j m = 0` for `2j+2 ≤ m`. -/
lemma Cf_eq_zero_of_gt (d : RingDeriv F) (A x v : F) :
    ∀ j m : ℕ, 2 * j + 2 ≤ m → Cf d A x v j m = 0 := by
  intro j
  induction j with
  | zero =>
    intro m hm
    have hne : m ≠ 1 := by omega
    simp [hne]
  | succ j ih =>
    intro m hm
    match m with
    | 0 => simp
    | 1 => simp
    | (p + 2) =>
      have hp1 : 2 * j + 2 ≤ p + 1 := by omega
      have hp0 : 2 * j + 2 ≤ p := by omega
      rw [Cf_succ_succ, ih (p + 1) hp1, ih p hp0]
      simp

/-- The support statement in the form it is quoted in the notes. -/
theorem Cf_support (d : RingDeriv F) (A x v : F) (j m : ℕ)
    (hne : Cf d A x v j m ≠ 0) : j + 1 ≤ m ∧ m ≤ 2 * j + 1 := by
  refine ⟨?_, ?_⟩
  · by_contra hcon
    exact hne (Cf_eq_zero_of_le d A x v j m (by omega))
  · by_contra hcon
    exact hne (Cf_eq_zero_of_gt d A x v j m (by omega))

/-- The reindexing step.

Differentiating the order-`j` sum and multiplying by `v * u` shifts every term by
one or two places. Collecting the coefficient of `u ^ M` gives the `Cf` recurrence,
and the range can stay `2j+2` wide on both sides because the two terms the shift
would otherwise leave behind both vanish: `Cf j 0 = 0` at the bottom and
`Cf j (2j+2) = 0` at the top. -/
lemma sum_shift (d : RingDeriv F) (A x v u : F) (j : ℕ) :
    ∑ m ∈ range (2 * (j + 1) + 2), Cf d A x v (j + 1) m * u ^ m
      = ∑ m ∈ range (2 * j + 2),
          (-(d (Cf d A x v j m)) * v * u ^ (m + 1)
            + (m : F) * d x * Cf d A x v j m * v * u ^ (m + 2)) := by
  set lo : ℕ → F := fun m => -(d (Cf d A x v j m)) * v * u ^ (m + 1) with hlo
  set hi : ℕ → F := fun m => (m : F) * d x * Cf d A x v j m * v * u ^ (m + 2)
    with hhi
  -- Step 1: peel the two vanishing bottom terms of the left-hand sum.
  have hrange : 2 * (j + 1) + 2 = (2 * j + 2) + 1 + 1 := by omega
  have step1 : ∑ m ∈ range (2 * (j + 1) + 2), Cf d A x v (j + 1) m * u ^ m
      = ∑ i ∈ range (2 * j + 2), Cf d A x v (j + 1) (i + 2) * u ^ (i + 2) := by
    rw [hrange, Finset.sum_range_succ', Finset.sum_range_succ']
    simp
  -- Step 2: expand the recurrence and split the summand.
  have step2 : ∑ i ∈ range (2 * j + 2), Cf d A x v (j + 1) (i + 2) * u ^ (i + 2)
      = (∑ i ∈ range (2 * j + 2), lo (i + 1)) + ∑ i ∈ range (2 * j + 2), hi i := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [Cf_succ_succ]
    simp only [hlo, hhi]
    ring
  -- Step 3: the shifted first piece equals the unshifted one, because both the
  -- term that enters and the term that leaves are zero.
  have hbot : lo 0 = 0 := by simp [hlo]
  have htop : lo (2 * j + 2) = 0 := by
    simp [hlo, Cf_eq_zero_of_gt d A x v j (2 * j + 2) (by omega)]
  have hsplit1 : ∑ i ∈ range ((2 * j + 2) + 1), lo i
      = (∑ i ∈ range (2 * j + 2), lo (i + 1)) + lo 0 :=
    Finset.sum_range_succ' lo (2 * j + 2)
  have hsplit2 : ∑ i ∈ range ((2 * j + 2) + 1), lo i
      = (∑ i ∈ range (2 * j + 2), lo i) + lo (2 * j + 2) :=
    Finset.sum_range_succ lo (2 * j + 2)
  have step3 : (∑ i ∈ range (2 * j + 2), lo (i + 1))
      = ∑ i ∈ range (2 * j + 2), lo i := by
    rw [hbot, add_zero] at hsplit1
    rw [htop, add_zero] at hsplit2
    rw [← hsplit1, hsplit2]
  rw [step1, step2, step3, ← Finset.sum_add_distrib]

/-- **The expansion, at arbitrary order.**

The Lemma-A endpoint sequence is a finite polynomial in the reciprocal `u` of the
phase derivative, with coefficients that do not depend on which phase is used. -/
theorem Q_eq_sum (d : RingDeriv F) (A x v u : F) (hdu : d u = -(d x) * u ^ 2) :
    ∀ j : ℕ, Q d A v u j = ∑ m ∈ range (2 * j + 2), Cf d A x v j m * u ^ m := by
  intro j
  induction j with
  | zero =>
    rw [Q_zero, show 2 * 0 + 2 = 1 + 1 from by norm_num, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_zero]
    simp only [Cf_right_zero, Cf_zero_zero, if_pos, pow_one, zero_mul, zero_add]
  | succ j ih =>
    have hder : d (Q d A v u j)
        = ∑ m ∈ range (2 * j + 2),
            (d (Cf d A x v j m) * u ^ m
              - (m : F) * d x * Cf d A x v j m * u ^ (m + 1)) := by
      rw [ih, d.map_sum]
      refine Finset.sum_congr rfl ?_
      intro m _
      rw [d.leibniz, d.map_pow_of_hdu hdu m]
      ring
    have hterm : Q d A v u (j + 1)
        = ∑ m ∈ range (2 * j + 2),
            (-(d (Cf d A x v j m)) * v * u ^ (m + 1)
              + (m : F) * d x * Cf d A x v j m * v * u ^ (m + 2)) := by
      rw [Q_succ, hder]
      have hfac : ∀ S : F, -S * v * u = (-(v * u)) * S := by
        intro S
        ring
      rw [hfac, Finset.mul_sum]
      refine Finset.sum_congr rfl ?_
      intro m _
      ring
    rw [hterm, ← sum_shift d A x v u j]

/-- **The paired form.**

Two reciprocals satisfying the same `hdu` — which is exactly the situation of
`u₊ = 1/(x-k)` and `u₋ = 1/(x+k)`, since `∂_T D₊ = ∂_T D₋ = x'` — share one
coefficient family. The pairing is therefore a sum of two evaluations of a single
polynomial, not two unrelated expansions.

This is the algebraic half of the all-order plus-pairing. The analytic half — that
the two rows enter with equal positive sign, and with the common endpoint phase
`e(-c/Y)` — is the content of `row_integral_split`, `gcol_poisson` and
`eF_Fphase_nat`, and is not formalised here. -/
theorem Q_add_eq_sum (d : RingDeriv F) (A x v up um : F)
    (hup : d up = -(d x) * up ^ 2) (hum : d um = -(d x) * um ^ 2) (j : ℕ) :
    Q d A v up j + Q d A v um j
      = ∑ m ∈ range (2 * j + 2), Cf d A x v j m * (up ^ m + um ^ m) := by
  rw [Q_eq_sum d A x v up hup j, Q_eq_sum d A x v um hum j,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro m _
  ring

end EndpointAlgebra
end DirichletDivisor

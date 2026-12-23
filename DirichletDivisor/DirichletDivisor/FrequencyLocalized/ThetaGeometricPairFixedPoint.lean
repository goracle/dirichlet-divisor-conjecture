module

public import DirichletDivisor.FrequencyLocalized.FixedPointUnitPhase
public import DirichletDivisor.FrequencyLocalized.ThetaZeroLeaf
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteStep
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteRecursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Division-free binary fixed-point evaluation of a geometric theta leaf

The zero-quadratic theta sum is a finite geometric power sum. Rather than
divide by unitPhase z - 1 (which becomes small for small rational z), this
module sets up a binary doubling evaluator for the pair

  (u^n, 1 + u + ... + u^(n-1)).

For n=2m, the exact update is
  (p,s) |-> (p^2, s(1+p));
for n=2m+1, append one final phase:
  (p,s) |-> (p^2 u, s(1+p)+p^2).

The fixed-point version uses only rounded Gaussian products and exact
Gaussian additions. In particular it has no division-by-small-denominator
failure mode and the recursion depth is logarithmic in n.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One and zero represented at scale p. -/
def thetaGeomOneFx (p : ℕ) : GFx := ⟨(2 : ℤ) ^ p, 0⟩

/-- The fixed-point pair consisting of a power and its geometric partial sum. -/
structure ThetaGeometricPairFx where
  power : GFx
  sum : GFx

/-- Double a fixed-point geometric pair. -/
def thetaGeometricPairFxDouble (p : ℕ) (a : ThetaGeometricPairFx) :
    ThetaGeometricPairFx :=
  ⟨GFx.mulR p a.power a.power,
    GFx.mulR p a.sum (GFx.add (thetaGeomOneFx p) a.power)⟩

/-- Append one more phase after doubling. -/
def thetaGeometricPairFxOdd (p : ℕ) (unit : GFx)
    (doubled : ThetaGeometricPairFx) : ThetaGeometricPairFx :=
  ⟨GFx.mulR p doubled.power unit,
    GFx.add doubled.sum doubled.power⟩

/-- Binary fixed-point geometric pair, with at most logarithmically many
recursive levels. -/
noncomputable def thetaGeometricPairFx
    (p : ℕ) (unit : GFx) : ℕ → ThetaGeometricPairFx
  | 0 => ⟨thetaGeomOneFx p, GFx.gzero⟩
  | n + 1 =>
      let half := thetaGeometricPairFx p unit ((n + 1) / 2)
      let doubled := thetaGeometricPairFxDouble p half
      if (n + 1) % 2 = 0 then doubled
      else thetaGeometricPairFxOdd p unit doubled
termination_by n => n
decreasing_by
  exact Nat.div_lt_self (by omega) (by omega)

/-- Exact complex counterpart of the fixed-point pair. -/
noncomputable def thetaGeometricPairExact (z : ℝ) (n : ℕ) : ℂ × ℂ :=
  (unitPhase z ^ n, thetaSum n z 0)

/-- Exact even-length doubling identity, valid also at z=0. -/
theorem thetaGeometricPairExact_double (m : ℕ) (z : ℝ) :
    thetaGeometricPairExact z (2 * m) =
      (unitPhase z ^ m * unitPhase z ^ m,
        thetaSum m z 0 * (1 + unitPhase z ^ m)) := by
  apply Prod.ext
  · change unitPhase z ^ (2 * m) =
      unitPhase z ^ m * unitPhase z ^ m
    rw [show 2 * m = m * 2 by omega, pow_mul, pow_two]
  · change thetaSum (2 * m) z 0 =
      thetaSum m z 0 * (1 + unitPhase z ^ m)
    exact thetaSum_zero_double m z

/-- Exact odd-length update, valid also at z=0. -/
theorem thetaGeometricPairExact_odd (m : ℕ) (z : ℝ) :
    thetaGeometricPairExact z (2 * m + 1) =
      (unitPhase z ^ (2 * m) * unitPhase z,
        thetaSum (2 * m) z 0 + unitPhase z ^ (2 * m)) := by
  apply Prod.ext
  · change unitPhase z ^ (2 * m + 1) =
      unitPhase z ^ (2 * m) * unitPhase z
    rw [pow_succ]
  · change thetaSum (2 * m + 1) z 0 =
      thetaSum (2 * m) z 0 + unitPhase z ^ (2 * m)
    exact thetaSum_zero_odd m z

/-- The exact phase has unit magnitude, the key stability input for the
binary power/sum error recurrence. -/
theorem thetaGeomExactPhase_norm (z : ℝ) :
    ‖unitPhase z‖ = 1 := unitPhase_norm z

/-- Exact square relation used by both binary branches. -/
theorem thetaGeomExactPhase_pow_double (z : ℝ) (m : ℕ) :
    unitPhase z ^ (2 * m) =
      unitPhase z ^ m * unitPhase z ^ m := by
  rw [show 2 * m = m * 2 by omega, pow_mul, pow_two]


/-- The fixed-point representation of one. -/
theorem thetaGeomOneFx_val (p : ℕ) :
    GFx.val p (thetaGeomOneFx p) = 1 := by
  apply Complex.ext <;>
    simp [GFx.val, thetaGeomOneFx,
      div_self (by positivity : (2 : ℝ) ^ p ≠ 0)]

/-- The certified rational phase error, specialized to output precision q+2. -/
noncomputable def thetaRatUnitPhaseError (q P : ℕ) : ℝ :=
  (18 * (((q + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (q + 2) +
    (1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P) *
      Real.exp (1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P)

theorem thetaRatUnitPhaseError_nonneg (q P : ℕ) :
    0 ≤ thetaRatUnitPhaseError q P := by
  unfold thetaRatUnitPhaseError
  positivity

/-- Recursive error envelope for the power and partial-sum components
of the binary geometric evaluator. -/
noncomputable def thetaGeometricPairFxError (γ : ℝ) (p : ℕ) :
    ℕ → ℝ × ℝ
  | 0 => (0, 0)
  | n + 1 =>
      let m : ℕ := (n + 1) / 2
      let ep := (thetaGeometricPairFxError γ p m).1
      let es := (thetaGeometricPairFxError γ p m).2
      let δ : ℝ := 1 / 2 ^ p
      let ep2 := ep * (2 + ep) + δ
      let es2 := es * (2 + ep) + (m : ℝ) * ep + δ
      if (n + 1) % 2 = 0 then (ep2, es2)
      else (ep2 * (1 + γ) + γ + δ, es2 + ep2)
termination_by n => n
decreasing_by
  exact Nat.div_lt_self (by omega) (by omega)

/-- One-step equation for the pair-error recurrence. -/
theorem thetaGeometricPairFxError_succ (γ : ℝ) (p n : ℕ) :
    thetaGeometricPairFxError γ p (n + 1) =
      let m : ℕ := (n + 1) / 2
      let ep := (thetaGeometricPairFxError γ p m).1
      let es := (thetaGeometricPairFxError γ p m).2
      let δ : ℝ := 1 / 2 ^ p
      let ep2 := ep * (2 + ep) + δ
      let es2 := es * (2 + ep) + (m : ℝ) * ep + δ
      if (n + 1) % 2 = 0 then (ep2, es2)
      else (ep2 * (1 + γ) + γ + δ, es2 + ep2) := by
  simp [thetaGeometricPairFxError]

/-- Both components of the binary geometric error recurrence are
nonnegative when the phase error envelope is nonnegative. -/
theorem thetaGeometricPairFxError_nonneg (γ : ℝ) (p : ℕ)
    (hγ : 0 ≤ γ) :
    ∀ n, 0 ≤ (thetaGeometricPairFxError γ p n).1 ∧
      0 ≤ (thetaGeometricPairFxError γ p n).2 := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
      cases n with
      | zero =>
          simp [thetaGeometricPairFxError]
      | succ n =>
          have hm : (n + 1) / 2 < n + 1 := Nat.div_lt_self (by omega) (by omega)
          have hE := ih ((n + 1) / 2) hm
          rw [thetaGeometricPairFxError_succ]
          dsimp only
          generalize thetaGeometricPairFxError γ p ((n + 1) / 2) = E at hE ⊢
          obtain ⟨ep, es⟩ := E
          obtain ⟨hep, hes⟩ := hE
          dsimp only at hep hes ⊢
          have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
          have hm0 : (0 : ℝ) ≤ (((n + 1) / 2 : ℕ) : ℝ) := Nat.cast_nonneg _
          have h2 : 0 ≤ ep * (2 + ep) + 1 / 2 ^ p := by
            nlinarith [mul_nonneg hep hep]
          have h3 : 0 ≤ es * (2 + ep) + (((n + 1) / 2 : ℕ) : ℝ) * ep + 1 / 2 ^ p := by
            nlinarith [mul_nonneg hes hep, mul_nonneg hm0 hep]
          split_ifs
          · exact ⟨h2, h3⟩
          · exact ⟨by nlinarith [mul_nonneg h2 hγ], by linarith⟩

/-- One binary doubling step has the stated power error. -/
theorem thetaGeometricPairFxDouble_power_error
    (p : ℕ) (a : ThetaGeometricPairFx) (x : ℂ)
    (ep : ℝ) (hEp : 0 ≤ ep)
    (hpower : ‖GFx.val p a.power - x‖ ≤ ep)
    (hx : ‖x‖ = 1) :
    ‖GFx.val p (thetaGeometricPairFxDouble p a).power - x * x‖ ≤
      ep * (2 + ep) + 1 / 2 ^ p := by
  let xhat := GFx.val p a.power
  have hxhat : ‖xhat‖ ≤ 1 + ep := by
    calc
      ‖xhat‖ = ‖(xhat - x) + x‖ := by congr 1; ring
      _ ≤ ‖xhat - x‖ + ‖x‖ := norm_add_le _ _
      _ ≤ ep + 1 := add_le_add hpower (le_of_eq hx)
      _ = 1 + ep := by ring
  have hprod :
      ‖xhat * xhat - x * x‖ ≤ (1 + ep) * ep + ep := by
    have hsplit :
        xhat * xhat - x * x =
          xhat * (xhat - x) + (xhat - x) * x := by ring
    rw [hsplit]
    calc
      ‖xhat * (xhat - x) + (xhat - x) * x‖
          ≤ ‖xhat * (xhat - x)‖ + ‖(xhat - x) * x‖ :=
            norm_add_le _ _
      _ = ‖xhat‖ * ‖xhat - x‖ +
            ‖xhat - x‖ * ‖x‖ := by rw [norm_mul, norm_mul]
      _ ≤ (1 + ep) * ep + ep := by
            have h1 := mul_le_mul hxhat hpower (norm_nonneg _) (by positivity)
            have h2 := mul_le_mul hpower (le_of_eq hx)
              (norm_nonneg _) hEp
            nlinarith
  have hround := GFx.mulR_error p a.power a.power
  calc
    ‖GFx.val p (thetaGeometricPairFxDouble p a).power - x * x‖
        ≤ ‖GFx.val p (thetaGeometricPairFxDouble p a).power -
              xhat * xhat‖ + ‖xhat * xhat - x * x‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ p + ((1 + ep) * ep + ep) :=
      add_le_add hround hprod
    _ = ep * (2 + ep) + 1 / 2 ^ p := by ring

/-- One binary doubling step has the stated geometric-sum error. -/
theorem thetaGeometricPairFxDouble_sum_error
    (p m : ℕ) (a : ThetaGeometricPairFx) (x s : ℂ)
    (ep es : ℝ) (hEp : 0 ≤ ep) (hEs : 0 ≤ es)
    (hpower : ‖GFx.val p a.power - x‖ ≤ ep)
    (hsum : ‖GFx.val p a.sum - s‖ ≤ es)
    (hx : ‖x‖ = 1) (hs : ‖s‖ ≤ (m : ℝ)) :
    ‖GFx.val p (thetaGeometricPairFxDouble p a).sum -
        s * (1 + x)‖ ≤ es * (2 + ep) + (m : ℝ) * ep + 1 / 2 ^ p := by
  let xhat := GFx.val p a.power
  let shat := GFx.val p a.sum
  have hxhat : ‖xhat‖ ≤ 1 + ep := by
    calc
      ‖xhat‖ = ‖(xhat - x) + x‖ := by congr 1; ring
      _ ≤ ‖xhat - x‖ + ‖x‖ := norm_add_le _ _
      _ ≤ ep + 1 := add_le_add hpower (le_of_eq hx)
      _ = 1 + ep := by ring
  have hfactor :
      GFx.val p (GFx.add (thetaGeomOneFx p) a.power) = 1 + xhat := by
    rw [GFx.val_add, thetaGeomOneFx_val]
  have hfactorNorm : ‖1 + xhat‖ ≤ 2 + ep := by
    calc
      ‖1 + xhat‖ ≤ ‖(1 : ℂ)‖ + ‖xhat‖ := norm_add_le _ _
      _ ≤ 1 + (1 + ep) := by rw [norm_one]; linarith
      _ = 2 + ep := by ring
  have hprod :
      ‖shat * (1 + xhat) - s * (1 + x)‖ ≤
        es * (2 + ep) + (m : ℝ) * ep := by
    have hsplit :
        shat * (1 + xhat) - s * (1 + x) =
          (shat - s) * (1 + xhat) + s * (xhat - x) := by ring
    rw [hsplit]
    calc
      ‖(shat - s) * (1 + xhat) + s * (xhat - x)‖
          ≤ ‖(shat - s) * (1 + xhat)‖ +
              ‖s * (xhat - x)‖ := norm_add_le _ _
      _ = ‖shat - s‖ * ‖1 + xhat‖ +
            ‖s‖ * ‖xhat - x‖ := by rw [norm_mul, norm_mul]
      _ ≤ es * (2 + ep) + (m : ℝ) * ep := by
            have h1 := mul_le_mul hsum hfactorNorm
              (norm_nonneg _) hEs
            have h2 := mul_le_mul hs hpower
              (norm_nonneg _) (by positivity)
            nlinarith
  have hround0 :=
    GFx.mulR_error p a.sum (GFx.add (thetaGeomOneFx p) a.power)
  rw [GFx.val_add, thetaGeomOneFx_val] at hround0
  have hround :
      ‖GFx.val p (thetaGeometricPairFxDouble p a).sum - shat * (1 + xhat)‖ ≤ 1 / 2 ^ p := by
    first
      | exact hround0
      | simpa [thetaGeometricPairFxDouble, shat, xhat] using hround0
  calc
    ‖GFx.val p (thetaGeometricPairFxDouble p a).sum -
        s * (1 + x)‖
        ≤ ‖GFx.val p (thetaGeometricPairFxDouble p a).sum -
              shat * (1 + xhat)‖ +
            ‖shat * (1 + xhat) - s * (1 + x)‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ p + (es * (2 + ep) + (m : ℝ) * ep) :=
      add_le_add hround hprod
    _ = es * (2 + ep) + (m : ℝ) * ep + 1 / 2 ^ p := by ring

/-- One odd-length append step propagates the two geometric-pair errors. -/
theorem thetaGeometricPairFxOdd_error
    (p : ℕ) (unit : GFx) (doubled : ThetaGeometricPairFx)
    (x s u : ℂ) (ep es γ : ℝ)
    (hEp : 0 ≤ ep) (hEs : 0 ≤ es) (hγ : 0 ≤ γ)
    (hpower : ‖GFx.val p doubled.power - x‖ ≤ ep)
    (hsum : ‖GFx.val p doubled.sum - s‖ ≤ es)
    (hx : ‖x‖ = 1) (hu : ‖u‖ = 1)
    (hunit : ‖GFx.val p unit - u‖ ≤ γ) :
    ‖GFx.val p (thetaGeometricPairFxOdd p unit doubled).power -
        x * u‖ ≤ ep * (1 + γ) + γ + 1 / 2 ^ p ∧
      ‖GFx.val p (thetaGeometricPairFxOdd p unit doubled).sum -
        (s + x)‖ ≤ es + ep := by
  let xhat := GFx.val p doubled.power
  let uhat := GFx.val p unit
  have hxhat : ‖xhat‖ ≤ 1 + ep := by
    calc
      ‖xhat‖ = ‖(xhat - x) + x‖ := by congr 1; ring
      _ ≤ ‖xhat - x‖ + ‖x‖ := norm_add_le _ _
      _ ≤ ep + 1 := add_le_add hpower (le_of_eq hx)
      _ = 1 + ep := by ring
  have hprod :
      ‖xhat * uhat - x * u‖ ≤ ep * (1 + γ) + γ := by
    have hsplit :
        xhat * uhat - x * u =
          xhat * (uhat - u) + (xhat - x) * u := by ring
    rw [hsplit]
    calc
      ‖xhat * (uhat - u) + (xhat - x) * u‖
          ≤ ‖xhat * (uhat - u)‖ + ‖(xhat - x) * u‖ :=
            norm_add_le _ _
      _ = ‖xhat‖ * ‖uhat - u‖ + ‖xhat - x‖ * ‖u‖ := by
            rw [norm_mul, norm_mul]
      _ ≤ (1 + ep) * γ + ep := by
            have h1 := mul_le_mul hxhat hunit
              (norm_nonneg _) (by positivity)
            have h2 := mul_le_mul hpower (le_of_eq hu)
              (norm_nonneg _) hEp
            nlinarith
      _ = ep * (1 + γ) + γ := by ring
  have hround := GFx.mulR_error p doubled.power unit
  have hpowerResult :
      ‖GFx.val p (thetaGeometricPairFxOdd p unit doubled).power -
          x * u‖ ≤ ep * (1 + γ) + γ + 1 / 2 ^ p := by
    calc
      ‖GFx.val p (thetaGeometricPairFxOdd p unit doubled).power -
          x * u‖
          ≤ ‖GFx.val p (thetaGeometricPairFxOdd p unit doubled).power -
                xhat * uhat‖ + ‖xhat * uhat - x * u‖ :=
            norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ p + (ep * (1 + γ) + γ) :=
        add_le_add hround hprod
      _ = ep * (1 + γ) + γ + 1 / 2 ^ p := by ring
  have hsumResult :
      ‖GFx.val p (thetaGeometricPairFxOdd p unit doubled).sum -
          (s + x)‖ ≤ es + ep := by
    rw [show GFx.val p (thetaGeometricPairFxOdd p unit doubled).sum =
      GFx.val p doubled.sum + GFx.val p doubled.power by
        simp [thetaGeometricPairFxOdd, GFx.val_add]]
    have hsplit :
        GFx.val p doubled.sum + GFx.val p doubled.power - (s + x) =
          (GFx.val p doubled.sum - s) +
            (GFx.val p doubled.power - x) := by ring
    rw [hsplit]
    exact (norm_add_le _ _).trans (add_le_add hsum hpower)
  exact ⟨hpowerResult, hsumResult⟩

/-- Error theorem for the binary geometric pair. It simultaneously tracks
the phase power and the finite geometric sum. -/
theorem thetaGeometricPairFx_error
    (p : ℕ) (z : ℝ) (unit : GFx) (γ : ℝ)
    (hγ : 0 ≤ γ)
    (hunit : ‖GFx.val p unit - unitPhase z‖ ≤ γ) :
    ∀ n,
      ‖GFx.val p (thetaGeometricPairFx p unit n).power -
          unitPhase z ^ n‖ ≤
        (thetaGeometricPairFxError γ p n).1 ∧
      ‖GFx.val p (thetaGeometricPairFx p unit n).sum -
          thetaSum n z 0‖ ≤
        (thetaGeometricPairFxError γ p n).2 := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
      cases n with
      | zero =>
          constructor
          · simp [thetaGeometricPairFx, thetaGeomOneFx_val, thetaGeometricPairFxError]
          · simp [thetaGeometricPairFx, GFx.val_gzero, thetaSum_zero, thetaGeometricPairFxError]
      | succ n =>
          let m : ℕ := (n + 1) / 2
          have hm : m < n + 1 := by
            dsimp [m]
            exact Nat.div_lt_self (by omega) (by omega)
          have hprev := ih m hm
          obtain ⟨hprevPower, hprevSum⟩ := hprev
          have hprevNonneg :=
            thetaGeometricPairFxError_nonneg γ p hγ m
          have hEp : 0 ≤ (thetaGeometricPairFxError γ p m).1 :=
            hprevNonneg.1
          have hEs : 0 ≤ (thetaGeometricPairFxError γ p m).2 :=
            hprevNonneg.2
          let half := thetaGeometricPairFx p unit m
          let doubled := thetaGeometricPairFxDouble p half
          let exactHalf := thetaGeometricPairExact z m
          have hExactPowerNorm : ‖exactHalf.1‖ = 1 := by
            simp [exactHalf, thetaGeometricPairExact, norm_pow, unitPhase_norm]
          have hExactSumNorm : ‖exactHalf.2‖ ≤ (m : ℝ) := by
            simpa [exactHalf, thetaGeometricPairExact] using
              thetaSum_norm_le_length m z 0
          have hdoublePower :=
            thetaGeometricPairFxDouble_power_error p half exactHalf.1
              (thetaGeometricPairFxError γ p m).1 hEp
              (by simpa [half, exactHalf, thetaGeometricPairExact] using hprevPower)
              hExactPowerNorm
          have hdoubleSum :=
            thetaGeometricPairFxDouble_sum_error p m half exactHalf.1 exactHalf.2
              (thetaGeometricPairFxError γ p m).1
              (thetaGeometricPairFxError γ p m).2 hEp hEs
              (by simpa [half, exactHalf, thetaGeometricPairExact] using hprevPower)
              (by simpa [half, exactHalf, thetaGeometricPairExact] using hprevSum)
              hExactPowerNorm hExactSumNorm
          by_cases heven : (n + 1) % 2 = 0
          · have hindex : n + 1 = 2 * m := by
              dsimp [m]
              omega
            have hfx :
                thetaGeometricPairFx p unit (n + 1) =
                  thetaGeometricPairFxDouble p half := by
              simp [thetaGeometricPairFx, half, doubled, m, heven]
            have hExact := thetaGeometricPairExact_double m z
            have hExactPower :
                unitPhase z ^ (n + 1) = exactHalf.1 * exactHalf.1 := by
              rw [hindex]
              simpa [exactHalf, thetaGeometricPairExact] using
                congrArg Prod.fst hExact
            have hExactSum :
                thetaSum (n + 1) z 0 = exactHalf.2 * (1 + exactHalf.1) := by
              rw [hindex]
              simpa [exactHalf, thetaGeometricPairExact] using
                congrArg Prod.snd hExact
            rw [hfx, hExactPower, hExactSum]
            constructor
            · simpa [thetaGeometricPairFxError, m, heven] using hdoublePower
            · simpa [thetaGeometricPairFxError, m, heven] using hdoubleSum
          · have hindex : n + 1 = 2 * m + 1 := by
              dsimp [m]
              omega
            have hfx :
                thetaGeometricPairFx p unit (n + 1) =
                  thetaGeometricPairFxOdd p unit doubled := by
              simp [thetaGeometricPairFx, half, doubled, m, heven]
            have hpowDouble :
                unitPhase z ^ (2 * m) = exactHalf.1 * exactHalf.1 := by
              simpa [exactHalf, thetaGeometricPairExact] using
                thetaGeomExactPhase_pow_double z m
            have hExactPower :
                unitPhase z ^ (n + 1) =
                  (exactHalf.1 * exactHalf.1) * unitPhase z := by
              rw [hindex]
              show unitPhase z ^ (2 * m + 1) =
                unitPhase z ^ m * unitPhase z ^ m * unitPhase z
              rw [pow_succ, two_mul, pow_add]
            have hExactSum :
                thetaSum (n + 1) z 0 =
                  exactHalf.2 * (1 + exactHalf.1) +
                    exactHalf.1 * exactHalf.1 := by
              rw [hindex]
              rw [thetaSum_zero_double] at hExactSum0
              simpa [exactHalf, thetaGeometricPairExact,
                pow_mul, pow_two, mul_pow, Nat.mul_comm] using hExactSum0
            have hep2 : 0 ≤ (thetaGeometricPairFxError γ p m).1 *
                (2 + (thetaGeometricPairFxError γ p m).1) + 1 / 2 ^ p := by
              have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
              nlinarith [mul_nonneg hEp hEp]
            have hes2 : 0 ≤ (thetaGeometricPairFxError γ p m).2 *
                (2 + (thetaGeometricPairFxError γ p m).1) +
                (m : ℝ) * (thetaGeometricPairFxError γ p m).1 + 1 / 2 ^ p := by
              have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
              have hm0 : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg _
              nlinarith [mul_nonneg hEs hEp, mul_nonneg hm0 hEp]
            have hOdd :=
              thetaGeometricPairFxOdd_error p unit doubled
                (exactHalf.1 * exactHalf.1)
                (exactHalf.2 * (1 + exactHalf.1))
                (unitPhase z)
                ((thetaGeometricPairFxError γ p m).1 *
                  (2 + (thetaGeometricPairFxError γ p m).1) + 1 / 2 ^ p)
                ((thetaGeometricPairFxError γ p m).2 *
                  (2 + (thetaGeometricPairFxError γ p m).1) +
                  (m : ℝ) * (thetaGeometricPairFxError γ p m).1 + 1 / 2 ^ p)
                γ hep2 hes2 hγ
                hdoublePower hdoubleSum
                (by rw [norm_mul, hExactPowerNorm]; norm_num)
                (unitPhase_norm z) hunit
            rw [hfx, hExactPower, hExactSum]
            constructor
            · simpa [thetaGeometricPairFxError, m, heven] using hOdd.1
            · simpa [thetaGeometricPairFxError, m, heven] using hOdd.2

/-- A chosen rational representation `z = r / s` of a theta-rational boundary. -/
noncomputable def thetaZRatRep {S : ℕ} {z : ℝ} (hz : ThetaZRat S z) : ℤ × ℕ :=
  (Classical.choose hz, Classical.choose (Classical.choose_spec hz))

theorem thetaZRatRep_spec {S : ℕ} {z : ℝ} (hz : ThetaZRat S z) :
    0 < (thetaZRatRep hz).2 ∧ (thetaZRatRep hz).2 ≤ S ∧
      z = ((thetaZRatRep hz).1 : ℝ) / ((thetaZRatRep hz).2 : ℝ) :=
  Classical.choose_spec (Classical.choose_spec hz)

/-- Concrete geometric leaf word: the second component of the binary
fixed-point power/sum pair, seeded by the rational unit-phase word. -/
noncomputable def thetaFixedPointGeometricLeafWord
    (q P S n : ℕ) (z : ℝ) (hz : ThetaZRat S z) : GFx :=
  (thetaGeometricPairFx (q + 2)
    (ratUnitPhaseFx q P (thetaZRatRep hz).1 ((thetaZRatRep hz).2 : ℤ)) n).sum

/-- Explicit phase and multiplication error envelope for the geometric
leaf. -/
noncomputable def thetaFixedPointGeometricLeafErrorBound
    (q P S n : ℕ) (z : ℝ) (hz : ThetaZRat S z) : ℝ :=
  (thetaGeometricPairFxError (thetaRatUnitPhaseError q P) (q + 2) n).2

theorem thetaFixedPointGeometricLeaf_word_error
    (q P S n : ℕ) (z : ℝ) (hz : ThetaZRat S z) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (thetaFixedPointGeometricLeafWord q P S n z hz) -
        thetaSum n z 0‖ ≤ thetaFixedPointGeometricLeafErrorBound q P S n z hz := by
  obtain ⟨hs, _hsS, hzEq⟩ := thetaZRatRep_spec hz
  have hsInt : 0 < (((thetaZRatRep hz).2 : ℕ) : ℤ) := by exact_mod_cast hs
  have hphase := ratUnitPhaseFx_error q P (thetaZRatRep hz).1
    (((thetaZRatRep hz).2 : ℕ) : ℤ) hsInt hq hP
  rw [Int.cast_natCast] at hphase
  have hz' : unitPhase z =
      unitPhase (((thetaZRatRep hz).1 : ℝ) / (((thetaZRatRep hz).2 : ℕ) : ℝ)) :=
    congrArg unitPhase hzEq
  have hunit :
      ‖GFx.val (q + 2)
          (ratUnitPhaseFx q P (thetaZRatRep hz).1 (((thetaZRatRep hz).2 : ℕ) : ℤ)) -
        unitPhase z‖ ≤ thetaRatUnitPhaseError q P := by
    rw [hz']
    first
      | exact hphase
      | simpa [thetaRatUnitPhaseError] using hphase
  have hpair := thetaGeometricPairFx_error
    (q + 2) z (ratUnitPhaseFx q P (thetaZRatRep hz).1 (((thetaZRatRep hz).2 : ℕ) : ℤ))
    (thetaRatUnitPhaseError q P) (thetaRatUnitPhaseError_nonneg q P) hunit n
  exact hpair.2

/-- Concrete, division-free geometric leaf contract. -/
noncomputable def thetaFixedPointGeometricLeafConcrete :
    ThetaFixedPointGeometricLeaf where
  word := thetaFixedPointGeometricLeafWord
  errorBound := thetaFixedPointGeometricLeafErrorBound
  errorBound_nonneg := by
    intro q P S n z hz
    exact (thetaGeometricPairFxError_nonneg
      (thetaRatUnitPhaseError q P) (q + 2)
      (thetaRatUnitPhaseError_nonneg q P) n).2
  word_error := by
    intro q P S n z hz hq hP
    exact thetaFixedPointGeometricLeaf_word_error q P S n z hz hq hP


/-- Top-level recursive evaluator with the geometric leaf fully instantiated.
The only remaining caller-supplied analytic contract is the centered
paired-half-line magnitude oracle. -/
noncomputable def thetaEvalFixedPointConcreteWithGeometricLeaf
    (q P Q C N Jr K n S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτ4 : τ ≤ 1 / 4) : GFx :=
  thetaEvalFixedPointConcrete thetaFixedPointGeometricLeafConcrete
    q P Q C N Jr K n S D z τ hz hτRat hτ4

/-- End-to-end error theorem with the division-free geometric leaf already
instantiated. -/
theorem thetaEvalFixedPointConcreteWithGeometricLeaf_error
    (halfline : ThetaCenteredHalflineMagnitudeOracle)
    (q P Q C N Jr K n S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτ0 : 0 ≤ τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2)) :
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointConcreteWithGeometricLeaf
          q P Q C N Jr K n S D z τ hz hτRat hτ4) -
      thetaSum n z τ‖ ≤
      thetaEvalFixedPointConcreteErrorAux
        thetaFixedPointGeometricLeafConcrete halfline
        q P Q C N Jr K (Nat.log 2 n + 1) n S D z τ hz hτRat hτ4 := by
  unfold thetaEvalFixedPointConcreteWithGeometricLeaf
  exact thetaEvalFixedPointConcrete_error
    thetaFixedPointGeometricLeafConcrete halfline
    q P Q C N Jr K n S D z τ hz hτRat hτ0 hτ4
    hq hP hK hJr hNprecision

end ThreeTen
end DirichletDivisor

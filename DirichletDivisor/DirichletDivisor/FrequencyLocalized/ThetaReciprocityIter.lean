module

public import DirichletDivisor.FrequencyLocalized.QuadSumFTheta
public import DirichletDivisor.FrequencyLocalized.ThetaNormalize
public import DirichletDivisor.FrequencyLocalized.ThetaRecursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1 (middle modes): bookkeeping for the iterated reciprocity step (4.13)-(4.16)

* `iter_telescope`: if `S l = c l * S (l+1) + r l` for `l < L`, then
  `S 0 = (∏_{l<L} c l) * S L + ∑_{l<L} (∏_{j<l} c j) * r l`.  With `c l` the Gaussian prefactors
  `D_l e(-α_{1,l}x - α_{2,l}x²)` and `r l` the boundary terms, this is the iteration (4.13)-(4.16).
* `thetaSum_reduction_neg`: the exact reduction step for `τ < 0` (by conjugation), so the
  iteration can alternate signs after normalisation.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Telescoping of an iterated linear recursion `S l = c l * S (l+1) + r l`. -/
theorem iter_telescope (S c r : ℕ → ℂ) (L : ℕ) (h : ∀ l < L, S l = c l * S (l + 1) + r l) :
    S 0 = (∏ l ∈ range L, c l) * S L + ∑ l ∈ range L, (∏ j ∈ range l, c j) * r l := by
  induction L with
  | zero => simp
  | succ L ih =>
    have ih' := ih (fun l hl => h l (Nat.lt_succ_of_lt hl))
    rw [ih', h L (Nat.lt_succ_self L), prod_range_succ, sum_range_succ]
    ring

theorem thetaSum_conj (m : ℕ) (w t : ℝ) :
    (starRingEnd ℂ) (thetaSum m w t) = thetaSum m (-w) (-t) := (thetaSum_neg m w t).symm

/-- **Exact reduction for `τ < 0`.**  `K` is a Mordell kernel for the positive parameter `-τ`. -/
theorem thetaSum_reduction_neg (K : ℝ → ℂ) (τ : ℝ) (hτ : τ < 0)
    (hD1 : MordellDiff1 K (-τ)) (hD2 : MordellDiff2 K (-τ)) (z : ℝ) (m n : ℕ) :
    thetaSum n z τ =
      (starRingEnd ℂ) (thetaPrefactor (-z) (-τ)) * thetaSum m (-z / (2 * τ)) (-1 / (4 * τ)) +
        (starRingEnd ℂ) (thetaBoundary K (-z) (-τ) m n - thetaBoundary K (-z) (-τ) 0 0) := by
  have h := thetaSum_reduction K (-τ) (by linarith) hD1 hD2 (-z) m n
  have e : thetaSum n z τ = (starRingEnd ℂ) (thetaSum n (-z) (-τ)) := by
    rw [thetaSum_neg, Complex.conj_conj]
  rw [e, h, map_add, map_mul, thetaSum_conj]
  congr 2
  · congr 1
    · congr 1
      field_simp
    · congr 1
      field_simp

/-- Shift of `τ` by `A/2` and of `z` by an integer `J`: the exact normalisation, affine in `x`. -/
theorem thetaSum_affine_shift (n : ℕ) (z0 α τ x : ℝ) (A J : ℤ) :
    thetaSum n (z0 + α * x) τ =
      thetaSum n ((z0 + (A : ℝ) / 2 + (J : ℝ)) + α * x) (τ - (A : ℝ) / 2) := by
  have h1 := thetaSum_add_half_int n (z0 + α * x) (τ - (A : ℝ) / 2) A
  rw [show τ - (A : ℝ) / 2 + (A : ℝ) / 2 = τ by ring] at h1
  have h2 := thetaSum_add_int_left n (z0 + α * x + (A : ℝ) / 2) (τ - (A : ℝ) / 2) J
  rw [h1, ← h2]
  congr 1
  ring

/-- **One level of the iteration (4.13)-(4.14), with `x` symbolic, on a fixed normalisation branch.**
With `τ' = τ - A/2 > 0` and `z0' = z0 + A/2 + J`:
`thetaSum n (z0 + αx) τ = D e(-α₁x) e(-α₂x²) thetaSum m (z1 + α₁'x) τ1 + boundary`,
where `D = e(1/8 - z0'²/(4τ'))/√(2τ')`, `α₁ = z0'α/(2τ')`, `α₂ = α²/(4τ')`,
`z1 = z0'/(2τ')`, slope `α/(2τ')`, `τ1 = -1/(4τ')`. -/
theorem recipLevel (K : ℝ → ℂ) (τ : ℝ) (A J : ℤ) (hτ : 0 < τ - (A : ℝ) / 2)
    (hD1 : MordellDiff1 K (τ - (A : ℝ) / 2)) (hD2 : MordellDiff2 K (τ - (A : ℝ) / 2))
    (z0 α x : ℝ) (m n : ℕ) :
    thetaSum n (z0 + α * x) τ =
      (unitPhase (1 / 8 - (z0 + (A : ℝ) / 2 + (J : ℝ)) ^ 2 / (4 * (τ - (A : ℝ) / 2))) *
          unitPhase (-((z0 + (A : ℝ) / 2 + (J : ℝ)) * α / (2 * (τ - (A : ℝ) / 2))) * x) *
          unitPhase (-(α ^ 2 / (4 * (τ - (A : ℝ) / 2))) * x ^ 2) /
          (Real.sqrt (2 * (τ - (A : ℝ) / 2)) : ℂ)) *
        thetaSum m ((z0 + (A : ℝ) / 2 + (J : ℝ)) / (2 * (τ - (A : ℝ) / 2)) +
            (α / (2 * (τ - (A : ℝ) / 2))) * x) (-1 / (4 * (τ - (A : ℝ) / 2))) +
      (thetaBoundary K ((z0 + (A : ℝ) / 2 + (J : ℝ)) + α * x) (τ - (A : ℝ) / 2) m n -
        thetaBoundary K ((z0 + (A : ℝ) / 2 + (J : ℝ)) + α * x) (τ - (A : ℝ) / 2) 0 0) := by
  rw [thetaSum_affine_shift n z0 α τ x A J,
    thetaSum_affine_reduction K _ hτ hD1 hD2 _ α x m n,
    thetaPrefactor_affine _ α x _ hτ.ne']
  congr 3
  field_simp

/-! ### The iteration -/

/-- Normalisation data of one level: shift `τ` by `A/2`, shift `z` by the integer `J`. -/
structure RecipLevel where
  A : ℤ
  J : ℤ

/-- State `(z, α, τ)` of the sum `thetaSum n (z + α x) τ`. -/
abbrev RecipState := ℝ × ℝ × ℝ

/-- Normalised `z' = z + A/2 + J` and `τ' = τ - A/2`. -/
noncomputable def RecipLevel.z' (d : RecipLevel) (s : RecipState) : ℝ := s.1 + (d.A : ℝ) / 2 + (d.J : ℝ)
noncomputable def RecipLevel.τ' (d : RecipLevel) (s : RecipState) : ℝ := s.2.2 - (d.A : ℝ) / 2

/-- The state after one reciprocity step. -/
noncomputable def RecipLevel.next (d : RecipLevel) (s : RecipState) : RecipState :=
  (d.z' s / (2 * d.τ' s), s.2.1 / (2 * d.τ' s), -1 / (4 * d.τ' s))

/-- The `x`-dependent Gaussian prefactor `D e(-α₁x) e(-α₂x²)` of one level. -/
noncomputable def RecipLevel.coeff (d : RecipLevel) (s : RecipState) (x : ℝ) : ℂ :=
  unitPhase (1 / 8 - d.z' s ^ 2 / (4 * d.τ' s)) *
    unitPhase (-(d.z' s * s.2.1 / (2 * d.τ' s)) * x) *
    unitPhase (-(s.2.1 ^ 2 / (4 * d.τ' s)) * x ^ 2) / (Real.sqrt (2 * d.τ' s) : ℂ)

/-- States along a sequence of levels. -/
noncomputable def recipStates (s0 : RecipState) (d : ℕ → RecipLevel) : ℕ → RecipState
  | 0 => s0
  | l + 1 => (d l).next (recipStates s0 d l)

/-- The sum at level `l`: `thetaSum (n l) (z_l + α_l x) τ_l`. -/
noncomputable def recipSum (s0 : RecipState) (d : ℕ → RecipLevel) (n : ℕ → ℕ) (x : ℝ) (l : ℕ) : ℂ :=
  thetaSum (n l) ((recipStates s0 d l).1 + (recipStates s0 d l).2.1 * x) (recipStates s0 d l).2.2

/-- **Iterated reciprocity (4.13)-(4.16), `x` symbolic.**  With kernels `K l` for the positive
normalised parameters `τ'_l`, the top sum equals a product of Gaussian prefactors times the last
sum plus the boundary terms accumulated with the partial products (the `D_l`, `R_l` bookkeeping). -/
theorem recipIter (s0 : RecipState) (d : ℕ → RecipLevel) (n : ℕ → ℕ) (K : ℕ → ℝ → ℂ) (L : ℕ)
    (hτ : ∀ l < L, 0 < (d l).τ' (recipStates s0 d l))
    (hD1 : ∀ l < L, MordellDiff1 (K l) ((d l).τ' (recipStates s0 d l)))
    (hD2 : ∀ l < L, MordellDiff2 (K l) ((d l).τ' (recipStates s0 d l))) (x : ℝ) :
    thetaSum (n 0) (s0.1 + s0.2.1 * x) s0.2.2 =
      (∏ l ∈ range L, (d l).coeff (recipStates s0 d l) x) * recipSum s0 d n x L +
        ∑ l ∈ range L, (∏ j ∈ range l, (d j).coeff (recipStates s0 d j) x) *
          (thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) (n (l + 1)) (n l) -
            thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) 0 0) := by
  have h := iter_telescope (recipSum s0 d n x) (fun l => (d l).coeff (recipStates s0 d l) x)
    (fun l => thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) (n (l + 1)) (n l) -
            thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) 0 0) L ?_
  · simpa [recipSum, recipStates] using h
  · intro l hl
    have := recipLevel (K l) (recipStates s0 d l).2.2 (d l).A (d l).J (hτ l hl) (hD1 l hl) (hD2 l hl)
      (recipStates s0 d l).1 (recipStates s0 d l).2.1 x (n (l + 1)) (n l)
    simpa [recipSum, recipStates, RecipLevel.next, RecipLevel.coeff, RecipLevel.z', RecipLevel.τ',
      add_assoc] using this

/-! ### Signed levels: `|τ'| ≤ 1/4`, so lengths halve -/

/-- The state after a signed step: `(z'/(2|τ'|), α/(2|τ'|), -1/(4τ'))`. -/
noncomputable def RecipLevel.next2 (d : RecipLevel) (s : RecipState) : RecipState :=
  (d.z' s / (2 * |d.τ' s|), s.2.1 / (2 * |d.τ' s|), -1 / (4 * d.τ' s))

/-- The prefactor of a signed step (conjugated, with `z, τ` negated, when `τ' < 0`). -/
noncomputable def RecipLevel.coeff2 (d : RecipLevel) (s : RecipState) (x : ℝ) : ℂ :=
  if 0 < d.τ' s then thetaPrefactor (d.z' s + s.2.1 * x) (d.τ' s)
  else (starRingEnd ℂ) (thetaPrefactor (-(d.z' s + s.2.1 * x)) (-d.τ' s))

/-- The boundary correction of a signed step. -/
noncomputable def RecipLevel.bd2 (d : RecipLevel) (K : ℝ → ℂ) (s : RecipState) (x : ℝ)
    (m n : ℕ) : ℂ :=
  if 0 < d.τ' s then
    thetaBoundary K (d.z' s + s.2.1 * x) (d.τ' s) m n -
      thetaBoundary K (d.z' s + s.2.1 * x) (d.τ' s) 0 0
  else
    (starRingEnd ℂ) (thetaBoundary K (-(d.z' s + s.2.1 * x)) (-d.τ' s) m n -
      thetaBoundary K (-(d.z' s + s.2.1 * x)) (-d.τ' s) 0 0)

/-- **One signed level.**  `K` is a Mordell kernel for `|τ'|`. -/
theorem recipLevel2 (K : ℝ → ℂ) (d : RecipLevel) (s : RecipState) (hτ : d.τ' s ≠ 0)
    (hD1 : MordellDiff1 K |d.τ' s|) (hD2 : MordellDiff2 K |d.τ' s|) (x : ℝ) (m n : ℕ) :
    thetaSum n (s.1 + s.2.1 * x) s.2.2 =
      d.coeff2 s x * thetaSum m ((d.next2 s).1 + (d.next2 s).2.1 * x) (d.next2 s).2.2 +
        d.bd2 K s x m n := by
  have hsh : thetaSum n (s.1 + s.2.1 * x) s.2.2 = thetaSum n (d.z' s + s.2.1 * x) (d.τ' s) := by
    have := thetaSum_affine_shift n s.1 s.2.1 s.2.2 x d.A d.J
    simpa [RecipLevel.z', RecipLevel.τ', add_assoc] using this
  rw [hsh]
  by_cases hp : 0 < d.τ' s
  · rw [abs_of_pos hp] at hD1 hD2
    have h := thetaSum_reduction K _ hp hD1 hD2 (d.z' s + s.2.1 * x) m n
    simp only [RecipLevel.coeff2, RecipLevel.bd2, RecipLevel.next2, if_pos hp, abs_of_pos hp]
    rw [h]
    congr 3
    field_simp
  · have hn : d.τ' s < 0 := lt_of_le_of_ne (not_lt.mp hp) hτ
    rw [abs_of_neg hn] at hD1 hD2
    have h := thetaSum_reduction_neg K _ hn hD1 hD2 (d.z' s + s.2.1 * x) m n
    simp only [RecipLevel.coeff2, RecipLevel.bd2, RecipLevel.next2, if_neg hp, abs_of_neg hn]
    rw [h]
    have e : -(d.z' s + s.2.1 * x) / (2 * d.τ' s) =
        d.z' s / (2 * -d.τ' s) + s.2.1 / (2 * -d.τ' s) * x := by
      have : d.τ' s ≠ 0 := hτ
      field_simp
      ring
    rw [e]

/-- A level chosen from the state: `A = round(2τ)`, `J = -round(z + A/2)`. -/
noncomputable def schedLevel (s : RecipState) : RecipLevel :=
  ⟨round (2 * s.2.2), -round (s.1 + (round (2 * s.2.2) : ℝ) / 2)⟩

theorem schedLevel_τ'_abs_le (s : RecipState) : |(schedLevel s).τ' s| ≤ 1 / 4 := by
  have := abs_sub_round (2 * s.2.2)
  unfold RecipLevel.τ' schedLevel
  rw [abs_le] at this ⊢
  dsimp only
  constructor <;> linarith [this.1, this.2]

theorem schedLevel_z'_abs_le (s : RecipState) : |(schedLevel s).z' s| ≤ 1 / 2 := by
  have := abs_sub_round (s.1 + (round (2 * s.2.2) : ℝ) / 2)
  unfold RecipLevel.z' schedLevel
  dsimp only
  push_cast
  rw [abs_le] at this ⊢
  constructor <;> linarith [this.1, this.2]

/-- States along the scheduled iteration. -/
noncomputable def schedStates (s0 : RecipState) : ℕ → RecipState
  | 0 => s0
  | l + 1 => (schedLevel (schedStates s0 l)).next2 (schedStates s0 l)

/-- The next length: `m = ⌊2 n |τ'|⌋`, at most `n/2` since `|τ'| ≤ 1/4`. -/
noncomputable def schedLen (s : RecipState) (n : ℕ) : ℕ :=
  ⌊2 * (n : ℝ) * |(schedLevel s).τ' s|⌋₊

theorem schedLen_le_half (s : RecipState) (n : ℕ) : 2 * schedLen s n ≤ n := by
  have h := schedLevel_τ'_abs_le s
  have h0 : (0 : ℝ) ≤ 2 * (n : ℝ) * |(schedLevel s).τ' s| := by positivity
  have h1 : (schedLen s n : ℝ) ≤ 2 * (n : ℝ) * |(schedLevel s).τ' s| := Nat.floor_le h0
  have h2 : (2 * schedLen s n : ℝ) ≤ n := by nlinarith [(Nat.cast_nonneg n : (0:ℝ) ≤ n)]
  exact_mod_cast h2

/-- Lengths along the schedule. -/
noncomputable def schedLens (s0 : RecipState) (n0 : ℕ) : ℕ → ℕ
  | 0 => n0
  | l + 1 => schedLen (schedStates s0 l) (schedLens s0 n0 l)

/-- After `l` levels the length is at most `n0 / 2^l`; so it is `0` after `log₂ n0 + 1` levels. -/
theorem schedLens_le (s0 : RecipState) (n0 l : ℕ) : 2 ^ l * schedLens s0 n0 l ≤ n0 := by
  induction l with
  | zero => simp [schedLens]
  | succ l ih =>
    have := schedLen_le_half (schedStates s0 l) (schedLens s0 n0 l)
    calc 2 ^ (l + 1) * schedLens s0 n0 (l + 1)
        = 2 ^ l * (2 * schedLen (schedStates s0 l) (schedLens s0 n0 l)) := by
          simp [schedLens, pow_succ]; ring
      _ ≤ 2 ^ l * schedLens s0 n0 l := Nat.mul_le_mul_left _ this
      _ ≤ n0 := ih

theorem schedLens_eq_zero (s0 : RecipState) (n0 : ℕ) : schedLens s0 n0 (Nat.log 2 n0 + 1) = 0 := by
  have h := schedLens_le s0 n0 (Nat.log 2 n0 + 1)
  have hlt : n0 < 2 ^ (Nat.log 2 n0 + 1) := Nat.lt_pow_succ_log_self (by norm_num) n0
  by_contra hne
  have : 2 ^ (Nat.log 2 n0 + 1) ≤ 2 ^ (Nat.log 2 n0 + 1) * schedLens s0 n0 (Nat.log 2 n0 + 1) :=
    Nat.le_mul_of_pos_right _ (Nat.pos_of_ne_zero hne)
  omega

/-- **The scheduled iteration, `x` symbolic.**  With `A_l = round(2τ_l)`, `J_l` rounding `z`, and
lengths `n_{l+1} = ⌊2 n_l |τ'_l|⌋`, the top sum is a product of prefactors `coeff2` times the last
sum plus accumulated boundary terms.  Valid whenever every `τ'_l ≠ 0` (otherwise the level is the
degenerate geometric case). -/
theorem schedIter (s0 : RecipState) (n0 : ℕ) (K : ℕ → ℝ → ℂ) (L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0)
    (hD1 : ∀ l < L, MordellDiff1 (K l) |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (hD2 : ∀ l < L, MordellDiff2 (K l) |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (x : ℝ) :
    thetaSum n0 (s0.1 + s0.2.1 * x) s0.2.2 =
      (∏ l ∈ range L, (schedLevel (schedStates s0 l)).coeff2 (schedStates s0 l) x) *
          thetaSum (schedLens s0 n0 L) ((schedStates s0 L).1 + (schedStates s0 L).2.1 * x)
            (schedStates s0 L).2.2 +
        ∑ l ∈ range L,
          (∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
            (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
              (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) := by
  have h := iter_telescope
    (fun l => thetaSum (schedLens s0 n0 l) ((schedStates s0 l).1 + (schedStates s0 l).2.1 * x)
      (schedStates s0 l).2.2)
    (fun l => (schedLevel (schedStates s0 l)).coeff2 (schedStates s0 l) x)
    (fun l => (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
      (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l)) L ?_
  · simpa [schedLens, schedStates] using h
  · intro l hl
    exact recipLevel2 (K l) _ _ (hτ l hl) (hD1 l hl) (hD2 l hl) x _ _

/-- `|coeff2| = 1/√(2|τ'|)`. -/
theorem coeff2_norm (d : RecipLevel) (s : RecipState) (x : ℝ) :
    ‖d.coeff2 s x‖ = 1 / Real.sqrt (2 * |d.τ' s|) := by
  unfold RecipLevel.coeff2
  by_cases hp : 0 < d.τ' s
  · rw [if_pos hp, thetaPrefactor_norm, abs_of_pos hp]
  · rw [if_neg hp, RCLike.norm_conj, thetaPrefactor_norm]
    rcases lt_or_eq_of_le (not_lt.mp hp) with hn | hz
    · rw [abs_of_neg hn]
    · simp [hz]

/-- After `log₂ n0 + 1` levels the last sum is empty: the top sum is the boundary terms alone. -/
theorem schedIter_full (s0 : RecipState) (n0 : ℕ) (K : ℕ → ℝ → ℂ)
    (hτ : ∀ l < Nat.log 2 n0 + 1, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0)
    (hD1 : ∀ l < Nat.log 2 n0 + 1,
      MordellDiff1 (K l) |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (hD2 : ∀ l < Nat.log 2 n0 + 1,
      MordellDiff2 (K l) |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) (x : ℝ) :
    thetaSum n0 (s0.1 + s0.2.1 * x) s0.2.2 =
      ∑ l ∈ range (Nat.log 2 n0 + 1),
        (∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
          (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
            (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) := by
  rw [schedIter s0 n0 K _ hτ hD1 hD2 x, schedLens_eq_zero, thetaSum_zero]
  simp

/-! ### The `x`-window (stopping rule C1) -/

/-- The slope doubles at each nondegenerate level: `|α_{l+1}| = |α_l| / (2|τ'_l|) ≥ 2|α_l|`. -/
theorem sched_slope_doubles (s : RecipState) (hτ : (schedLevel s).τ' s ≠ 0) :
    2 * |s.2.1| ≤ |((schedLevel s).next2 s).2.1| := by
  have h4 := schedLevel_τ'_abs_le s
  have hpos : 0 < |(schedLevel s).τ' s| := abs_pos.mpr hτ
  show 2 * |s.2.1| ≤ |s.2.1 / (2 * |(schedLevel s).τ' s|)|
  rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 * |(schedLevel s).τ' s|)]
  rw [le_div_iff₀ (by positivity)]
  nlinarith [abs_nonneg s.2.1]

theorem sched_slope_pow (s0 : RecipState) (L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0) :
    ∀ l ≤ L, 2 ^ l * |s0.2.1| ≤ |(schedStates s0 l).2.1| := by
  intro l
  induction l with
  | zero => intro _; simp [schedStates]
  | succ l ih =>
    intro hl
    have h1 := ih (by omega)
    have h2 := sched_slope_doubles (schedStates s0 l) (hτ l (by omega))
    calc 2 ^ (l + 1) * |s0.2.1| = 2 * (2 ^ l * |s0.2.1|) := by ring
      _ ≤ 2 * |(schedStates s0 l).2.1| := by linarith
      _ ≤ _ := h2

/-- The Mordell-kernel argument at a boundary term stays in `[-1/2 - δ, 2 + δ]` when the
`x`-shift `|αx| ≤ δ`, `0 < τ ≤ 1/4`, `|z| ≤ 1/2`, and `m ≤ 2nτ < m + 1`. -/
theorem boundary_arg_mem (z τ δ : ℝ) (n m : ℕ) (hτ0 : 0 < τ) (hτ1 : τ ≤ 1 / 4)
    (hz : |z| ≤ 1 / 2 + δ) (hm1 : (m : ℝ) ≤ 2 * n * τ) (hm2 : 2 * n * τ < m + 1) :
    -1 / 2 - δ ≤ z + (2 * n - 1) * τ - m + 1 / 2 ∧ z + (2 * n - 1) * τ - m + 1 / 2 ≤ 2 + δ := by
  rw [abs_le] at hz
  constructor <;> nlinarith [hz.1, hz.2]

/-- The first level index where the window `|α_l| W ≤ δ` fails is at most `⌈log₂(δ/(|α₀|W))⌉`:
equivalently, if `2^L |α₀| W > δ` then some level `l ≤ L` has `|α_l| W > δ`. -/
theorem sched_window_exit (s0 : RecipState) (L : ℕ) (W δ : ℝ) (hW : 0 ≤ W)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0)
    (hbig : δ < 2 ^ L * |s0.2.1| * W) :
    δ < |(schedStates s0 L).2.1| * W := by
  have := sched_slope_pow s0 L hτ L le_rfl
  calc δ < 2 ^ L * |s0.2.1| * W := hbig
    _ ≤ |(schedStates s0 L).2.1| * W := mul_le_mul_of_nonneg_right this hW

/-- The (signed) Mordell argument used by `bd2`. -/
noncomputable def RecipLevel.kArg (d : RecipLevel) (s : RecipState) (x : ℝ) (m n : ℕ) : ℝ :=
  (if 0 < d.τ' s then (d.z' s + s.2.1 * x) else -(d.z' s + s.2.1 * x)) +
    (2 * (n : ℝ) - 1) * |d.τ' s| - m + 1 / 2

/-- On the scheduled level with `|α x| ≤ δ`, both boundary kernel arguments (for `(m,n)` and `(0,0)`)
lie in `[-1/2 - δ, 2 + δ]`. -/
theorem sched_boundary_arg (s : RecipState) (n : ℕ) (x δ : ℝ) (hτ : (schedLevel s).τ' s ≠ 0)
    (hx : |s.2.1 * x| ≤ δ) :
    (-1 / 2 - δ ≤ (schedLevel s).kArg s x (schedLen s n) n ∧
      (schedLevel s).kArg s x (schedLen s n) n ≤ 2 + δ) ∧
    (-1 / 2 - δ ≤ (schedLevel s).kArg s x 0 0 ∧ (schedLevel s).kArg s x 0 0 ≤ 2 + δ) := by
  have h4 := schedLevel_τ'_abs_le s
  have hz := schedLevel_z'_abs_le s
  have hpos : 0 < |(schedLevel s).τ' s| := abs_pos.mpr hτ
  have hzz : |(if 0 < (schedLevel s).τ' s then ((schedLevel s).z' s + s.2.1 * x)
      else -((schedLevel s).z' s + s.2.1 * x))| ≤ 1 / 2 + δ := by
    have : |(schedLevel s).z' s + s.2.1 * x| ≤ 1 / 2 + δ := by
      calc _ ≤ |(schedLevel s).z' s| + |s.2.1 * x| := abs_add_le _ _
        _ ≤ _ := by linarith
    split_ifs
    · exact this
    · rwa [abs_neg]
  have hm0 : (0 : ℝ) ≤ 2 * (n : ℝ) * |(schedLevel s).τ' s| := by positivity
  have hm1 : ((schedLen s n : ℕ) : ℝ) ≤ 2 * n * |(schedLevel s).τ' s| := Nat.floor_le hm0
  have hm2 : 2 * (n : ℝ) * |(schedLevel s).τ' s| < (schedLen s n : ℕ) + 1 := Nat.lt_floor_add_one _
  refine ⟨?_, ?_⟩
  · exact boundary_arg_mem _ _ δ n (schedLen s n) hpos h4 hzz hm1 hm2
  · have := boundary_arg_mem (if 0 < (schedLevel s).τ' s then ((schedLevel s).z' s + s.2.1 * x)
      else -((schedLevel s).z' s + s.2.1 * x)) |(schedLevel s).τ' s| δ 0 0 hpos h4 hzz
      (by simp) (by simp)
    simpa [RecipLevel.kArg] using this

theorem thetaBoundary_sub_le_pt (K K' : ℝ → ℂ) (ε z τ : ℝ) (m n : ℕ)
    (h : ‖K' (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2) -
      K (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2)‖ ≤ ε) :
    ‖thetaBoundary K' z τ m n - thetaBoundary K z τ m n‖ ≤ ε / 2 := by
  unfold thetaBoundary thetaBoundaryR
  have hI : ‖(Complex.I / 2 : ℂ)‖ = 1 / 2 := by simp
  rw [← mul_sub, norm_mul, norm_mul, unitPhase_norm, hI]
  linarith

/-- **Boundary-term error of a level**: replacing the exact kernel `K` by `K'`, accurate to `ε` at
the two arguments `kArg m n` and `kArg 0 0`, changes `bd2` by at most `ε`. -/
theorem bd2_sub_le (d : RecipLevel) (K K' : ℝ → ℂ) (s : RecipState) (x ε : ℝ) (m n : ℕ)
    (h1 : ‖K' (d.kArg s x m n) - K (d.kArg s x m n)‖ ≤ ε)
    (h2 : ‖K' (d.kArg s x 0 0) - K (d.kArg s x 0 0)‖ ≤ ε) :
    ‖d.bd2 K' s x m n - d.bd2 K s x m n‖ ≤ ε := by
  unfold RecipLevel.bd2 RecipLevel.kArg at *
  by_cases hp : 0 < d.τ' s
  · simp only [if_pos hp, abs_of_pos hp] at h1 h2 ⊢
    have a := thetaBoundary_sub_le_pt K K' ε _ _ m n h1
    have b := thetaBoundary_sub_le_pt K K' ε _ _ 0 0 h2
    calc _ = ‖(thetaBoundary K' (d.z' s + s.2.1 * x) (d.τ' s) m n -
            thetaBoundary K (d.z' s + s.2.1 * x) (d.τ' s) m n) -
          (thetaBoundary K' (d.z' s + s.2.1 * x) (d.τ' s) 0 0 -
            thetaBoundary K (d.z' s + s.2.1 * x) (d.τ' s) 0 0)‖ := by congr 1; ring
      _ ≤ _ := (norm_sub_le _ _).trans (by push_cast at a b; linarith)
  · simp only [if_neg hp] at h1 h2 ⊢
    have hq : |d.τ' s| = -d.τ' s := abs_of_nonpos (not_lt.mp hp)
    rw [hq] at h1 h2
    have a := thetaBoundary_sub_le_pt K K' ε _ _ m n h1
    have b := thetaBoundary_sub_le_pt K K' ε _ _ 0 0 h2
    rw [← map_sub, RCLike.norm_conj]
    calc _ = ‖(thetaBoundary K' (-(d.z' s + s.2.1 * x)) (-d.τ' s) m n -
            thetaBoundary K (-(d.z' s + s.2.1 * x)) (-d.τ' s) m n) -
          (thetaBoundary K' (-(d.z' s + s.2.1 * x)) (-d.τ' s) 0 0 -
            thetaBoundary K (-(d.z' s + s.2.1 * x)) (-d.τ' s) 0 0)‖ := by congr 1; ring
      _ ≤ _ := (norm_sub_le _ _).trans (by push_cast at a b; linarith)

theorem schedLens_le_pred (s0 : RecipState) (n0 l : ℕ) :
    schedLens s0 n0 (l + 1) ≤ schedLens s0 n0 l := by
  have := schedLen_le_half (schedStates s0 l) (schedLens s0 n0 l)
  simp only [schedLens]
  omega

/-! ### The prefactor product with floors

Paper check: `m = ⌊2n|τ'|⌋ ≤ 2n|τ'|`, so when `m > 0`, `1/√(2|τ'|) ≤ √(n/m)`.  The floor gives the
inequality in the *right* direction; the product telescopes to `√(n₀/n_l)`.  Levels with `n_l = 0`
contribute `bd2 K s x 0 0 = 0`, so the product is only needed while `n_l > 0`. -/

theorem schedLens_succ_le (s : RecipState) (n : ℕ) :
    (schedLen s n : ℝ) ≤ 2 * n * |(schedLevel s).τ' s| :=
  Nat.floor_le (by positivity)

/-- One factor: if the next length is positive, `‖coeff2‖ ≤ √(n/m)`. -/
theorem coeff2_norm_le (s : RecipState) (n : ℕ) (x : ℝ) (hm : 0 < schedLen s n) :
    ‖(schedLevel s).coeff2 s x‖ ≤ Real.sqrt ((n : ℝ) / (schedLen s n : ℝ)) := by
  rw [coeff2_norm]
  have hmR : (0 : ℝ) < schedLen s n := by exact_mod_cast hm
  have hle := schedLens_succ_le s n
  have hnR : (0 : ℝ) < n := by
    have : 0 < n := by
      by_contra h
      have : n = 0 := by omega
      simp [schedLen, this] at hm
    exact_mod_cast this
  have hτ : 0 < |(schedLevel s).τ' s| := by
    by_contra h
    have : |(schedLevel s).τ' s| = 0 := le_antisymm (not_lt.mp h) (abs_nonneg _)
    rw [this] at hle
    linarith
  rw [one_div, ← Real.sqrt_inv]
  apply Real.sqrt_le_sqrt
  rw [inv_le_comm₀ (by positivity) (by positivity), inv_div, div_le_iff₀ hnR]
  nlinarith

/-- **Product bound with floors**: while the lengths stay positive,
`∏_{j<l} ‖coeff2_j‖ ≤ √(n₀ / n_l)`. -/
theorem sched_prod_le (s0 : RecipState) (n0 : ℕ) (x : ℝ) :
    ∀ l, 0 < schedLens s0 n0 l →
      ∏ j ∈ range l, ‖(schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x‖ ≤
        Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 l : ℝ)) := by
  intro l
  induction l with
  | zero =>
    intro h
    simp [schedLens] at h ⊢
    have : (n0 : ℝ) ≠ 0 := by exact_mod_cast h.ne'
    simp [this]
  | succ l ih =>
    intro hl
    have hl' : 0 < schedLens s0 n0 l := by
      have := schedLens_le_pred s0 n0 l
      omega
    rw [prod_range_succ]
    have h1 := ih hl'
    have h2 := coeff2_norm_le (schedStates s0 l) (schedLens s0 n0 l) x (by simpa [schedLens] using hl)
    have hpos : (0 : ℝ) < schedLens s0 n0 l := by exact_mod_cast hl'
    calc _ ≤ Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 l : ℝ)) *
          Real.sqrt ((schedLens s0 n0 l : ℝ) / (schedLens s0 n0 (l + 1) : ℝ)) :=
          mul_le_mul h1 (by simpa [schedLens] using h2) (norm_nonneg _) (Real.sqrt_nonneg _)
      _ = _ := by
        rw [← Real.sqrt_mul (by positivity)]
        congr 1
        field_simp

theorem bd2_zero (d : RecipLevel) (K : ℝ → ℂ) (s : RecipState) (x : ℝ) : d.bd2 K s x 0 0 = 0 := by
  unfold RecipLevel.bd2
  split_ifs <;> simp

/-- **Total boundary error of the scheduled iteration.**  If `K'` is `ε`-accurate at the boundary
arguments of every level with positive length, the accumulated boundary terms change by at most
`L √n₀ ε`.  No lower bound on `|τ'_l|` is needed: the floor makes `n_l ≥ 1` do the work. -/
theorem sched_total_error (s0 : RecipState) (n0 : ℕ) (K K' : ℕ → ℝ → ℂ) (L : ℕ) (x ε : ℝ)
    (hε : ∀ l < L, 0 < schedLens s0 n0 l →
      ‖(schedLevel (schedStates s0 l)).bd2 (K' l) (schedStates s0 l) x
          (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) -
        (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
          (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l)‖ ≤ ε) (hε0 : 0 ≤ ε) :
    ‖∑ l ∈ range L, (∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
          ((schedLevel (schedStates s0 l)).bd2 (K' l) (schedStates s0 l) x
              (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) -
            (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
              (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l))‖ ≤ L * Real.sqrt n0 * ε := by
  refine (norm_sum_le _ _).trans ?_
  have : ∀ l ∈ range L, ‖(∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
          ((schedLevel (schedStates s0 l)).bd2 (K' l) (schedStates s0 l) x
              (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) -
            (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
              (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l))‖ ≤ Real.sqrt n0 * ε := by
    intro l hl
    have hl' := mem_range.mp hl
    by_cases hpos : 0 < schedLens s0 n0 l
    · rw [norm_mul, norm_prod]
      have h1 := sched_prod_le s0 n0 x l hpos
      have h2 := hε l hl' hpos
      have hn : (1 : ℝ) ≤ schedLens s0 n0 l := by exact_mod_cast hpos
      have hs : Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 l : ℝ)) ≤ Real.sqrt n0 := by
        apply Real.sqrt_le_sqrt
        exact div_le_self (Nat.cast_nonneg _) hn
      exact mul_le_mul (h1.trans hs) h2 (norm_nonneg _) (Real.sqrt_nonneg _)
    · have h0 : schedLens s0 n0 l = 0 := by omega
      have h1 : schedLens s0 n0 (l + 1) = 0 := by
        have := schedLens_le_pred s0 n0 l
        omega
      rw [h0, h1, bd2_zero, bd2_zero]
      simp
      positivity
  calc _ ≤ ∑ l ∈ range L, Real.sqrt n0 * ε := sum_le_sum this
    _ = L * Real.sqrt n0 * ε := by simp; ring

end ThreeTen
end DirichletDivisor

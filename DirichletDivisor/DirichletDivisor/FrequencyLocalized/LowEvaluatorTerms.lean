module

public import DirichletDivisor.FrequencyLocalized.LowEvaluatorInstance

@[expose] public section

set_option linter.style.whitespace false

/-!
# Series-term ledger for the explicit low-band evaluator (first step of the cost model)

`thetaEval (kernelApprox p) n z τ` is a recursion of at most `⌊log₂ n⌋ + 1` levels
(`thetaEval`'s fuel); each level makes two kernel calls (`B(m,n)` and `B(0,0)`), and each kernel
call `kernelKt p τ u` is one `mordellKApprox` with the explicit parameters of `kernelBase`
(`K = 11(p+7)`, `N = p+L+4+K`, `m = 7N+6+K`, `Jr = p+7`, `L = kernelLog τ`) plus at most two
`kernelG` shifts.

This file counts *series terms* — the number of elementary summands the evaluator forms — and
proves polynomial bounds in `p` and `L`:

* one kernel call has at most `2356 (p+L+7)²` terms (`kernelBaseTerms_le`);
* the whole evaluator has at most `4720 (⌊log₂ n⌋+1)(p+Lmax+7)²` terms (`thetaEvalTerms_le`),
  where `Lmax` bounds `kernelLog τ_j` over the levels;
* with `p, Lmax ≤ A(log₂ N + 1)` and `n ≤ N` this is `≤ 4720 (2A+7)² (log₂ N + 1)³`
  (`thetaEvalTerms_polylog`).

Honest scope: this is a term count, not a bit count.  Turning each term into fixed-point
operations (`FixedPointArith`, `FixedPointHorner.expI`) and bounding the working precision is a
separate step; the hypothesis `kernelLog τ_j ≤ Lmax` on the recursion's `τ_j` is also still open.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The parameters of `kernelBase`. -/
def kernelK (p : ℕ) : ℕ := 11 * (p + 7)
def kernelN (p L : ℕ) : ℕ := p + L + 4 + kernelK p
def kernelM (p L : ℕ) : ℕ := 7 * kernelN p L + (6 + kernelK p)
def kernelJr (p : ℕ) : ℕ := p + 7

/-- Terms in one `mordellKApprox`: two half-sums of `K` Watson/entire series (at most `m + N`
terms each) plus two Taylor remainders of `Jr` terms. -/
def kernelBaseTerms (p L : ℕ) : ℕ :=
  2 * (kernelK p * (kernelM p L + kernelN p L)) + 2 * kernelJr p

/-- Terms in one `kernelKt` call: the base evaluation plus at most two `kernelG` shifts. -/
def kernelKtTerms (p L : ℕ) : ℕ := kernelBaseTerms p L + 2

/-- Terms in the whole recursive evaluator: per level two kernel calls plus a constant number of
phase factors. -/
def thetaEvalTerms (p Lmax n : ℕ) : ℕ :=
  (Nat.log 2 n + 1) * (2 * kernelKtTerms p Lmax + 4)

theorem kernelBaseTerms_le (p L : ℕ) : kernelBaseTerms p L ≤ 2356 * (p + L + 7) ^ 2 := by
  have hK : kernelK p ≤ 11 * (p + L + 7) := by unfold kernelK; omega
  have hMN : kernelM p L + kernelN p L ≤ 107 * (p + L + 7) := by
    unfold kernelM kernelN kernelK; omega
  have h := Nat.mul_le_mul hK hMN
  have hs : p + L + 7 ≤ (p + L + 7) * (p + L + 7) :=
    Nat.le_mul_of_pos_left _ (by omega)
  unfold kernelBaseTerms kernelJr
  nlinarith [h, hs]

theorem thetaEvalTerms_le (p Lmax n : ℕ) :
    thetaEvalTerms p Lmax n ≤ 4720 * (Nat.log 2 n + 1) * (p + Lmax + 7) ^ 2 := by
  have h := kernelBaseTerms_le p Lmax
  have hs : 1 ≤ (p + Lmax + 7) ^ 2 := Nat.one_le_pow _ _ (by omega)
  unfold thetaEvalTerms kernelKtTerms
  have : 2 * (kernelBaseTerms p Lmax + 2) + 4 ≤ 4720 * (p + Lmax + 7) ^ 2 := by
    nlinarith [h, hs]
  calc (Nat.log 2 n + 1) * (2 * (kernelBaseTerms p Lmax + 2) + 4)
      ≤ (Nat.log 2 n + 1) * (4720 * (p + Lmax + 7) ^ 2) := Nat.mul_le_mul_left _ this
    _ = _ := by ring


/-- **Scale bound.**  If `1 ≤ 2 n τ` (i.e. the dual length `⌊2nτ⌋` is positive) then
`kernelLog τ ≤ ⌊log₂ n⌋ + 1`. -/
theorem kernelLog_le_of_dual_pos (n : ℕ) (τ : ℝ) (hτ : 0 < τ) (h : 1 ≤ 2 * (n : ℝ) * τ) :
    kernelLog τ ≤ Nat.log 2 n + 1 := by
  unfold kernelLog
  have h1 : 1 / (2 * τ) ≤ (n : ℝ) := by
    rw [div_le_iff₀ (by positivity)]; linarith
  have h2 : ⌈1 / (2 * τ)⌉₊ ≤ n := Nat.ceil_le.2 h1
  have := Nat.log_mono_right (b := 2) h2
  omega

/-- **Polylogarithmic term count.**  If the accuracy exponent `p` and the kernel scale bound
`Lmax` are both `≤ A (log₂ N + 1)` and `n ≤ N`, the evaluator forms at most
`4720 (2A+7)² (log₂ N + 1)³` series terms. -/
theorem thetaEvalTerms_polylog (A p Lmax n N : ℕ) (hp : p ≤ A * (Nat.log 2 N + 1))
    (hL : Lmax ≤ A * (Nat.log 2 N + 1)) (hn : n ≤ N) :
    thetaEvalTerms p Lmax n ≤ 4720 * (2 * A + 7) ^ 2 * (Nat.log 2 N + 1) ^ 3 := by
  have h1 := thetaEvalTerms_le p Lmax n
  have hlog : Nat.log 2 n ≤ Nat.log 2 N := Nat.log_mono_right hn
  have hs : p + Lmax + 7 ≤ (2 * A + 7) * (Nat.log 2 N + 1) := by nlinarith [Nat.zero_le (Nat.log 2 N)]
  have h2 : (p + Lmax + 7) ^ 2 ≤ ((2 * A + 7) * (Nat.log 2 N + 1)) ^ 2 := Nat.pow_le_pow_left hs 2
  calc thetaEvalTerms p Lmax n ≤ 4720 * (Nat.log 2 n + 1) * (p + Lmax + 7) ^ 2 := h1
    _ ≤ 4720 * (Nat.log 2 N + 1) * ((2 * A + 7) * (Nat.log 2 N + 1)) ^ 2 :=
        Nat.mul_le_mul (Nat.mul_le_mul_left _ (by omega)) h2
    _ = _ := by ring


/-- **Kernel-term count with the scale bound folded in.**  Every kernel call of `thetaEvalAux`
has `1 ≤ 2nτ` (`kernelLog_le_of_dual_pos`), so `Lmax = ⌊log₂ n⌋ + 1` suffices, and the term count
is polylogarithmic in `N ≥ n` once `p ≤ A (log₂ N + 1)` with `1 ≤ A`. -/
theorem thetaEvalTerms_polylog_auto (A p n N : ℕ) (hA : 1 ≤ A)
    (hp : p ≤ A * (Nat.log 2 N + 1)) (hn : n ≤ N) :
    thetaEvalTerms p (Nat.log 2 n + 1) n ≤ 4720 * (2 * A + 7) ^ 2 * (Nat.log 2 N + 1) ^ 3 := by
  apply thetaEvalTerms_polylog A p _ n N hp _ hn
  have hlog : Nat.log 2 n ≤ Nat.log 2 N := Nat.log_mono_right hn
  nlinarith [Nat.zero_le (Nat.log 2 N)]


/-! ### A cost recursion mirroring `thetaEvalAux` -/

/-- Terms per recursion level at kernel scale `L`. -/
def thetaLevelTerms (p L : ℕ) : ℕ := 2 * kernelKtTerms p L + 4

theorem thetaLevelTerms_mono (p : ℕ) {L L' : ℕ} (h : L ≤ L') :
    thetaLevelTerms p L ≤ thetaLevelTerms p L' := by
  unfold thetaLevelTerms kernelKtTerms kernelBaseTerms kernelM kernelN
  have h1 : 7 * (p + L + 4 + kernelK p) + (6 + kernelK p) +
      (p + L + 4 + kernelK p) ≤
      7 * (p + L' + 4 + kernelK p) + (6 + kernelK p) + (p + L' + 4 + kernelK p) := by omega
  have := Nat.mul_le_mul_left (kernelK p) h1
  omega

/-- Series-term cost of `thetaEvalAux`, following its branches: free for `n = 0`, `n` terms for
a direct sum, and one level's kernel work plus the recursive cost otherwise. -/
noncomputable def thetaEvalCostAux (p : ℕ) : ℕ → ℕ → ℝ → ℝ → ℕ
  | 0, _, _, _ => 0
  | f + 1, n, z, τ =>
    if n = 0 then 0
    else if τ ≤ 0 then n
    else if 2 * (n : ℝ) * τ < 1 then n
    else thetaLevelTerms p (Nat.log 2 n + 1) +
      thetaEvalCostAux p f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1

/-- **Cost bound for the recursion**: `n` direct-sum terms at worst plus `f` levels. -/
theorem thetaEvalCostAux_le (p : ℕ) :
    ∀ (f n : ℕ) (z τ : ℝ), 0 ≤ τ → τ ≤ 1 / 4 →
      thetaEvalCostAux p f n z τ ≤ n + f * thetaLevelTerms p (Nat.log 2 n + 1) := by
  intro f
  induction f with
  | zero => intro n z τ _ _; simp [thetaEvalCostAux]
  | succ f ih =>
    intro n z τ h0 h1
    unfold thetaEvalCostAux
    by_cases hn : n = 0
    · simp [hn]
    by_cases ht : τ ≤ 0
    · simp [hn, ht]
    by_cases hs : 2 * (n : ℝ) * τ < 1
    · simp [hn, ht, hs]
    simp only [hn, ht, hs, if_false]
    obtain ⟨_, hb2, hb3⟩ := thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))
    have hih := ih (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1 hb2 hb3
    have hm : 2 * thetaDualLen n τ ≤ n := dual_length_le_half n τ h0 h1
    have hlog : Nat.log 2 (thetaDualLen n τ) ≤ Nat.log 2 n :=
      Nat.log_mono_right (by omega)
    have hmono := thetaLevelTerms_mono p (Nat.succ_le_succ hlog)
    have := Nat.mul_le_mul_left f hmono
    nlinarith [hih, this]

/-- The cost of `thetaEval`: the recursion on normalised arguments, with the full fuel. -/
noncomputable def thetaEvalCost (p n : ℕ) (z τ : ℝ) : ℕ :=
  thetaEvalCostAux p (Nat.log 2 n + 1) n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1

/-- **Total series terms of `thetaEval`**: at most `n` (a possible direct sum) plus the
level ledger.  The direct sum can only occur at the leaf or when the normalised `τ` is below
`1/(2n)`. -/
theorem thetaEvalCost_le (p n : ℕ) (z τ : ℝ) :
    thetaEvalCost p n z τ ≤ n + thetaEvalTerms p (Nat.log 2 n + 1) n := by
  obtain ⟨_, hb2, hb3⟩ := thetaNormalize_bounds z τ
  have := thetaEvalCostAux_le p (Nat.log 2 n + 1) n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1 hb2 hb3
  have e : thetaEvalTerms p (Nat.log 2 n + 1) n =
      (Nat.log 2 n + 1) * thetaLevelTerms p (Nat.log 2 n + 1) := rfl
  rw [e]
  exact this

end ThreeTen
end DirichletDivisor

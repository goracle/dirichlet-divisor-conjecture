import DirichletDivisor.Sladkey.SurvHexLoopRange

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Formal model of the top-level root loop

This file formalizes the exact integer tests in `weighted_sladkey.py`'s
`weighted_half_region`, with the default `C1 = 1`:

* `x_min = min(ceil_cuberoot(2*n), floor(sqrt n))`;
* at candidate `a1 = s+1`, `x4 = floor(sqrt(n/a1))`;
* the loop stops at the first `a1 >= 2` for which `x4 <= x_min` or
  `x4 >= floor(sqrt n)`.

The upper stop branch is impossible for `n >= 9`.  Consequently the first
failed candidate determines a contiguous emitted root interval `1,...,R`.
The definition `ceilCubeRoot` uses the least-natural-number characterization
of the Python binary-search routine, rather than formalizing its implementation
steps separately.
-/

/-- There is always a natural number whose cube is at least `m`. -/
private theorem exists_nat_cube_ge (m : ℕ) : ∃ k : ℕ, m ≤ k ^ 3 := by
  refine ⟨m + 1, ?_⟩
  have hm : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg _
  have hm2 : 0 ≤ (m : ℝ) ^ 2 := sq_nonneg _
  have hm3 : 0 ≤ (m : ℝ) ^ 3 := by positivity
  have h : (m : ℝ) ≤ ((m : ℝ) + 1) ^ 3 := by nlinarith [hm, hm2, hm3]
  exact_mod_cast h

/-- Least natural `k` with `m ≤ k^3`, i.e. the mathematical `ceil_cuberoot m`. -/
noncomputable def ceilCubeRoot (m : ℕ) : ℕ :=
  Nat.find (exists_nat_cube_ge m)

theorem ceilCubeRoot_spec (m : ℕ) : m ≤ ceilCubeRoot m ^ 3 :=
  Nat.find_spec (exists_nat_cube_ge m)

theorem ceilCubeRoot_le_of_cube (m k : ℕ) (h : m ≤ k ^ 3) :
    ceilCubeRoot m ≤ k :=
  Nat.find_min' (exists_nat_cube_ge m) h

/-- The Python top-level cutoff with its default `C1 = 1`. -/
noncomputable def rootLoopXMin (n : ℕ) : ℕ :=
  min (ceilCubeRoot (2 * n)) (Nat.sqrt n)

/-- For the scale used in the lower-bound theorem, the code's cutoff is at most `2t`. -/
theorem rootLoopXMin_le_two_t (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht800 : 800 ≤ t) :
    (rootLoopXMin n : ℝ) ≤ 2 * t := by
  have ht : 0 < t := by linarith
  have hceil_low : t ≤ (Nat.ceil t : ℝ) := Nat.le_ceil t
  have hceil800 : (800 : ℝ) ≤ (Nat.ceil t : ℝ) := le_trans ht800 hceil_low
  have hceil_nat : 800 ≤ Nat.ceil t := by exact_mod_cast hceil800
  have hceil_pos : 1 ≤ Nat.ceil t := by omega
  let k : ℕ := 2 * (Nat.ceil t - 1)
  have hkc : (k : ℝ) = 2 * ((Nat.ceil t : ℝ) - 1) := by
    simp [k, Nat.cast_sub hceil_pos]
  have hklow : (3 / 2 : ℝ) * t ≤ (k : ℝ) := by
    rw [hkc]
    linarith [ht800, hceil_low]
  have hkhi : (k : ℝ) ≤ 2 * t := by
    rw [hkc]
    have hceil_up : (Nat.ceil t : ℝ) < t + 1 := Nat.ceil_lt_add_one ht.le
    linarith
  have hcoef : (2 : ℝ) * t ^ 3 ≤ ((3 / 2 : ℝ) * t) ^ 3 := by
    have ht3 : 0 ≤ t ^ 3 := by positivity
    nlinarith [ht3]
  have hpow : ((3 / 2 : ℝ) * t) ^ 3 ≤ (k : ℝ) ^ 3 :=
    pow_le_pow_left₀ (by positivity) hklow 3
  have hcubeR : (2 : ℝ) * (n : ℝ) ≤ (k : ℝ) ^ 3 := by
    rw [hn]
    exact le_trans hcoef hpow
  have hcubeN : 2 * n ≤ k ^ 3 := by exact_mod_cast hcubeR
  have hq : ceilCubeRoot (2 * n) ≤ k :=
    ceilCubeRoot_le_of_cube (2 * n) k hcubeN
  have hqR : (ceilCubeRoot (2 * n) : ℝ) ≤ (k : ℝ) := by exact_mod_cast hq
  have hmin : rootLoopXMin n ≤ ceilCubeRoot (2 * n) := by
    exact min_le_left _ _
  have hminR : (rootLoopXMin n : ℝ) ≤ (ceilCubeRoot (2 * n) : ℝ) := by
    exact_mod_cast hmin
  exact hminR.trans (hqR.trans hkhi)

/-- The lower-cutoff failure in the actual top-level loop. -/
def rootLoopStopCondition (n xmin a1 : ℕ) : Prop :=
  2 ≤ a1 ∧ Nat.sqrt (n / a1) ≤ xmin

private theorem exists_rootLoopStopCondition (n xmin : ℕ) :
    ∃ a1 : ℕ, rootLoopStopCondition n xmin a1 := by
  refine ⟨n + 2, ?_⟩
  change 2 ≤ n + 2 ∧ Nat.sqrt (n / (n + 2)) ≤ xmin
  have hdiv : n / (n + 2) = 0 := Nat.div_eq_of_lt (by omega)
  simp [hdiv]

/-- The first candidate at which the loop's lower-cutoff test fails. -/
noncomputable def rootLoopStopA1 (n xmin : ℕ) : ℕ := by
  classical
  exact Nat.find (exists_rootLoopStopCondition n xmin)

theorem rootLoopStopA1_spec (n xmin : ℕ) :
    2 ≤ rootLoopStopA1 n xmin ∧
      Nat.sqrt (n / rootLoopStopA1 n xmin) ≤ xmin := by
  classical
  change rootLoopStopCondition n xmin (rootLoopStopA1 n xmin)
  unfold rootLoopStopA1
  exact Nat.find_spec (exists_rootLoopStopCondition n xmin)

theorem rootLoopStopA1_min (n xmin a1 : ℕ)
    (ha1 : 2 ≤ a1) (hfail : Nat.sqrt (n / a1) ≤ xmin) :
    rootLoopStopA1 n xmin ≤ a1 := by
  classical
  change Nat.find (exists_rootLoopStopCondition n xmin) ≤ a1
  exact Nat.find_min' (exists_rootLoopStopCondition n xmin) ⟨ha1, hfail⟩

/-- The last root index emitted before the first failed `a1` candidate. -/
noncomputable def rootLoopLastRoot (n xmin : ℕ) : ℕ :=
  rootLoopStopA1 n xmin - 2

theorem rootLoopLastRoot_add_two (n xmin : ℕ) :
    rootLoopLastRoot n xmin + 2 = rootLoopStopA1 n xmin := by
  unfold rootLoopLastRoot
  exact Nat.sub_add_cancel (rootLoopStopA1_spec n xmin).1

/-- Every index in `1,...,R` passes both strict loop tests, where `R` is
one less than the first failed `a1` candidate. -/
theorem rootLoop_candidate_emitted
    (n xmin s : ℕ) (hn9 : 9 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n xmin) :
    xmin < Nat.sqrt (n / (s + 1)) ∧
      Nat.sqrt (n / (s + 1)) < Nat.sqrt n := by
  have hstopIndex : s + 1 < rootLoopStopA1 n xmin := by
    have hEq := rootLoopLastRoot_add_two n xmin
    omega
  have hnot : ¬ (2 ≤ s + 1 ∧ Nat.sqrt (n / (s + 1)) ≤ xmin) := by
    classical
    change ¬ rootLoopStopCondition n xmin (s + 1)
    unfold rootLoopStopA1 at hstopIndex
    exact Nat.find_min (exists_rootLoopStopCondition n xmin) hstopIndex
  have hlow : xmin < Nat.sqrt (n / (s + 1)) := by
    by_contra h
    exact hnot ⟨by omega, Nat.le_of_not_gt h⟩
  exact ⟨hlow, rootCandidate_lt_xmax n s hn9 hs⟩

/-- Thus the top-level loop emits exactly a contiguous initial segment of root
indices, up to its first failed candidate. -/
theorem rootLoop_all_emitted
    (n xmin : ℕ) (hn9 : 9 ≤ n) :
    ∀ s ∈ Finset.Icc 1 (rootLoopLastRoot n xmin),
      xmin < Nat.sqrt (n / (s + 1)) ∧
        Nat.sqrt (n / (s + 1)) < Nat.sqrt n := by
  intro s hs
  have hs' := Finset.mem_Icc.mp hs
  exact rootLoop_candidate_emitted n xmin s hn9 hs'.1 hs'.2

/-- The stop test at `R+1` is the first failed candidate `a1 = R+2`. -/
theorem rootLoopLastRoot_stop
    (n xmin : ℕ) :
    Nat.sqrt (n / (rootLoopLastRoot n xmin + 2)) ≤ xmin := by
  rw [rootLoopLastRoot_add_two]
  exact (rootLoopStopA1_spec n xmin).2

/-- The actual default-cutoff loop reaches every requested index in the
small-scale interval used by the survival theorem. -/
theorem rootLoopLastRoot_ge_X_of_smallScale
    (n X : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    X ≤ rootLoopLastRoot n (rootLoopXMin n) := by
  have ht800 : 800 ≤ t :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
  have hxmin : (rootLoopXMin n : ℝ) ≤ 2 * t :=
    rootLoopXMin_le_two_t n t hn ht800
  have hstop :
      Nat.sqrt (n / (rootLoopLastRoot n (rootLoopXMin n) + 2)) ≤ rootLoopXMin n :=
    rootLoopLastRoot_stop n (rootLoopXMin n)
  exact rootLoop_range_bound_of_smallScale n X (rootLoopXMin n)
    (rootLoopLastRoot n (rootLoopXMin n)) t hn ht hXt2 hXsmall hxmin (Or.inl hstop)

end Sladkey
end DirichletDivisor

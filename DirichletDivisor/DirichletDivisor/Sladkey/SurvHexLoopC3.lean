import DirichletDivisor.Sladkey.SurvHexLoopHeadTailUpper

set_option linter.style.whitespace false

/-!
# Top-loop cutoff with `C1 = 3`: the tail is empty

With the Python default `C1 = 1` the top loop emits roots up to about `0.63 t`,
but `RootDataWide` (and hence the weighted certificate machinery) only covers
roots `s` with `s + 1 ≤ t / 10`.  With `C1 = 3` the cutoff is
`min (3 * ceilCubeRoot (2 n)) (sqrt n) ≥ 3.6 t`, so every emitted root satisfies
`s + 1 ≤ t / 12.96`, which lies inside the head interval
`1 .. rootLoopHeadLimit t`.  Hence there is no tail.

This file is additive: it does not touch `rootLoopXMin`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The Python top-level cutoff with `C1 = 3`. -/
noncomputable def rootLoopXMin3 (n : ℕ) : ℕ :=
  min (3 * ceilCubeRoot (2 * n)) (Nat.sqrt n)

/-- `ceilCubeRoot (2 n) ≥ (6/5) t` when `n = t³` (since `(6/5)³ < 2`). -/
theorem ceilCubeRoot_two_mul_lower (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) :
    (6 / 5 : ℝ) * t ≤ (ceilCubeRoot (2 * n) : ℝ) := by
  by_contra hlt
  push_neg at hlt
  have hspec : 2 * n ≤ ceilCubeRoot (2 * n) ^ 3 := ceilCubeRoot_spec (2 * n)
  have hspecR : (2 : ℝ) * (n : ℝ) ≤ (ceilCubeRoot (2 * n) : ℝ) ^ 3 := by
    exact_mod_cast hspec
  have hpow : (ceilCubeRoot (2 * n) : ℝ) ^ 3 ≤ ((6 / 5 : ℝ) * t) ^ 3 :=
    pow_le_pow_left₀ (Nat.cast_nonneg _) hlt.le 3
  have ht3 : 0 < t ^ 3 := by positivity
  rw [hn] at hspecR
  nlinarith [hpow, hspecR, ht3]

/-- `ceilCubeRoot (2 n) ≤ 2 t` for `n = t³`, `t ≥ 800` (same argument as
`rootLoopXMin_le_two_t`). -/
theorem ceilCubeRoot_two_mul_upper (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht800 : 800 ≤ t) :
    (ceilCubeRoot (2 * n) : ℝ) ≤ 2 * t := by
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
  exact hqR.trans hkhi

/-- The `C1 = 3` cutoff is at most `6 t`. -/
theorem rootLoopXMin3_le_six_t (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht800 : 800 ≤ t) :
    (rootLoopXMin3 n : ℝ) ≤ 6 * t := by
  have h1 : rootLoopXMin3 n ≤ 3 * ceilCubeRoot (2 * n) := min_le_left _ _
  have h1R : (rootLoopXMin3 n : ℝ) ≤ 3 * (ceilCubeRoot (2 * n) : ℝ) := by
    exact_mod_cast h1
  have h2 := ceilCubeRoot_two_mul_upper n t hn ht800
  linarith

/-- Any root candidate that passes the `C1 = 3` cutoff test satisfies
`(324/25)(R+1) ≤ t`. -/
private theorem xMin3_candidate_bound (n R : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hpass : rootLoopXMin3 n < Nat.sqrt (n / (R + 1)))
    (hlt : rootLoopXMin3 n < Nat.sqrt n) :
    (324 / 25 : ℝ) * ((R : ℝ) + 1) ≤ t := by
  have hxm : rootLoopXMin3 n = 3 * ceilCubeRoot (2 * n) := by
    unfold rootLoopXMin3 at hlt ⊢
    rcases le_total (3 * ceilCubeRoot (2 * n)) (Nat.sqrt n) with h | h
    · exact min_eq_left h
    · rw [min_eq_right h] at hlt
      exact absurd hlt (lt_irrefl _)
  have hsq : (rootLoopXMin3 n + 1) ^ 2 ≤ n / (R + 1) :=
    Nat.le_sqrt'.1 (by omega)
  have hmul : (rootLoopXMin3 n + 1) ^ 2 * (R + 1) ≤ n :=
    (Nat.le_div_iff_mul_le (by omega)).1 hsq
  have hmulR :
      (((rootLoopXMin3 n : ℝ) + 1) ^ 2) * ((R : ℝ) + 1) ≤ (n : ℝ) := by
    exact_mod_cast hmul
  have hc := ceilCubeRoot_two_mul_lower n t hn ht
  have hxR : (18 / 5 : ℝ) * t ≤ (rootLoopXMin3 n : ℝ) + 1 := by
    rw [hxm]
    push_cast
    linarith
  have hsqR : ((18 / 5 : ℝ) * t) ^ 2 ≤ ((rootLoopXMin3 n : ℝ) + 1) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hxR 2
  have hRnn : (0 : ℝ) ≤ (R : ℝ) + 1 := by positivity
  have h1 : ((18 / 5 : ℝ) * t) ^ 2 * ((R : ℝ) + 1) ≤ t ^ 3 := by
    calc ((18 / 5 : ℝ) * t) ^ 2 * ((R : ℝ) + 1)
        ≤ ((rootLoopXMin3 n : ℝ) + 1) ^ 2 * ((R : ℝ) + 1) :=
          mul_le_mul_of_nonneg_right hsqR hRnn
      _ ≤ (n : ℝ) := hmulR
      _ = t ^ 3 := hn
  have h2 : ((324 / 25 : ℝ) * ((R : ℝ) + 1)) * t ^ 2 ≤ t * t ^ 2 := by
    calc ((324 / 25 : ℝ) * ((R : ℝ) + 1)) * t ^ 2
        = ((18 / 5 : ℝ) * t) ^ 2 * ((R : ℝ) + 1) := by ring
      _ ≤ t ^ 3 := h1
      _ = t * t ^ 2 := by ring
  exact le_of_mul_le_mul_right h2 (by positivity)

/-- With `C1 = 3` every emitted root lies in the head interval: no tail. -/
theorem rootLoopLastRoot_xMin3_le_head (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht800 : 800 ≤ t) :
    rootLoopLastRoot n (rootLoopXMin3 n) ≤ rootLoopHeadLimit t := by
  have ht : 0 < t := by linarith
  by_cases hR0 : rootLoopLastRoot n (rootLoopXMin3 n) = 0
  · rw [hR0]
    exact Nat.zero_le _
  have hR1 : 1 ≤ rootLoopLastRoot n (rootLoopXMin3 n) := Nat.pos_of_ne_zero hR0
  have hn9 : 9 ≤ n := by
    have ht2 : (800 : ℝ) * 800 ≤ t ^ 2 := by nlinarith
    have h9 : (9 : ℝ) ≤ t ^ 3 := by nlinarith
    have h9' : (9 : ℝ) ≤ (n : ℝ) := by rw [hn]; exact h9
    exact_mod_cast h9'
  have hpass := rootLoop_candidate_emitted n (rootLoopXMin3 n)
    (rootLoopLastRoot n (rootLoopXMin3 n)) hn9 hR1 le_rfl
  have hb := xMin3_candidate_bound n (rootLoopLastRoot n (rootLoopXMin3 n)) t hn ht
    hpass.1 (lt_trans hpass.1 hpass.2)
  have hspec := rootLoopHeadLimit_spec t (by linarith)
  have hhead : t / 11 ≤ (rootLoopHeadLimit t : ℝ) := hspec.2.2.1
  have hR : (rootLoopLastRoot n (rootLoopXMin3 n) : ℝ) ≤ (rootLoopHeadLimit t : ℝ) := by
    linarith
  exact_mod_cast hR

/-- Small-scale cut for a cutoff of size at most `6 t`. -/
theorem rootCut_of_smallScale_six
    (n X xmin : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hxmin : (xmin : ℝ) ≤ 6 * t) :
    xmin < Nat.sqrt (n / (X + 1)) := by
  have ht800 : 800 ≤ t :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
  have hsmall : (9 : ℝ) / 10000000 * t + 1 ≤ t / 100 := by linarith
  have hcap :
      (7 * t) ^ 2 * ((9 : ℝ) / 10000000 * t + 1) < t ^ 3 := by
    calc (7 * t) ^ 2 * ((9 : ℝ) / 10000000 * t + 1)
        ≤ (7 * t) ^ 2 * (t / 100) :=
          mul_le_mul_of_nonneg_left hsmall (sq_nonneg _)
      _ = (49 / 100 : ℝ) * t ^ 3 := by ring
      _ < t ^ 3 := by nlinarith [pow_pos ht 3]
  have hXplus : (X : ℝ) + 1 ≤ (9 : ℝ) / 10000000 * t + 1 := by
    linarith
  have hprodX : (7 * t) ^ 2 * ((X : ℝ) + 1) < t ^ 3 := by
    calc (7 * t) ^ 2 * ((X : ℝ) + 1)
        ≤ (7 * t) ^ 2 * ((9 : ℝ) / 10000000 * t + 1) :=
          mul_le_mul_of_nonneg_left hXplus (sq_nonneg _)
      _ < t ^ 3 := hcap
  have hminPlus : (xmin : ℝ) + 1 ≤ 7 * t := by linarith
  have hminSq : ((xmin : ℝ) + 1) ^ 2 ≤ (7 * t) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hminPlus 2
  have hfinalR : ((xmin : ℝ) + 1) ^ 2 * ((X : ℝ) + 1) < (n : ℝ) := by
    calc ((xmin : ℝ) + 1) ^ 2 * ((X : ℝ) + 1)
        ≤ (7 * t) ^ 2 * ((X : ℝ) + 1) :=
          mul_le_mul_of_nonneg_right hminSq (by positivity)
      _ < t ^ 3 := hprodX
      _ = (n : ℝ) := hn.symm
  have hfinalN : (xmin + 1) ^ 2 * (X + 1) < n := by
    exact_mod_cast hfinalR
  have hdiv : (xmin + 1) ^ 2 ≤ n / (X + 1) := by
    apply (Nat.le_div_iff_mul_le (by omega : 0 < X + 1)).2
    exact hfinalN.le
  have hroot : xmin + 1 ≤ Nat.sqrt (n / (X + 1)) := Nat.le_sqrt'.2 hdiv
  omega

/-- With `C1 = 3`, the loop still reaches every small-scale index `X`. -/
theorem rootLoopLastRoot_ge_X_of_smallScale3
    (n X : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    X ≤ rootLoopLastRoot n (rootLoopXMin3 n) := by
  have ht800 : 800 ≤ t :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
  have hn9 : 9 ≤ n := by
    have ht2 : (800 : ℝ) * 800 ≤ t ^ 2 := by nlinarith
    have h9 : (9 : ℝ) ≤ t ^ 3 := by nlinarith
    have h9' : (9 : ℝ) ≤ (n : ℝ) := by rw [hn]; exact h9
    exact_mod_cast h9'
  have hxmin := rootLoopXMin3_le_six_t n t hn ht800
  have hXcut := rootCut_of_smallScale_six n X (rootLoopXMin3 n) t hn ht hXt2
    hXsmall hxmin
  exact rootLoop_prefix_of_stop n (rootLoopXMin3 n) (rootLoopLastRoot n (rootLoopXMin3 n))
    X hn9 (Or.inl (rootLoopLastRoot_stop n (rootLoopXMin3 n))) hXcut

end Sladkey
end DirichletDivisor

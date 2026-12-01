import DirichletDivisor.Sladkey.SurvHexLoopRootSize
import DirichletDivisor.Sladkey.RootSpan
import DirichletDivisor.Sladkey.HWH
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
A weak, endpoint-free form of the root floor-gap lemma.

The square bounds and x5 ≤ x2 imply
s (x2-x5) ≤ y5-y2 ≤ (s+1) (x2-x5).
Unlike the stronger rootGap_of_floor_dominance result, this only gives the
non-strict inequalities needed for nonnegative dimensions and the exact span identity.
-/
theorem rootLoop_floor_gap_weak
    (n s x2 x5 y2 y5 : ℕ)
    (hs : 0 < s) (hx2 : 0 < x2) (hx5 : 0 < x5)
    (hx5x2 : x5 ≤ x2)
    (hy2 : y2 = n / x2) (hy5 : y5 = n / x5)
    (hSqLo : s * x2 * x2 ≤ n)
    (hSqHi : n < (s + 1) * x5 * x5) :
    (s : ℤ) * ((x2 : ℤ) - (x5 : ℤ)) ≤ (y5 : ℤ) - (y2 : ℤ) ∧
      (y5 : ℤ) - (y2 : ℤ) ≤ ((s : ℤ) + 1) * ((x2 : ℤ) - (x5 : ℤ)) := by
  let d : ℕ := x2 - x5
  have hxd : x2 = d + x5 := by
    dsimp [d]
    omega
  have hd0 : 0 ≤ (d : ℝ) := by positivity
  have hdR : (x2 : ℝ) = (d : ℝ) + x5 := by
    exact_mod_cast hxd
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hx2R : (0 : ℝ) < x2 := by exact_mod_cast hx2
  have hx5R : (0 : ℝ) < x5 := by exact_mod_cast hx5
  have hden : (0 : ℝ) < (x2 : ℝ) * x5 := mul_pos hx2R hx5R

  have hprodLo : s * x2 * x5 ≤ n := by
    calc
      s * x2 * x5 ≤ s * x2 * x2 := by
        exact Nat.mul_le_mul_left (s * x2) hx5x2
      _ ≤ n := hSqLo
  have hprodHi : n < (s + 1) * x2 * x5 := by
    have hmul : (s + 1) * x5 * x5 ≤ (s + 1) * x2 * x5 := by
      calc
        (s + 1) * x5 * x5 = ((s + 1) * x5) * x5 := by ring
        _ ≤ ((s + 1) * x5) * x2 :=
          Nat.mul_le_mul_left ((s + 1) * x5) hx5x2
        _ = (s + 1) * x2 * x5 := by ring
    exact hSqHi.trans_le hmul

  have hprodLoR : (s : ℝ) * x2 * x5 ≤ (n : ℝ) := by
    exact_mod_cast hprodLo
  have hprodHiR : (n : ℝ) < ((s : ℝ) + 1) * x2 * x5 := by
    exact_mod_cast hprodHi
  have hRatioLo : (s : ℝ) ≤ (n : ℝ) / ((x2 : ℝ) * x5) := by
    apply (le_div_iff₀ hden).2
    nlinarith [hprodLoR]
  have hRatioHi : (n : ℝ) / ((x2 : ℝ) * x5) < (s : ℝ) + 1 := by
    exact (div_lt_iff₀ hden).2 (by nlinarith [hprodHiR])

  have hBase : (n : ℝ) / x5 - (n : ℝ) / x2 =
      ((n : ℝ) / ((x2 : ℝ) * x5)) * (d : ℝ) := by
    rw [hdR]
    field_simp
    ring
  have hBaseLo : (s : ℝ) * d ≤
      (n : ℝ) / x5 - (n : ℝ) / x2 := by
    rw [hBase]
    exact mul_le_mul_of_nonneg_right hRatioLo hd0
  have hBaseHi : (n : ℝ) / x5 - (n : ℝ) / x2 ≤
      ((s : ℝ) + 1) * d := by
    rw [hBase]
    exact mul_le_mul_of_nonneg_right hRatioHi.le hd0

  have hY2lo : (n : ℝ) / x2 < (y2 : ℝ) + 1 := by
    rw [hy2]
    exact real_div_lt_natdiv_add_one n x2 hx2
  have hY2hi : (y2 : ℝ) ≤ (n : ℝ) / x2 := by
    rw [hy2]
    exact Nat.cast_div_le
  have hY5lo : (n : ℝ) / x5 < (y5 : ℝ) + 1 := by
    rw [hy5]
    exact real_div_lt_natdiv_add_one n x5 hx5
  have hY5hi : (y5 : ℝ) ≤ (n : ℝ) / x5 := by
    rw [hy5]
    exact Nat.cast_div_le

  have hLoR : (s : ℝ) * d - 1 < (y5 : ℝ) - y2 := by
    linarith [hBaseLo, hY5lo, hY2hi]
  have hHiR : (y5 : ℝ) - y2 < ((s : ℝ) + 1) * d + 1 := by
    linarith [hBaseHi, hY5hi, hY2lo]
  have hLoZ : (s : ℤ) * (d : ℤ) - 1 < (y5 : ℤ) - (y2 : ℤ) := by
    exact_mod_cast hLoR
  have hHiZ : (y5 : ℤ) - (y2 : ℤ) < ((s : ℤ) + 1) * (d : ℤ) + 1 := by
    exact_mod_cast hHiR
  have hLoZ' : (s : ℤ) * (d : ℤ) ≤ (y5 : ℤ) - (y2 : ℤ) := by omega
  have hHiZ' : (y5 : ℤ) - (y2 : ℤ) ≤ ((s : ℤ) + 1) * (d : ℤ) := by omega
  have hdZ : (d : ℤ) = (x2 : ℤ) - (x5 : ℤ) := by
    dsimp [d]
    rw [Nat.cast_sub hx5x2]
  constructor
  · simpa only [hdZ] using hLoZ'
  · simpa only [hdZ] using hHiZ'

/--
Every emitted root has x5 ≤ x2. The lower loop cutoff supplies a
cube-root lower bound for x4; combining it with the floor-square upper
bound gives x4 ≥ 2(s+1), which is enough for the adjacent quotient
square-root floors to be ordered.
-/
theorem rootLoop_x5_le_x2_of_emitted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    Nat.sqrt (n / (s + 1)) + 1 ≤ Nat.sqrt (n / s) := by
  have hn9 : 9 ≤ n := by omega
  have hpass := rootLoop_candidate_emitted n (rootLoopXMin n) s hn9 hs hsR
  have hxmin : rootLoopXMin n = ceilCubeRoot (2 * n) :=
    rootLoopXMin_eq_ceilCubeRoot n hn16
  have hceil : ceilCubeRoot (2 * n) < Nat.sqrt (n / (s + 1)) := by
    rw [← hxmin]
    exact hpass.1
  let k : ℕ := Nat.sqrt (n / (s + 1))
  have hceilR : (ceilCubeRoot (2 * n) : ℝ) ≤ (k : ℝ) := by
    dsimp [k]
    exact_mod_cast hceil.le
  have hspec : (2 * n : ℝ) ≤ (ceilCubeRoot (2 * n) : ℝ) ^ 3 := by
    exact_mod_cast ceilCubeRoot_spec (2 * n)
  have hcubeR : (2 : ℝ) * n ≤ (k : ℝ) ^ 3 := by
    have hpow := pow_le_pow_left₀ (by positivity : (0 : ℝ) ≤ (ceilCubeRoot (2 * n) : ℝ))
      hceilR 3
    exact hspec.trans hpow
  have hkpos : 0 < k := by
    dsimp [k]
    omega
  have hfloor : k * k ≤ n / (s + 1) := by
    dsimp [k]
    exact Nat.sqrt_le _
  have hfloorN : (s + 1) * (k * k) ≤ n :=
    (Nat.le_div_iff_mul_le (by omega : 0 < s + 1)).1 hfloor
  have hfloorR : ((s : ℝ) + 1) * (k : ℝ) ^ 2 ≤ (n : ℝ) := by
    have hcast : (((s + 1) * (k * k) : ℕ) : ℝ) ≤ (n : ℝ) := by
      exact_mod_cast hfloorN
    push_cast at hcast
    nlinarith [hcast]
  have hmul : (2 * ((s : ℝ) + 1)) * (k : ℝ) ^ 2 ≤ (k : ℝ) ^ 3 := by
    nlinarith [hfloorR, hcubeR]
  have hklarge : 2 * ((s : ℝ) + 1) ≤ (k : ℝ) := by
    have hmul' : (2 * ((s : ℝ) + 1)) * (k : ℝ) ^ 2 ≤
        (k : ℝ) * (k : ℝ) ^ 2 := by nlinarith [hmul]
    exact le_of_mul_le_mul_right hmul' (sq_pos_of_pos (by exact_mod_cast hkpos))
  have hkminus : 2 ≤ (k : ℝ) - 2 * s := by linarith [hklarge]
  have hprod : 2 * (k : ℝ) ≤ (k : ℝ) * ((k : ℝ) - 2 * s) := by
    exact mul_le_mul_of_nonneg_left hkminus (by positivity)
  have htwok : (s : ℝ) ≤ 2 * (k : ℝ) := by linarith [hklarge]
  have hsquare : 2 * (s : ℝ) * (k : ℝ) + s ≤ (k : ℝ) ^ 2 := by
    nlinarith [hprod, htwok]
  have hsqR : (s : ℝ) * ((k : ℝ) + 1) ^ 2 ≤
      ((s : ℝ) + 1) * (k : ℝ) ^ 2 := by
    nlinarith [hsquare]
  have hsqN : s * (k + 1) ^ 2 ≤ (s + 1) * k ^ 2 := by
    exact_mod_cast hsqR
  have hsqN' : s * (k + 1) ^ 2 ≤ n := by
    calc
      s * (k + 1) ^ 2 ≤ (s + 1) * k ^ 2 := hsqN
      _ = (s + 1) * (k * k) := by ring
      _ ≤ n := hfloorN
  have hdiv : (k + 1) ^ 2 ≤ n / s := by
    apply (Nat.le_div_iff_mul_le (by omega : 0 < s)).2
    simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using hsqN'
  have hsqrt : k + 1 ≤ Nat.sqrt (n / s) := Nat.le_sqrt'.2 hdiv
  simpa [k] using hsqrt

/--
The exact span identity for every root emitted by the modeled Python loop.
It uses only the actual loop cutoff and floor/division definitions; positivity
of either dimension is not assumed.
-/
theorem rootLoopSignedDimensions_of_emitted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) ∧
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
  let x2 : ℕ := rootLoopX2 n s
  let x5 : ℕ := Nat.sqrt (n / (s + 1)) + 1
  let y2 : ℕ := rootLoopY2 n s
  let y5 : ℕ := rootLoopY5 n s
  have hx2 : x2 = Nat.sqrt (n / s) := rfl
  have hx2pos : 0 < x2 := by
    have hx5pos : 0 < x5 := by dsimp [x5]; omega
    have hx5x2 := rootLoop_x5_le_x2_of_emitted n s hn16 hs hsR
    dsimp [x2, x5] at hx5x2
    omega
  have hx5pos : 0 < x5 := by dsimp [x5]; omega
  have hx5x2 : x5 ≤ x2 := by
    exact rootLoop_x5_le_x2_of_emitted n s hn16 hs hsR
  have hy2 : y2 = n / x2 := by
    dsimp [y2, x2, rootLoopY2, rootLoopX2]
    rfl
  have hy5 : y5 = n / x5 := by
    dsimp [y5, x5, rootLoopY5]
    rfl
  have hSqLo : s * x2 * x2 ≤ n := by
    have hroot : x2 * x2 ≤ n / s := by
      dsimp [x2]
      exact Nat.sqrt_le _
    have h := (Nat.le_div_iff_mul_le (by omega : 0 < s)).1 hroot
    nlinarith [h]
  have hSqHi : n < (s + 1) * x5 * x5 := by
    have hdiv : n / (s + 1) < x5 * x5 := by
      dsimp [x5]
      exact Nat.lt_succ_sqrt _
    have hsucc : n < (s + 1) * (n / (s + 1) + 1) :=
      Nat.lt_mul_div_succ n (Nat.succ_pos s)
    have hquot : n / (s + 1) + 1 ≤ x5 * x5 := by omega
    have hmul : (s + 1) * (n / (s + 1) + 1) ≤ (s + 1) * (x5 * x5) :=
      Nat.mul_le_mul_left (s + 1) hquot
    have hfin : n < (s + 1) * (x5 * x5) := hsucc.trans_le hmul
    nlinarith [hfin]
  have hgap := rootLoop_floor_gap_weak n s x2 x5 y2 y5
    (by omega) hx2pos hx5pos hx5x2 hy2 hy5 hSqLo hSqHi
  let d : ℤ := (x2 : ℤ) - (x5 : ℤ)
  let e : ℤ := (y5 : ℤ) - (y2 : ℤ)
  have hWz : (0 : ℤ) ≤ ((s : ℤ) + 1) * d - e := by
    exact sub_nonneg.mpr (by simpa [d, e] using hgap.2)
  have hHz : (0 : ℤ) ≤ e - (s : ℤ) * d := by
    exact sub_nonneg.mpr (by simpa [d, e] using hgap.1)
  have hWz' : (0 : ℤ) ≤
      (((s + 1) * x2 + y2 : ℕ) : ℤ) - (((s + 1) * x5 + y5 : ℕ) : ℤ) := by
    push_cast
    simpa [d, e] using hWz
  have hHz' : (0 : ℤ) ≤
      ((s * x5 + y5 : ℕ) : ℤ) - ((s * x2 + y2 : ℕ) : ℤ) := by
    push_cast
    simpa [d, e] using hHz
  have hWnat : (s + 1) * x5 + y5 ≤ (s + 1) * x2 + y2 := by
    exact_mod_cast hWz'
  have hHnat : s * x2 + y2 ≤ s * x5 + y5 := by
    exact_mod_cast hHz'
  have hWroot :
      (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) := by
    change (((s + 1) * x2 + y2 - ((s + 1) * x5 + y5) : ℕ) : ℤ) = _
    rw [Nat.cast_sub hWnat]
    push_cast
    ring
  have hHroot :
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
    change ((s * x5 + y5 - (s * x2 + y2) : ℕ) : ℤ) = _
    rw [Nat.cast_sub hHnat]
    push_cast
    ring
  exact ⟨hWroot, hHroot⟩

/-- Exact span identity for every root emitted by the modeled Python loop. -/
theorem rootLoopWH_of_emitted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    rootLoopW n s + rootLoopH n s +
      (Nat.sqrt (n / (s + 1)) + 1) = rootLoopX2 n s := by
  have heq := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  exact hWH_of_top n s (rootLoopW n s) (rootLoopH n s)
    (rootLoopX2 n s) (rootLoopY2 n s) (rootLoopY5 n s)
    rfl heq.1 heq.2

end Sladkey
end DirichletDivisor

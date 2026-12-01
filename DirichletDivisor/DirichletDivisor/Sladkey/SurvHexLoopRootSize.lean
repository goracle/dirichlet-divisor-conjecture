import DirichletDivisor.Sladkey.SurvHexLoopRoots
import DirichletDivisor.Sladkey.RootBox
import DirichletDivisor.Sladkey.SpineEntryRoot

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- For `n ≥ 16`, the Python cutoff is the genuine ceiling cube root `ceilCubeRoot (2*n)`;
the `Nat.sqrt n` term in the minimum is inactive. -/
theorem rootLoopXMin_eq_ceilCubeRoot (n : ℕ) (hn16 : 16 ≤ n) :
    rootLoopXMin n = ceilCubeRoot (2 * n) := by
  unfold rootLoopXMin
  apply Nat.min_eq_left
  let m : ℕ := Nat.sqrt n
  have hm4 : 4 ≤ m := by
    dsimp [m]
    apply Nat.le_sqrt.2
    omega
  have hmR : (4 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm4
  have hnonneg : (0 : ℝ) ≤ (m : ℝ) - 4 := by linarith
  have hm2 : 4 * (m : ℝ) ≤ (m : ℝ) ^ 2 := by
    nlinarith [mul_nonneg hnonneg (show (0 : ℝ) ≤ (m : ℝ) by positivity)]
  have hm3 : 4 * (m : ℝ) ^ 2 ≤ (m : ℝ) ^ 3 := by
    nlinarith [mul_nonneg hnonneg (sq_nonneg (m : ℝ))]
  have hpoly : 2 * ((m : ℝ) + 1) ^ 2 ≤ (m : ℝ) ^ 3 := by
    nlinarith [hm2, hm3, hmR]
  have hsqrt : (n : ℝ) < ((m : ℝ) + 1) ^ 2 := by
    have hsqrtN : n < (Nat.sqrt n + 1) ^ 2 := by
      simpa [pow_two] using Nat.lt_succ_sqrt n
    exact_mod_cast hsqrtN
  have hcubeR : 2 * (n : ℝ) ≤ (m : ℝ) ^ 3 := by
    nlinarith [hsqrt, hpoly]
  have hcubeN : 2 * n ≤ m ^ 3 := by exact_mod_cast hcubeR
  simpa [m] using ceilCubeRoot_le_of_cube (2 * n) (Nat.sqrt n) hcubeN

/-- Every root emitted by the actual loop has the root-size inequality required by
`RootBox.root_size`. This is derived from the real loop cutoff, not assumed. -/
theorem rootLoop_rootSize_of_emitted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    s * s * (s + 1) ≤ n := by
  have hn9 : 9 ≤ n := by omega
  have hpass := rootLoop_candidate_emitted n (rootLoopXMin n) s hn9 hs hsR
  have hxmin : rootLoopXMin n = ceilCubeRoot (2 * n) :=
    rootLoopXMin_eq_ceilCubeRoot n hn16
  have hceil : ceilCubeRoot (2 * n) < Nat.sqrt (n / (s + 1)) := by
    rw [← hxmin]
    exact hpass.1
  let x : ℕ := Nat.sqrt (n / (s + 1))
  have hceil_le : (ceilCubeRoot (2 * n) : ℝ) ≤ (x : ℝ) := by
    dsimp [x]
    exact_mod_cast hceil.le
  have hcubeR : (2 : ℝ) * n ≤ (x : ℝ) ^ 3 := by
    have hspec : (2 * n : ℝ) ≤ (ceilCubeRoot (2 * n) : ℝ) ^ 3 := by
      exact_mod_cast ceilCubeRoot_spec (2 * n)
    have hpow := pow_le_pow_left₀ (by positivity) hceil_le 3
    exact hspec.trans hpow
  have hcubeN : 2 * n ≤ x ^ 3 := by exact_mod_cast hcubeR
  have hfloor : x * x ≤ n / (s + 1) := by
    dsimp [x]
    exact Nat.sqrt_le _
  have hfloorN0 : (x * x) * (s + 1) ≤ n :=
    (Nat.le_div_iff_mul_le (by omega : 0 < s + 1)).1 hfloor
  have hfloorN : (s + 1) * (x * x) ≤ n := by
    simpa [Nat.mul_comm] using hfloorN0
  have hxpos : 0 < x := by
    dsimp [x]
    omega
  have hfloorR : ((s : ℝ) + 1) * (x : ℝ) ^ 2 ≤ (n : ℝ) := by
    have hcast : ((s : ℝ) + 1) * ((x : ℝ) * (x : ℝ)) ≤ (n : ℝ) := by
      exact_mod_cast hfloorN
    nlinarith [hcast]
  have hmulR : (2 * ((s : ℝ) + 1)) * (x : ℝ) ^ 2 ≤ (x : ℝ) ^ 3 := by
    have hcubeR' : (2 : ℝ) * (n : ℝ) ≤ (x : ℝ) ^ 3 := by exact_mod_cast hcubeN
    nlinarith [hfloorR, hcubeR']
  have hxR : 2 * ((s : ℝ) + 1) ≤ (x : ℝ) := by
    have hmulR' : (2 * ((s : ℝ) + 1)) * (x : ℝ) ^ 2 ≤
        (x : ℝ) * (x : ℝ) ^ 2 := by nlinarith [hmulR]
    exact le_of_mul_le_mul_right hmulR' (sq_pos_of_pos (by exact_mod_cast hxpos))
  have hsx : s ≤ x := by exact_mod_cast (show (s : ℝ) ≤ (x : ℝ) by linarith)
  have hsxR : (s : ℝ) ≤ (x : ℝ) := by exact_mod_cast hsx
  have hsqle : (s : ℝ) ^ 2 ≤ (x : ℝ) ^ 2 := by
    have hdiff : (0 : ℝ) ≤ (x : ℝ) - (s : ℝ) := by linarith
    have hsum : (0 : ℝ) ≤ (x : ℝ) + (s : ℝ) := by positivity
    have hprod := mul_nonneg hdiff hsum
    nlinarith [hprod]
  have hprodR : (s : ℝ) ^ 2 * ((s : ℝ) + 1) ≤ (x : ℝ) ^ 2 * ((s : ℝ) + 1) :=
    mul_le_mul_of_nonneg_right hsqle (by positivity)
  have hsnR : (s : ℝ) ^ 2 * ((s : ℝ) + 1) ≤ (n : ℝ) := by
    exact hprodR.trans (by nlinarith [hfloorR])
  have hsnR' : (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) ≤ (n : ℝ) := by
    nlinarith [hsnR]
  exact_mod_cast hsnR'

/-- Root `ε₁ ≤ 2` follows from the exact root-size inequality alone. The former
`(s+1) ≤ t/10000` scale hypothesis was only used to establish `s+1 ≤ x₅`. -/
theorem root_eps1_le_of_rootSize
    (n s w h c1 c2 Y5 : ℕ) (hs : 1 ≤ s)
    (hsn : s * s * (s + 1) ≤ n)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5) :
    eps1 n (mkRoot s w h c1 c2) ≤ 2 := by
  have hp : (((mkRoot s w h c1 c2).F.p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.p]; push_cast; ring
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hb := sqrt_div_bounds n (s + 1) (by omega)
  push_cast at hb
  set X := Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) with hXdef
  have hX2 : X ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = ((s : ℝ) + 1) * X ^ 2 := by rw [hX2]; field_simp
  have hsqrt : Real.sqrt (((s : ℝ) + 1) * n) = ((s : ℝ) + 1) * X :=
    (mul_sqrt_div ((s : ℝ) + 1) n ha).symm
  have hhc : (c1 : ℝ) = ((s : ℝ) + 1) *
      (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) + Y5 := by
    rw [hC1]; push_cast; ring
  have hY : (Y5 : ℝ) ≤
      (n : ℝ) / (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) := by
    have h : (Y5 : ℝ) ≤
        (n : ℝ) / ((Nat.sqrt (n / (s + 1)) + 1 : ℕ) : ℝ) := by
      rw [hY5]; exact Nat.cast_div_le
    push_cast at h
    exact h
  have hxsize : s + 1 ≤ Nat.sqrt (n / (s + 1)) + 1 := by
    have h := (root_size n s hs hsn).1
    omega
  have hxsizeR : (s : ℝ) + 1 ≤
      ((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1 := by exact_mod_cast hxsize
  have hc := root_eps_core ((s : ℝ) + 1)
      (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) Y5 X n ha
      (by positivity) hn hY
      (abs_le.2 ⟨by linarith [hb.1, hb.2], by linarith [hb.1, hb.2]⟩)
      hxsizeR
  unfold eps1
  rw [hp, hsqrt]
  have hc1 : (((mkRoot s w h c1 c2).c1 : ℕ) : ℝ) = (c1 : ℝ) := rfl
  rw [hc1, hhc]
  linarith [hc]

/-- Root `ε₂ ≤ 2` follows from the exact root-size inequality alone. The former
`s ≤ t/10000` scale hypothesis was only used to establish `s ≤ x₂`. -/
theorem root_eps2_le_of_rootSize
    (n s w h c1 c2 X2 Y2 : ℕ) (hs : 1 ≤ s)
    (hsn : s * s * (s + 1) ≤ n)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2)
    (hY2 : Y2 = n / X2) (hC2 : c2 = s * X2 + Y2) :
    eps2 n (mkRoot s w h c1 c2) ≤ 2 := by
  have hq : (((mkRoot s w h c1 c2).F.q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [mkRoot, rootS, Farey.q]; push_cast; ring
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have hb := sqrt_div_bounds n s (by omega)
  rw [← hX2] at hb
  set X := Real.sqrt ((n : ℝ) / (s : ℝ)) with hXdef
  have hXs : X ^ 2 = (n : ℝ) / (s : ℝ) := Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = (s : ℝ) * X ^ 2 := by rw [hXs]; field_simp
  have hsqrt : Real.sqrt ((s : ℝ) * n) = (s : ℝ) * X :=
    (mul_sqrt_div (s : ℝ) n hs0).symm
  have hhc : (c2 : ℝ) = (s : ℝ) * (X2 : ℝ) + Y2 := by
    rw [hC2]; push_cast; ring
  have hY : (Y2 : ℝ) ≤ (n : ℝ) / (X2 : ℝ) := by
    rw [hY2]; exact Nat.cast_div_le
  have hxsize : s ≤ X2 := by rw [hX2]; exact (root_size n s hs hsn).2
  have hxsizeR : (s : ℝ) ≤ (X2 : ℝ) := by exact_mod_cast hxsize
  have hc := root_eps_core (s : ℝ) (X2 : ℝ) Y2 X n hs0
      (by exact_mod_cast hX2pos) hn hY
      (abs_le.2 ⟨by linarith [hb.1, hb.2], by linarith [hb.1, hb.2]⟩)
      hxsizeR
  unfold eps2
  rw [hq, hsqrt]
  have hc2 : (((mkRoot s w h c1 c2).c2 : ℕ) : ℝ) = (c2 : ℝ) := rfl
  rw [hc2, hhc]
  linarith [hc]

end Sladkey
end DirichletDivisor


import DirichletDivisor.Sladkey.WeightedTopRunBridge
import DirichletDivisor.Sladkey.TreeSpan3RootWide
import DirichletDivisor.Sladkey.SurvHexLoopRootSize

set_option linter.style.whitespace false
set_option maxHeartbeats 800000 in
namespace DirichletDivisor
namespace Sladkey

private theorem weightedFourthRoot_ge_of_fourth_le
    (a x : ℝ) (ha : 0 ≤ a) (hax : a ^ 4 ≤ x) :
    a ≤ Real.sqrt (Real.sqrt x) := by
  have hroot4 : Real.sqrt (a ^ 4) = a ^ 2 := by
    rw [show a ^ 4 = (a ^ 2) ^ 2 by ring]
    exact Real.sqrt_sq (sq_nonneg a)
  have hroot2 : Real.sqrt (a ^ 2) = a := Real.sqrt_sq ha
  calc
    a = Real.sqrt (a ^ 2) := hroot2.symm
    _ ≤ Real.sqrt (Real.sqrt x) := by
      apply Real.sqrt_le_sqrt
      calc
        a ^ 2 = Real.sqrt (a ^ 4) := hroot4.symm
        _ ≤ Real.sqrt x := Real.sqrt_le_sqrt hax

private theorem weightedFourthRoot_ge_five_wide
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10) :
    5 * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have htx : 10 * x ≤ t := by nlinarith
  have hpow : (10 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) htx 3
  have hprod : (5 * x) ^ 4 ≤ x * (n : ℝ) := by
    calc
      (5 * x) ^ 4 ≤ x * (10 * x) ^ 3 := by nlinarith [sq_nonneg x]
      _ ≤ x * t ^ 3 := mul_le_mul_of_nonneg_left hpow hx.le
      _ = x * (n : ℝ) := by rw [hn]
  exact weightedFourthRoot_ge_of_fourth_le (5 * x)
    (x * (n : ℝ)) (by positivity) hprod

private theorem weightedFourthRoot_ge_elevenHalves_wide
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10) :
    (11 / 2 : ℝ) * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have htx : 10 * x ≤ t := by nlinarith
  have hpow : (10 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) htx 3
  have hprod : ((11 / 2 : ℝ) * x) ^ 4 ≤ x * (n : ℝ) := by
    calc
      ((11 / 2 : ℝ) * x) ^ 4 ≤ x * (10 * x) ^ 3 := by
        nlinarith [sq_nonneg x]
      _ ≤ x * t ^ 3 := mul_le_mul_of_nonneg_left hpow hx.le
      _ = x * (n : ℝ) := by rw [hn]
  exact weightedFourthRoot_ge_of_fourth_le ((11 / 2 : ℝ) * x)
    (x * (n : ℝ)) (by positivity) hprod

theorem mkRoot_weightedHKA_wide
    (n s w h c1 c2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht20000 : 20000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10) :
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) ∧
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) ∧
      ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) ∧
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
  have ht : 0 < t := by linarith
  have hs0 : 0 < s := by omega
  have hp : ((mkRoot s w h c1 c2).F.p : ℝ) = (s : ℝ) + 1 := by
    rw [mkRoot_p]
    push_cast
    ring
  have hq : ((mkRoot s w h c1 c2).F.q : ℝ) = (s : ℝ) := by
    rw [mkRoot_q]
  have hKNat : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    simp [mkRoot, rootS, Farey.K]
    omega
  have hK : ((mkRoot s w h c1 c2).F.K : ℝ) =
      2 * (s : ℝ) + 1 := by
    rw [hKNat]
    push_cast
    ring
  have hpPos : 0 < ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    positivity
  have hqPos : 0 < ((mkRoot s w h c1 c2).F.q : ℝ) := by
    rw [hq]
    exact_mod_cast hs0
  have hZp :
      5 * ((mkRoot s w h c1 c2).F.p : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    simpa [hp] using
      (weightedFourthRoot_ge_five_wide ((s : ℝ) + 1) n t hpPos ht ht3 hst)
  have hsmallQ : (s : ℝ) ≤ t / 10 := by linarith
  have hZq : (5 : ℝ) * ((mkRoot s w h c1 c2).F.q : ℝ) ≤
      Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    by_cases hs5 : 5 ≤ s
    · have hZ :
          (11 / 2 : ℝ) * (s : ℝ) ≤ Real.sqrt (Real.sqrt ((s : ℝ) * n)) :=
        weightedFourthRoot_ge_elevenHalves_wide
          (s : ℝ) n t (by exact_mod_cast hs0) ht ht3 hsmallQ
      rw [hq]
      exact le_trans (by nlinarith) hZ
    · have hs4 : s ≤ 4 := by omega
      have hcube : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
        pow_le_pow_left₀ (by norm_num) ht20000 3
      have hnlarge : (25 : ℝ) ^ 4 ≤ (n : ℝ) := by
        rw [ht3]
        norm_num at hcube
        nlinarith
      have hprod : (25 : ℝ) ^ 4 ≤ (s : ℝ) * (n : ℝ) := by
        have hsR : (1 : ℝ) ≤ s := by exact_mod_cast hs
        nlinarith [hnlarge, hsR]
      have hZ : (25 : ℝ) ≤ Real.sqrt (Real.sqrt ((s : ℝ) * n)) :=
        weightedFourthRoot_ge_of_fourth_le 25 ((s : ℝ) * n)
          (by norm_num) hprod
      rw [hq]
      have hsR : (s : ℝ) ≤ 4 := by exact_mod_cast hs4
      nlinarith [hZ, hsR]
  have hKp : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    rw [hK]
    nlinarith [hZp]
  have hKq' : (2 * (s : ℝ) + 1) ≤
      (2 / 5 : ℝ) * Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
    by_cases hs5 : 5 ≤ s
    · have hZ11 : (11 / 2 : ℝ) * (s : ℝ) ≤
          Real.sqrt (Real.sqrt ((s : ℝ) * n)) :=
        weightedFourthRoot_ge_elevenHalves_wide
          (s : ℝ) n t (by exact_mod_cast hs0) ht ht3 hsmallQ
      nlinarith [hZ11, (show (5 : ℝ) ≤ s by exact_mod_cast hs5)]
    · have hsR : (s : ℝ) ≤ 4 := by
        exact_mod_cast (show s ≤ 4 by omega)
      have hZ25 : (25 : ℝ) ≤ Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
        have hcube : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
          pow_le_pow_left₀ (by norm_num) ht20000 3
        have hnlarge : (25 : ℝ) ^ 4 ≤ (n : ℝ) := by
          rw [ht3]
          norm_num at hcube
          nlinarith
        have hprod : (25 : ℝ) ^ 4 ≤ (s : ℝ) * (n : ℝ) := by
          have hsR0 : (1 : ℝ) ≤ s := by exact_mod_cast hs
          nlinarith [hnlarge, hsR0]
        exact weightedFourthRoot_ge_of_fourth_le 25 ((s : ℝ) * n)
          (by norm_num) hprod
      nlinarith [hsR, hZ25]
  have hKq : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    rw [hK, hq]
    exact hKq'
  have hDepthP :
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) := by
    apply (lt_div_iff₀ hpPos).2
    nlinarith [hZp]
  have hDepthQ :
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
    apply (lt_div_iff₀ hqPos).2
    nlinarith [hZq]
  exact ⟨hKp, hDepthP, hKq, hDepthQ⟩

end Sladkey
end DirichletDivisor

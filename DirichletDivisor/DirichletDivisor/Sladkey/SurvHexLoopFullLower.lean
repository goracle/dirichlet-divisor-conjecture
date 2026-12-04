import DirichletDivisor.Sladkey.SurvHexLoopConcrete
import DirichletDivisor.Sladkey.SurvHexLoopCanonicalWide
import DirichletDivisor.Sladkey.SurvHexRootGapSmall
import DirichletDivisor.Sladkey.SurvHexFinalWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The lower bound from the canonical initial segment extends to the complete
contiguous set of roots emitted by the modeled top-level loop.  The extension
uses only nonnegativity of each recursive run's work.

This theorem is deliberately a lower-bound statement: the two-sided estimate
in `sladkey_total_theta_root_surv_hex_loop_concrete` has an upper bound only
for the initial segment, not for every root emitted by the loop.
-/
theorem sladkey_total_theta_root_surv_hex_loop_full_lower
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) * t * Real.log n ≤
      ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
  have ht : 0 < t := by linarith
  obtain ⟨_, _, hXt2, hXsmall⟩ :=
    rootLoopCanonicalX_spec t htLarge
  have hXR : rootLoopCanonicalX t ≤
      rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScale n (rootLoopCanonicalX t) t
      hn ht hXt2 hXsmall
  have hsubset :
      Finset.Icc 1 (rootLoopCanonicalX t) ⊆
        Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)) := by
    intro s hs
    rw [Finset.mem_Icc] at hs ⊢
    exact ⟨hs.1, hs.2.trans hXR⟩
  have hsum :
      (∑ s ∈ Finset.Icc 1 (rootLoopCanonicalX t),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
    apply Finset.sum_le_sum_of_subset_of_nonneg hsubset
    intro s hs hnot
    exact Nat.cast_nonneg _
  have hprefix :=
    (sladkey_total_theta_root_surv_hex_loop_concrete n t hn htLarge).1
  exact le_trans hprefix hsum

/-- The canonical prefix is indeed contained in the actual modeled root range. -/
theorem rootLoopCanonicalX_subset_fullRoots
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t) :
    Finset.Icc 1 (rootLoopCanonicalX t) ⊆
      Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)) := by
  have ht : 0 < t := by linarith
  obtain ⟨_, _, hXt2, hXsmall⟩ := rootLoopCanonicalX_spec t htLarge
  have hXR : rootLoopCanonicalX t ≤
      rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScale n (rootLoopCanonicalX t) t
      hn ht hXt2 hXsmall
  intro s hs
  rw [Finset.mem_Icc] at hs ⊢
  exact ⟨hs.1, hs.2.trans hXR⟩


/-- A canonical prefix adapted to the full t/10000 root window. -/
noncomputable def rootLoopLowerXWide (t : ℝ) : ℕ :=
  Nat.ceil (max (Real.sqrt t) (t / 3702))

/--
For t ≥ 13704804, the lower-bound prefix has enough indices for the
square-root summation and stays inside the full t/3700 survival window.
-/
theorem rootLoopLowerXWide_spec (t : ℝ)
    (htLarge : 13704804 ≤ t) :
    256 ≤ rootLoopLowerXWide t ∧
      (1 / 3702 : ℝ) * t ≤ (rootLoopLowerXWide t : ℝ) ∧
      t ≤ (rootLoopLowerXWide t : ℝ) ^ 2 ∧
      (rootLoopLowerXWide t : ℝ) + 1 ≤ t / 3700 := by
  let X : ℕ := rootLoopLowerXWide t
  have ht : 0 < t := by linarith
  have h3702 : (3702 : ℝ) ^ 2 ≤ t := by
    have hsq : (3702 : ℝ) ^ 2 = 13704804 := by norm_num
    rw [hsq]
    exact_mod_cast htLarge
  have hmul : (3702 : ℝ) ^ 2 * t ≤ t * t :=
    mul_le_mul_of_nonneg_right h3702 ht.le
  have hrootBound : Real.sqrt t ≤ t / 3702 := by
    apply Real.sqrt_le_iff.mpr
    refine ⟨by positivity, ?_⟩
    rw [div_pow]
    apply (le_div_iff₀ (by positivity : (0 : ℝ) < (3702 : ℝ) ^ 2)).2
    nlinarith [hmul]
  have htwo : (2 : ℝ) ≤ t / 6848700 := by
    apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 6848700)).2
    norm_num
    linarith
  have hscale : t / 3702 + 2 ≤ t / 3700 := by
    have heq : t / 3700 = t / 3702 + t / 6848700 := by
      field_simp
      <;> ring
    rw [heq]
    linarith
  have hmaxBound :
      max (Real.sqrt t) (t / 3702) ≤ t / 3702 :=
    max_le hrootBound le_rfl
  have hmaxLow :
      max (Real.sqrt t) (t / 3702) ≤ (X : ℝ) := by
    dsimp [X, rootLoopLowerXWide]
    exact Nat.le_ceil _
  have hceilUp :
      (X : ℝ) < max (Real.sqrt t) (t / 3702) + 1 := by
    dsimp [X, rootLoopLowerXWide]
    exact Nat.ceil_lt_add_one (by positivity)
  have hX256R : (256 : ℝ) ≤ (X : ℝ) := by
    have hratio : (256 : ℝ) ≤ t / 3702 := by
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 3702)).2
      linarith [htLarge]
    exact hratio.trans ((le_max_right _ _).trans hmaxLow)
  have hXt : (1 / 3702 : ℝ) * t ≤ (X : ℝ) := by
    calc
      (1 / 3702 : ℝ) * t = t / 3702 := by ring
      _ ≤ max (Real.sqrt t) (t / 3702) := le_max_right _ _
      _ ≤ (X : ℝ) := hmaxLow
  have hrootLe : Real.sqrt t ≤ (X : ℝ) :=
    (le_max_left _ _).trans hmaxLow
  have hrootSq : (Real.sqrt t) ^ 2 = t := Real.sq_sqrt ht.le
  have hrootPow :
      (Real.sqrt t) ^ 2 ≤ (X : ℝ) ^ 2 :=
    pow_le_pow_left₀ (Real.sqrt_nonneg t) hrootLe 2
  have hXsq : t ≤ (X : ℝ) ^ 2 := by
    rw [hrootSq] at hrootPow
    exact hrootPow
  have hXplus :
      (X : ℝ) + 1 ≤ t / 3700 := by
    have hlt : (X : ℝ) + 1 <
        max (Real.sqrt t) (t / 3702) + 2 := by linarith
    have hmax : max (Real.sqrt t) (t / 3702) + 2 ≤
        t / 3702 + 2 := by linarith [hmaxBound]
    exact le_trans (le_of_lt hlt) (hmax.trans hscale)
  exact ⟨by exact_mod_cast hX256R, hXt, hXsq, hXplus⟩

/-- The wide adjacent-floor gap gives positive dimensions and the exact
signed-coordinate identities for each concrete loop root. -/
private theorem rootLoop_dimensions_of_small_wide
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s) (hsSmall : (s : ℝ) ≤ t / 3700) :
    0 < rootLoopW n s ∧ 0 < rootLoopH n s ∧
      (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) ∧
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
  have hGap := rootGap_of_small_wide n s t
    (rootLoopX2 n s) (rootLoopY2 n s) (rootLoopY5 n s)
    hn ht hs hsSmall rfl rfl rfl
  have hWz :
      ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) >
        ((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) := by
    nlinarith [hGap.2]
  have hHz :
      (s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) <
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) := by
    nlinarith [hGap.1]
  have hWnat :
      (s + 1) * rootLoopX2 n s + rootLoopY2 n s >
        (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s := by
    exact_mod_cast hWz
  have hHnat :
      s * rootLoopX2 n s + rootLoopY2 n s <
        s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s := by
    exact_mod_cast hHz
  have hWpos : 0 < rootLoopW n s := by
    change 0 <
      ((s + 1) * rootLoopX2 n s + rootLoopY2 n s) -
        ((s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s)
    exact Nat.sub_pos_of_lt hWnat
  have hHpos : 0 < rootLoopH n s := by
    change 0 <
      (s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s) -
        (s * rootLoopX2 n s + rootLoopY2 n s)
    exact Nat.sub_pos_of_lt hHnat
  have hWcast :
      (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) := by
    change
      (((s + 1) * rootLoopX2 n s + rootLoopY2 n s -
        ((s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s) : ℕ) : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ))
    rw [Nat.cast_sub (Nat.le_of_lt hWnat)]
    push_cast
    ring
  have hHcast :
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
    change
      ((s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s -
        (s * rootLoopX2 n s + rootLoopY2 n s) : ℕ) : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ))
    rw [Nat.cast_sub (Nat.le_of_lt hHnat)]
    push_cast
    ring
  exact ⟨hWpos, hHpos, hWcast, hHcast⟩

/--
The full-loop lower bound can use a wide canonical prefix. Its terminal
index is still inside the emitted root interval, while its entire root
family lies in the t/10000 root-family range needed by the total-cost
assembler.
-/
theorem sladkey_total_theta_root_surv_hex_loop_full_lower_wide
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 13704804 ≤ t) :
    ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
        t * Real.log n ≤
      ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
  have ht : 0 < t := by linarith
  let X : ℕ := rootLoopLowerXWide t
  obtain ⟨hX256, hXt, hXt2, hXplus⟩ :=
    rootLoopLowerXWide_spec t htLarge
  have hXsmall : (X : ℝ) ≤ t / 3700 := by
    linarith
  have hXR : X ≤ rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScaleWide n X t hn ht hXt2 hXsmall
  have hn9R : (9 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    have h1 : (1 : ℝ) ≤ t := by linarith
    have h2 : t ≤ t ^ 2 := by nlinarith
    have h3 : t ^ 2 ≤ t ^ 3 := by nlinarith
    linarith
  have hn9 : 9 ≤ n := by exact_mod_cast hn9R
  let X2 : ℕ → ℕ := rootLoopX2 n
  let Y2 : ℕ → ℕ := rootLoopY2 n
  let Y5 : ℕ → ℕ := rootLoopY5 n
  let C1 : ℕ → ℕ := rootLoopC1 n
  let C2 : ℕ → ℕ := rootLoopC2 n
  let Wv : ℕ → ℕ := rootLoopW n
  let Hv : ℕ → ℕ := rootLoopH n
  let rs0 : Finset ℕ := Finset.Icc 1 X
  have hrs : rs0 ⊆ Finset.Icc 1 X := by
    intro s hs
    simpa [rs0] using hs
  have hfull : Finset.Icc 1 X ⊆ rs0 := by
    intro s hs
    simpa [rs0] using hs
  have hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s) := by
    intro s hs
    rfl
  have hX2pos : ∀ s ∈ rs0, 0 < X2 s := by
    intro s hs
    have hsI := Finset.mem_Icc.mp (by simpa [rs0] using hs)
    have hpass := rootLoop_candidate_emitted n (rootLoopXMin n) s
      hn9 hsI.1 (hsI.2.trans hXR)
    have hmono0 := sqrt_div_antitone_index n (s - 1) s (by omega)
    have hmono : Nat.sqrt (n / (s + 1)) ≤ Nat.sqrt (n / s) := by
      simpa [Nat.sub_add_cancel hsI.1] using hmono0
    have hstrict : rootLoopXMin n < rootLoopX2 n s := by
      dsimp [rootLoopX2]
      exact hpass.1.trans_le hmono
    dsimp [X2]
    omega
  have hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s := by
    intro s hs
    rfl
  have hY5 : ∀ s ∈ rs0,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1) := by
    intro s hs
    rfl
  have hC1 : ∀ s ∈ rs0,
      C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s := by
    intro s hs
    rfl
  have hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s := by
    intro s hs
    rfl
  have hW : ∀ s ∈ rs0,
      (Wv s : ℤ) =
        ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
          (((s : ℤ) + 1) *
            ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)) := by
    intro s hs
    have hsI := Finset.mem_Icc.mp (by simpa [rs0] using hs)
    have hsR : (s : ℝ) ≤ (X : ℝ) := by exact_mod_cast hsI.2
    have hsSmall : (s : ℝ) ≤ t / 3700 := hsR.trans hXsmall
    exact (rootLoop_dimensions_of_small_wide n s t hn ht hsI.1 hsSmall).2.2.1
  have hH : ∀ s ∈ rs0,
      (Hv s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
          ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)) := by
    intro s hs
    have hsI := Finset.mem_Icc.mp (by simpa [rs0] using hs)
    have hsR : (s : ℝ) ≤ (X : ℝ) := by exact_mod_cast hsI.2
    have hsSmall : (s : ℝ) ≤ t / 3700 := hsR.trans hXsmall
    exact (rootLoop_dimensions_of_small_wide n s t hn ht hsI.1 hsSmall).2.2.2
  have hcov := hexCov_of_fullIcc_wide n X X t Wv Hv X2 Y2 Y5 rs0
    le_rfl hfull hn ht hX2 hY2 hY5 hW hH hXsmall
  have h400R : (400 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    have h1 : (1 : ℝ) ≤ t := by linarith
    have h2 : t ≤ t ^ 2 := by nlinarith
    have h3 : t ^ 2 ≤ t ^ 3 := by nlinarith
    linarith
  have hn400 : 400 ≤ n := by exact_mod_cast h400R
  have hN := rootLoopNn_bounds n hn400
  have hF1 : 1 ≤ Nat.sqrt n := Nat.sqrt_pos.mpr (by omega)
  let c' : ℝ := (X : ℝ) / t
  have hc't : c' * t = (X : ℝ) := by
    dsimp [c']
    field_simp [ht.ne']
  have hR0 : 0 < X := by omega
  have hRt : (X : ℝ) ≤ c' * t := by rw [hc't]
  have hcRwide : c' * t + 1 ≤ t / 10 := by
    rw [hc't]
    have ht0 : 0 ≤ t := le_of_lt ht
    nlinarith [hXplus, ht0]
  have hWide := sladkey_total_theta_root_surv_hex_wide
    n 10 (Nat.sqrt n) rfl le_rfl hF1
    Wv Hv C1 C2 X2 Y2 Y5 rs0 X hrs
    (rootLoopNn n) t (1 / 3700 : ℝ) c'
    hn (by omega) ht (by linarith [htLarge])
    (by norm_num) (by norm_num)
    hR0 hRt hcRwide
    hN.1 hN.2.1 hN.2.2
    hX2 hX2pos hY2 hY5 hC1 hC2 hW hH
    X hX256 (1 / 3702 : ℝ) (6 / 25 : ℝ)
    (by norm_num) (by norm_num) (by norm_num)
    hXt hXt2 hXplus hcov
  have hprefix :
      ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) *
          t * Real.log n ≤
        ∑ s ∈ Finset.Icc 1 X,
          ((run n 10 (Nat.sqrt n)
            (mkRoot s (rootLoopW n s) (rootLoopH n s)
              (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
    simpa [rs0, Wv, Hv, C1, C2] using hWide.1
  have hsubset :
      Finset.Icc 1 X ⊆
        Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)) := by
    intro s hs
    rw [Finset.mem_Icc] at hs ⊢
    exact ⟨hs.1, hs.2.trans hXR⟩
  have hsum :
      (∑ s ∈ Finset.Icc 1 X,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
    apply Finset.sum_le_sum_of_subset_of_nonneg hsubset
    intro s hs hnot
    exact Nat.cast_nonneg _
  exact le_trans hprefix hsum



end Sladkey
end DirichletDivisor

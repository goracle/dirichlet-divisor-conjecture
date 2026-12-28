import DirichletDivisor.FrequencyLocalized.SchedTauLow
import DirichletDivisor.FrequencyLocalized.MordellCoeffSize

/-!
# `TermBands` from the sizes of the term data
-/

namespace DirichletDivisor
namespace ThreeTen

theorem bands_aux (u β xa xb : ℝ) (q p : ℕ) (hu : |u| ≤ 2 ^ q) (hβ : |β| ≤ 2 ^ q)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) (hxab : xa ≤ xb) (hβ0 : 0 < β) :
    (nOf u β xa).natAbs + NOf u β xa xb ≤ 2 ^ (q + p + 4) := by
  have hX : (1 : ℝ) ≤ 2 ^ (q + p) := one_le_pow₀ (by norm_num)
  have e2 : (2 : ℝ) ^ (q + p) = 2 ^ q * 2 ^ p := pow_add _ _ _
  have hq1 : (1 : ℝ) ≤ 2 ^ q := one_le_pow₀ (by norm_num)
  have hp1 : (1 : ℝ) ≤ 2 ^ p := one_le_pow₀ (by norm_num)
  have hβxa : |β * xa| ≤ 2 ^ q * 2 ^ p := by
    rw [abs_mul]; exact mul_le_mul hβ hxa (abs_nonneg _) (by positivity)
  have hβxb : |β * xb| ≤ 2 ^ q * 2 ^ p := by
    rw [abs_mul]; exact mul_le_mul hβ hxb (abs_nonneg _) (by positivity)
  have hv : |u + β * xa + 1 / 2| ≤ 2 ^ q + 2 ^ q * 2 ^ p + 1 / 2 := by
    have := abs_add_three u (β * xa) (1 / 2)
    rw [abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)] at this
    linarith
  unfold nOf NOf
  have hf1 := Int.floor_le (u + β * xa + 1 / 2)
  have hf2 := Int.lt_floor_add_one (u + β * xa + 1 / 2)
  have hab : |(⌊u + β * xa + 1 / 2⌋ : ℝ)| ≤ 2 ^ q + 2 ^ q * 2 ^ p + 3 / 2 := by
    rw [abs_le] at hv ⊢; constructor <;> linarith [hv.1, hv.2]
  have hnat : ((⌊u + β * xa + 1 / 2⌋).natAbs : ℝ) ≤ 2 ^ q + 2 ^ q * 2 ^ p + 3 / 2 := by
    rw [Nat.cast_natAbs]; push_cast; exact hab
  have hN : ((⌈u + β * xb + 1 / 2 - (⌊u + β * xa + 1 / 2⌋ : ℝ)⌉₊ : ℕ) : ℝ) ≤
      2 * (2 ^ q * 2 ^ p) + 3 := by
    have h0 : 0 ≤ u + β * xb + 1 / 2 - (⌊u + β * xa + 1 / 2⌋ : ℝ) := by
      have : 0 ≤ β * (xb - xa) := mul_nonneg hβ0.le (by linarith)
      nlinarith
    have := Nat.ceil_lt_add_one h0
    have habs := abs_le.1 hβxb
    have habs2 := abs_le.1 hβxa
    linarith [habs.1, habs.2, habs2.1, habs2.2]
  have hsum : (((⌊u + β * xa + 1 / 2⌋).natAbs + ⌈u + β * xb + 1 / 2 - (⌊u + β * xa + 1 / 2⌋ : ℝ)⌉₊ : ℕ) : ℝ)
      ≤ 2 ^ (q + p + 4) := by
    push_cast
    have : (2 : ℝ) ^ (q + p + 4) = 16 * (2 ^ q * 2 ^ p) := by rw [pow_add, e2]; ring
    rw [this]; nlinarith [hnat, hN]
  exact_mod_cast hsum

theorem termBands_of_size (t : KTd) (xa xb : ℝ) (q p : ℕ) (hu : |t.u0| ≤ 2 ^ q) (hβ : |t.β| ≤ 2 ^ q)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) (hxab : xa ≤ xb) :
    TermBands t xa xb (2 ^ (q + p + 4)) := by
  refine ⟨fun hb => bands_aux _ _ _ _ q p hu hβ hxa hxb hxab hb, fun hb => ?_, fun hb => ?_⟩
  · exact bands_aux _ _ _ _ q p (by rwa [abs_neg]) (by rwa [abs_neg]) hxa hxb hxab (by linarith)
  · have hf := Int.floor_le (t.u0 + 1 / 2)
    have hg := Int.lt_floor_add_one (t.u0 + 1 / 2)
    have h1 := abs_le.1 hu
    have hq1 : (1 : ℝ) ≤ 2 ^ q := one_le_pow₀ (by norm_num)
    have hX : (1 : ℝ) ≤ 2 ^ p := one_le_pow₀ (by norm_num)
    have hnat : ((⌊t.u0 + 1 / 2⌋).natAbs : ℝ) ≤ 2 ^ q + 3 / 2 := by
      rw [Nat.cast_natAbs]; push_cast
      rw [abs_le]; constructor <;> linarith [h1.1, h1.2]
    have : (2 : ℝ) ^ (q + p + 4) = 16 * (2 ^ q * 2 ^ p) := by rw [pow_add, pow_add]; ring
    have hs : (((⌊t.u0 + 1 / 2⌋).natAbs : ℕ) : ℝ) ≤ 2 ^ (q + p + 4) := by
      rw [this]; nlinarith
    exact_mod_cast hs

theorem lvKT1_u0_le (d : RecipLevel) (s : RecipState) (m n : ℕ) (hz : |d.z' s| ≤ 1 / 2)
    (hτ : |d.τ' s| ≤ 1 / 4) : |(lvKT1 d s m n).u0| ≤ 3 / 2 + n / 2 + m := by
  unfold lvKT1
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg _
  have key : ∀ z τ : ℝ, |z| ≤ 1 / 2 → |τ| ≤ 1 / 4 →
      |z + (2 * (n : ℝ) - 1) * τ - m + 1 / 2| ≤ 3 / 2 + n / 2 + m := by
    intro z τ hz hτ
    have h1 := abs_le.1 hz; have h2 := abs_le.1 hτ
    have h3 : |(2 * (n : ℝ) - 1) * τ| ≤ n / 2 + 1 / 4 := by
      rw [abs_mul]
      have : |2 * (n : ℝ) - 1| ≤ 2 * n + 1 := by rw [abs_le]; constructor <;> linarith
      calc |2 * (n : ℝ) - 1| * |τ| ≤ (2 * n + 1) * (1 / 4) :=
            mul_le_mul this hτ (abs_nonneg _) (by linarith)
        _ = n / 2 + 1 / 4 := by ring
    have h4 := abs_le.1 h3
    rw [abs_le]; constructor <;> linarith [h4.1, h4.2]
  split_ifs
  · exact key _ _ hz hτ
  · exact key _ _ (by rwa [abs_neg]) (by rwa [abs_neg])

theorem lvKT1_beta_abs (d : RecipLevel) (s : RecipState) (m n : ℕ) : |(lvKT1 d s m n).β| = |s.2.1| := by
  unfold lvKT1; split_ifs <;> simp [btPos, btNeg]

theorem lvTerm1_size (s0 : RecipState) (n0 l : ℕ) :
    |(lvTerm1 s0 n0 l).u0| ≤ 3 / 2 + (schedLens s0 n0 l : ℝ) / 2 + (schedLens s0 n0 (l + 1) : ℝ) ∧
    |(lvTerm1 s0 n0 l).β| = |(schedStates s0 l).2.1| := by
  unfold lvTerm1 KTd.mulPhase
  exact ⟨lvKT1_u0_le _ _ _ _ (schedLevel_z'_abs_le _) (schedLevel_τ'_abs_le _),
    lvKT1_beta_abs _ _ _ _⟩

theorem lvTerm2_size (s0 : RecipState) (l : ℕ) :
    |(lvTerm2 s0 l).u0| ≤ 3 / 2 ∧ |(lvTerm2 s0 l).β| = |(schedStates s0 l).2.1| := by
  unfold lvTerm2 KTd.mulPhase lvKT2 KTd.scale
  have := lvKT1_u0_le (schedLevel (schedStates s0 l)) (schedStates s0 l) 0 0
    (schedLevel_z'_abs_le _) (schedLevel_τ'_abs_le _)
  refine ⟨by simpa using this, lvKT1_beta_abs _ _ _ _⟩

theorem levels_le_bits (s0 : RecipState) (n0 L Rn : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn) :
    L ≤ Rn := by
  have h := schedLens_le s0 n0 L
  have h1 : 2 ^ L ≤ 2 ^ Rn := by
    calc 2 ^ L = 2 ^ L * 1 := by ring
      _ ≤ 2 ^ L * schedLens s0 n0 L := Nat.mul_le_mul_left _ hL
      _ ≤ n0 := h
      _ ≤ 2 ^ Rn := hn
  exact (Nat.pow_le_pow_iff_right (by norm_num)).1 h1

/-- **`TermBands` for the whole schedule from the rational invariant.** -/
theorem termBands_sched (B : ℕ) (hB : 0 < B) (s0 : RecipState) (h : RatInv B s0) (n0 L : ℕ)
    (hL : 0 < schedLens s0 n0 L) (xa xb : ℝ) (hxab : xa ≤ xb) (Rn bB a p : ℕ) (hn : n0 ≤ 2 ^ Rn)
    (hBb : B ≤ 2 ^ bB) (hα : |s0.2.1| ≤ 2 ^ a) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) :
    ∀ l < L, TermBands (lvTerm1 s0 n0 l) xa xb (2 ^ ((bB * Rn + a + Rn + 3) + p + 4)) ∧
      TermBands (lvTerm2 s0 l) xa xb (2 ^ ((bB * Rn + a + Rn + 3) + p + 4)) := by
  intro l hl
  have hLR := levels_le_bits s0 n0 L Rn hL hn
  have hα' := alpha_states_le B hB s0 h n0 L hL l hl.le
  have hBr : (B : ℝ) ≤ 2 ^ bB := by exact_mod_cast hBb
  have hBp : (B : ℝ) ^ l ≤ 2 ^ (bB * Rn) := by
    calc (B : ℝ) ^ l ≤ ((2 : ℝ) ^ bB) ^ l := pow_le_pow_left₀ (Nat.cast_nonneg _) hBr _
      _ = 2 ^ (bB * l) := by rw [← pow_mul]
      _ ≤ 2 ^ (bB * Rn) := pow_le_pow_right₀ (by norm_num) (Nat.mul_le_mul_left _ (by omega))
  have hβ : |(schedStates s0 l).2.1| ≤ 2 ^ (bB * Rn + a + Rn + 3) := by
    have : |(schedStates s0 l).2.1| ≤ 2 ^ (bB * Rn) * 2 ^ a :=
      hα'.trans (mul_le_mul hBp hα (abs_nonneg _) (by positivity))
    refine this.trans ?_
    rw [← pow_add]
    exact pow_le_pow_right₀ (by norm_num) (by omega)
  have hn0 : (n0 : ℝ) ≤ 2 ^ Rn := by exact_mod_cast hn
  have hl0 : (schedLens s0 n0 l : ℝ) ≤ n0 := by
    exact_mod_cast (schedLens_anti s0 n0 (Nat.zero_le l)).trans (le_of_eq rfl)
  have hl1 : (schedLens s0 n0 (l + 1) : ℝ) ≤ n0 := by
    exact_mod_cast (schedLens_anti s0 n0 (Nat.zero_le (l + 1)))
  have hq : (1 : ℝ) ≤ 2 ^ Rn := one_le_pow₀ (by norm_num)
  have hu1 : |(lvTerm1 s0 n0 l).u0| ≤ 2 ^ (bB * Rn + a + Rn + 3) := by
    refine (lvTerm1_size s0 n0 l).1.trans ?_
    have : (2 : ℝ) ^ (bB * Rn + a + Rn + 3) = 2 ^ (bB * Rn + a) * 2 ^ Rn * 8 := by
      rw [pow_add, pow_add]; ring
    have hbase : (1 : ℝ) ≤ 2 ^ (bB * Rn + a) := one_le_pow₀ (by norm_num)
    rw [this]; nlinarith
  have hu2 : |(lvTerm2 s0 l).u0| ≤ 2 ^ (bB * Rn + a + Rn + 3) := by
    refine (lvTerm2_size s0 l).1.trans ?_
    have : (2 : ℝ) ^ (bB * Rn + a + Rn + 3) = 2 ^ (bB * Rn + a) * 2 ^ Rn * 8 := by
      rw [pow_add, pow_add]; ring
    have hbase : (1 : ℝ) ≤ 2 ^ (bB * Rn + a) := one_le_pow₀ (by norm_num)
    rw [this]; nlinarith
  exact ⟨termBands_of_size _ xa xb _ p hu1 (by rw [(lvTerm1_size s0 n0 l).2]; exact hβ) hxa hxb hxab,
    termBands_of_size _ xa xb _ p hu2 (by rw [(lvTerm2_size s0 l).2]; exact hβ) hxa hxb hxab⟩

end ThreeTen
end DirichletDivisor

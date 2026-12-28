import DirichletDivisor.FrequencyLocalized.WinData
import DirichletDivisor.FrequencyLocalized.SchedGamma
import DirichletDivisor.FrequencyLocalized.FloorBBits
import DirichletDivisor.FrequencyLocalized.SchedOpsPolylog

/-!
# `SchedLeafOK` from the input data of the schedule
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The uniform bit bound of every window coefficient along the schedule. -/
def schedT (pm cg Nb dd bB : ℕ) : ℕ :=
  cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (dd + bB) + (7700 + 5 * dd) + (pm + 7 + bB) * Nb)
    + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + bB) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1

theorem ratH_of_abs_eq {h : ℕ} {x y : ℝ} (hy : RatH h y) (e : |x| = |y|) : RatH h x := by
  rcases abs_eq_abs.1 e with h1 | h1
  · rw [h1]; exact hy
  · rw [h1]; exact hy.neg

theorem size_aux (Rn M p : ℕ) (u β xa xb : ℝ) (hu : |u| ≤ 3 / 2 + 3 / 2 * 2 ^ Rn) (hβ : |β| ≤ 2 ^ M)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) :
    |u| + 3 * |β| * (|xa| + |xb|) + 4 ≤ 2 ^ (M + p + Rn + 5) := by
  have h1 : (1 : ℝ) ≤ 2 ^ Rn := one_le_pow₀ (by norm_num)
  have h2 : (1 : ℝ) ≤ 2 ^ M := one_le_pow₀ (by norm_num)
  have h3 : (1 : ℝ) ≤ 2 ^ p := one_le_pow₀ (by norm_num)
  have e : (2 : ℝ) ^ (M + p + Rn + 5) = 32 * (2 ^ M * 2 ^ p * 2 ^ Rn) := by
    rw [pow_add, pow_add, pow_add]; ring
  rw [e]
  have h4 : 3 * |β| * (|xa| + |xb|) ≤ 3 * 2 ^ M * (2 * 2 ^ p) := by
    have := abs_nonneg β
    have := abs_nonneg xa
    have := abs_nonneg xb
    calc 3 * |β| * (|xa| + |xb|) ≤ 3 * 2 ^ M * (|xa| + |xb|) := by gcongr
      _ ≤ 3 * 2 ^ M * (2 * 2 ^ p) := by gcongr; linarith
  have hM : (1 : ℝ) ≤ 2 ^ M * 2 ^ p := by nlinarith
  have hX1 : (2:ℝ) ^ Rn ≤ 2 ^ M * 2 ^ p * 2 ^ Rn := le_mul_of_one_le_left (by positivity) hM
  have hX2 : (2:ℝ) ^ M * 2 ^ p ≤ 2 ^ M * 2 ^ p * 2 ^ Rn := le_mul_of_one_le_right (by positivity) h1
  have hX3 : (1 : ℝ) ≤ 2 ^ M * 2 ^ p * 2 ^ Rn := by linarith
  have h5 : 3 * 2 ^ M * (2 * 2 ^ p) = 6 * (2 ^ M * 2 ^ p) := by ring
  linarith

/-- **`SchedLeafOK` from the schedule's input data.** -/
theorem schedLeafOK_data (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L Rn a H0 hq p pm cg Nb dd : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn)
    (hα : |s0.2.1| ≤ 2 ^ a) (hαr : RatH H0 s0.2.1)
    (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (hxab : xa ≤ xb) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p)
    (hq2 : RatH hq q2) (hq1 : |q1| ≤ 2 ^ hq)
    (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hη0 : 0 < η) (hη1 : η ≤ 1) (hηinv : 1 / η ≤ 2 ^ pm)
    (hdd : 1 / δ ≤ 2 ^ dd)
    (hp1 : bB + 1 ≤ pm) (hp2 : H0 + L * (2 * bB + 2) ≤ pm)
    (hp3 : L * (((H0 + L * (2 * bB + 2)) + (H0 + L * (2 * bB + 2)) + (bB + 1 + 2)) + 1) ≤ pm)
    (hp4 : hq ≤ pm) (hp5 : bB * Rn + a + bB + Rn + 3 ≤ pm) (hp6 : hq + 1 ≤ pm)
    (hp7 : (bB * Rn + a) + p + Rn + 5 ≤ pm) (hp8 : p ≤ pm)
    (hNbd : 200000 * ((dd : ℝ) + bB + 1) ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * (6 * pm + 8) + 3)) :
    SchedLeafOK (schedT pm (bB * Rn) Nb dd bB) (bB + 6 + pm) s0 n0 L q0 q1 q2 c K xa xb δ η j R m := by
  intro l hl
  have hl' := Finset.mem_range.1 hl
  have hlL : l ≤ L := hl'.le
  have hτpos := tau_pos_of_lens s0 n0 L hL l hl'
  have hlow : 1 / (2 * (B : ℝ)) ≤ |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
    rcases tau_low_of_ratInv B (schedStates s0 l) (ratInv_states B hB s0 h l) with h' | h'
    · exact absurd h' (abs_pos.1 hτpos)
    · exact h'
  set τ := |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| with hτdef
  have hlow1 : 1 ≤ τ * (2 * (B : ℝ)) := (div_le_iff₀ (by positivity)).1 hlow
  have hτ1 : 2 * τ ≤ 1 := by have := schedLevel_τ'_abs_le (schedStates s0 l); linarith
  have hBr : (B : ℝ) ≤ 2 ^ bB := by exact_mod_cast hBb
  have hτh : RatH pm τ := (tau'_ratH B bB hBb _ (ratInv_states B hB s0 h l)).abs.mono hp1
  clear_value τ
  have hBp : (0 : ℝ) < B := by exact_mod_cast hB
  have hinvB : 1 / (2 * τ) ≤ B := by
    rw [div_le_iff₀ (by linarith)]; linarith
  have hτinv : 1 / τ ≤ 2 ^ pm := by
    have : 1 / τ ≤ 2 * B := by
      rw [div_le_iff₀ hτpos]; linarith
    calc 1 / τ ≤ 2 * B := this
      _ ≤ 2 * 2 ^ bB := by linarith
      _ = 2 ^ (bB + 1) := by ring
      _ ≤ 2 ^ pm := pow_le_pow_right₀ (by norm_num) hp1
  have hlg2 : ⌈lgu (2 * τ)⌉₊ ≤ bB := lgu_ceil_le _ (by linarith) bB (hinvB.trans hBr)
  have hlgδ : ⌈lgu δ⌉₊ ≤ dd := lgu_ceil_le _ hδ0 dd hdd
  have hRn : l ≤ Rn := hlL.trans (levels_le_bits s0 n0 L Rn hL hn)
  have hRn' : (schedLens s0 n0 l : ℝ) ≤ 2 ^ Rn := by
    have := (schedLens_le s0 n0 l)
    have h2 : n0 ≤ 2 ^ Rn := hn
    have h3 : schedLens s0 n0 l ≤ 2 ^ l * schedLens s0 n0 l := Nat.le_mul_of_pos_left _ (by positivity)
    have : schedLens s0 n0 l ≤ 2 ^ Rn := le_trans (le_trans h3 this) h2
    exact_mod_cast this
  have hRn1 : (schedLens s0 n0 (l + 1) : ℝ) ≤ 2 ^ Rn := by
    have : schedLens s0 n0 (l + 1) ≤ schedLens s0 n0 l := schedLens_antitone s0 n0 (by omega)
    exact le_trans (by exact_mod_cast this) hRn'
  have hαl := alpha_bits B bB hB hBb s0 h n0 L Rn a hL hn hα l hlL
  have hαh := alpha_ratH B bB hB hBb s0 h n0 L H0 hL hαr l hlL
  have hαh' : RatH pm (schedStates s0 l).2.1 := hαh.mono (le_trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ hlL) _) hp2)
  have hb2h : RatH pm (pfxQ s0 l).2.2.2 :=
    (pfx_a2_ratH B bB hB hBb s0 h n0 L H0 hL hαr l hlL).mono hp3
  have hb1 := lvTerm1_b1_le B bB hB hBb s0 h n0 L Rn a hL hn hα l hl'
  have hgam := lvTerm_gamma_bits B bB hB hBb s0 h n0 L Rn hL hn l hl'
  have hq2' : RatH pm q2 := hq2.mono hp4
  have hq1b : ∀ b1 : ℝ, |b1| ≤ 2 ^ (bB * Rn + a + bB + Rn + 2) → |q1 + b1| ≤ 2 ^ pm := by
    intro b1 hb
    have e1 : (2 : ℝ) ^ hq ≤ 2 ^ (pm - 1) := pow_le_pow_right₀ (by norm_num) (by omega)
    have e2 : (2 : ℝ) ^ (bB * Rn + a + bB + Rn + 2) ≤ 2 ^ (pm - 1) := pow_le_pow_right₀ (by norm_num) (by omega)
    have e3 : (2 : ℝ) ^ pm = 2 * 2 ^ (pm - 1) := by
      rw [← pow_succ']; congr 1; omega
    have := abs_add_le q1 b1
    linarith
  have hαp : |(schedStates s0 l).2.1| ≤ 2 ^ pm := hαl.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hNb : 200000 * (lgu δ + lgu (2 * τ) + 1) ≤ (Nb : ℝ) := by
    have h1 : lgu δ ≤ dd := lgu_le_of_inv δ hδ0 dd hdd
    have h2 : lgu (2 * τ) ≤ bB := lgu_le_of_inv _ (by linarith) bB (hinvB.trans hBr)
    linarith
  have hcw := csW_le_bits τ hτpos hτ1
  have hcw' : (csOf τ).W ≤ 2 ^ (bB + 6) :=
    hcw.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hTle : ∀ cg' : ℕ, cg' = bB * Rn →
      cg' + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg' + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1
        ≤ schedT pm (bB * Rn) Nb dd bB := by
    intro cg' hc; subst hc; unfold schedT; gcongr
  have hcnt : (bB + 6 + pm) = (bB + 6) + pm := rfl
  have hsz : ∀ t : KTd, |t.u0| ≤ 3 / 2 + 3 / 2 * 2 ^ Rn → |t.β| = |(schedStates s0 l).2.1| →
      |t.u0| + 3 * |t.β| * (|xa| + |xb|) + 4 ≤ 2 ^ pm := by
    intro t hu hb
    rw [hb]
    exact (size_aux Rn (bB * Rn + a) p t.u0 _ xa xb hu hαl hxa hxb).trans
      (pow_le_pow_right₀ (by norm_num) hp7)
  have hxa' : |xa| ≤ 2 ^ pm := hxa.trans (pow_le_pow_right₀ (by norm_num) hp8)
  have hxb' : |xb| ≤ 2 ^ pm := hxb.trans (pow_le_pow_right₀ (by norm_num) hp8)
  have hT1 := lvTerm1_size s0 n0 l
  have hT2 := lvTerm2_size s0 l
  have hu1 : |(lvTerm1 s0 n0 l).u0| ≤ 3 / 2 + 3 / 2 * 2 ^ Rn := by linarith [hT1.1]
  have hu2 : |(lvTerm2 s0 l).u0| ≤ 3 / 2 + 3 / 2 * 2 ^ Rn := by
    have : (0:ℝ) ≤ 3 / 2 * 2 ^ Rn := by positivity
    linarith [hT2.1]
  have key : ∀ t : KTd, ‖t.γ‖ ≤ 2 ^ (bB * Rn) → |t.u0| ≤ 3 / 2 + 3 / 2 * 2 ^ Rn →
      |t.β| = |(schedStates s0 l).2.1| → t.b2 = (pfxQ s0 l).2.2.2 →
      |q1 + t.b1| ≤ 2 ^ pm →
      KtLeafOK (schedT pm (bB * Rn) Nb dd bB) (bB + 6 + pm) τ t q0 q1 q2 c K xa xb δ η j R m := by
    intro t hg hu hb hb2 hb1'
    have hd := ktLeafOK_data τ t q0 q1 q2 c K xa xb δ η j R m pm (bB * Rn) Nb (bB + 6)
      hτpos hτ1 hδ0 hδ1 hη0 hη1 hxab hτinv hηinv hcw' (by rw [hb]; exact hαp)
      (hsz t hu hb) hxa' hxb' hg hq2' (by rw [hb2]; exact hb2h) (ratH_of_abs_eq hαh' hb) hτh hb1' hNb hNp
    refine ktLeafOK_mono ?_ le_rfl hd
    exact hTle (bB * Rn) rfl
  exact ⟨key _ hgam.1 hu1 hT1.2 (lvTerm1_b2 s0 n0 l) (hq1b _ hb1.1),
    key _ hgam.2 hu2 hT2.2 (lvTerm2_b2 s0 l) (hq1b _ hb1.2)⟩

end ThreeTen
end DirichletDivisor

module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsSized
public import DirichletDivisor.FrequencyLocalized.CubicSaddleChoice

@[expose] public section

set_option linter.style.whitespace false

/-!
# Saddle parameters with a cap on the Gaussian cutoff (Hiary Lemma 5.5, small `β`)

For small `β` the Gaussian cutoff `T = √(L/(πβ))` exceeds `1`.  The truncation order then
depends on `T`, which depends on `L`, which depends on the truncation order.  This circularity is
removed by capping `T ≤ U` for a fixed `U ≥ 1`: the order is sized for `U`, and `L` is defined
explicitly from that size (`satCapL`).  The only coupling left is the single inequality
`L ≤ π β U²`, i.e. `β ≳ L / U²`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The Gaussian exponent for cap `U`: large enough for `hA` and half of the `hΛ` budget at the
order sized for `U`. -/
noncomputable def satCapL (i : ℕ) (c R ε U : ℝ) : ℝ :=
  max 1 (max (Real.log (R ^ (i + 1) / (ε / 6)))
    ((Real.log (satNBound (24 * U ^ (i + 1)) ε) +
      satNBound (24 * U ^ (i + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
      ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε + 1) *
        Real.log ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε + 1) +
      ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε) * Real.log U +
      Real.log (6 / ε)) / 2))

theorem satNBound_ge_two (C ε : ℝ) : 2 ≤ satNBound C ε := by
  unfold satNBound
  have := le_max_left (0 : ℝ) (Real.logb 2 (C / ε))
  linarith

theorem satNBound_mono (C C' ε : ℝ) (hε : 0 < ε) (hC : 0 < C) (hCC : C ≤ C') :
    satNBound C ε ≤ satNBound C' ε := by
  unfold satNBound
  have hC' : 0 < C' := lt_of_lt_of_le hC hCC
  have h : Real.logb 2 (C / ε) ≤ Real.logb 2 (C' / ε) :=
    (Real.logb_le_logb (by norm_num) (div_pos hC hε) (div_pos hC' hε)).2
      (div_le_div_of_nonneg_right hCC hε.le)
  have := max_le_max (le_refl (0 : ℝ)) h
  linarith

theorem saddleTotalErr_le_cap (i : ℕ) (c β K R U ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hK1 : 1 ≤ K)
    (hpbK : 1 ≤ Real.pi * β * K) (hR : 0 < R) (hU1 : 1 ≤ U)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hLU : satCapL i c R ε U ≤ Real.pi * β * U ^ 2)
    (hDb : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)))
    (hGB0 : ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) *
        Real.log ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * (1 / Real.sqrt (8 * Real.pi * β))) :
    ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧
      saddleTotalErr i c β K R (Real.sqrt (satCapL i c R ε U / (Real.pi * β)))
        (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hπ := Real.pi_pos
  have hK : 0 < K := by linarith
  have hpb : 0 < Real.pi * β := mul_pos hπ hβ
  set L := satCapL i c R ε U with hLdef
  have hL1 : 1 ≤ L := le_max_left _ _
  have hL : 0 < L := by linarith
  have hLA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ L :=
    le_trans (le_max_left _ _) (le_max_right _ _)
  have hLΛ : (Real.log (satNBound (24 * U ^ (i + 1)) ε) +
      satNBound (24 * U ^ (i + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
      ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε + 1) *
        Real.log ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε + 1) +
      ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε) * Real.log U +
      Real.log (6 / ε)) / 2 ≤ L :=
    le_trans (le_max_right _ _) (le_max_right _ _)
  set T := Real.sqrt (L / (Real.pi * β)) with hTdef
  set T' := 1 / Real.sqrt (8 * Real.pi * β) with hT'def
  have hTsq : Real.pi * β * T ^ 2 = L := saddle_T_sq β L hβ hL
  have hTpos : 0 < T := Real.sqrt_pos.2 (div_pos hL hpb)
  have h8 : 0 < 8 * Real.pi * β := by positivity
  have h8s : 1 ≤ Real.sqrt (8 * Real.pi * β) := by
    have h := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 8 * Real.pi * β by nlinarith [hb])
    rwa [Real.sqrt_one] at h
  have hT'pos : 0 < T' := by
    have := Real.sqrt_pos.2 h8
    positivity
  have hT'1 : T' ≤ 1 := (div_le_one (by linarith)).2 h8s
  have hTU : T ≤ U := by
    rw [hTdef, Real.sqrt_le_iff]
    refine ⟨by linarith, ?_⟩
    rw [div_le_iff₀ hpb]
    nlinarith
  have hbT : 1 ≤ 2 * (2 * Real.pi * β) * T := by
    set u : ℝ := Real.pi * β with hu
    have hu4 : 1 / 4 ≤ u := by nlinarith [hb, hu]
    have hus : u * T ^ 2 = L := hTsq
    have e : 2 * (2 * Real.pi * β) * T = 4 * (u * T) := by rw [hu]; ring
    rw [e]
    by_contra h
    push Not at h
    have h1 : u * T < 1 / 4 := by linarith
    have h0 : 0 ≤ u * T := by positivity
    have h2 : (u * T) ^ 2 < 1 / 16 := by nlinarith
    have h3 : (u * T) ^ 2 = u * L := by
      calc (u * T) ^ 2 = u * (u * T ^ 2) := by ring
        _ = u * L := by rw [hus]
    have h4 : 1 / 4 ≤ u * L := by
      nlinarith [mul_nonneg (show 0 ≤ u by linarith) (show 0 ≤ L - 1 by linarith)]
    linarith
  have h1 : 1 ≤ 2 * Real.pi * K * β := by nlinarith [hpbK]
  have hQ := saddle_Tprime_hQ c β K hβ hcK hTK
  have hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2 := by
    rw [hTsq]; exact hLA
  have hlogT' : Real.log (max 1 T') = 0 := by
    rw [max_eq_left hT'1]; exact Real.log_one
  have hΛ : Real.log (satNBound (24 * T ^ (i + 1)) ε) +
        satNBound (24 * T ^ (i + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
        ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε + 1) *
          Real.log ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε + 1) +
        ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε) * Real.log (max 1 T) +
        Real.log (6 / ε) ≤ 2 * Real.pi * β * T ^ 2 := by
    have hTi : 0 < 24 * T ^ (i + 1) := by positivity
    have hNmono : satNBound (24 * T ^ (i + 1)) ε ≤ satNBound (24 * U ^ (i + 1)) ε := by
      refine satNBound_mono _ _ ε hε hTi ?_
      have := pow_le_pow_left₀ hTpos.le hTU (i + 1)
      linarith
    have hNt2 := satNBound_ge_two (24 * T ^ (i + 1)) ε
    have hNu2 := satNBound_ge_two (24 * U ^ (i + 1)) ε
    have hi0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i
    have hlogM : 0 ≤ Real.log (max 1 (2 * Real.pi * |c|)) :=
      Real.log_nonneg (le_max_left _ _)
    have a1 : Real.log (satNBound (24 * T ^ (i + 1)) ε) ≤
        Real.log (satNBound (24 * U ^ (i + 1)) ε) :=
      Real.log_le_log (by linarith) hNmono
    have a2 : satNBound (24 * T ^ (i + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) ≤
        satNBound (24 * U ^ (i + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) :=
      mul_le_mul_of_nonneg_right hNmono hlogM
    have a3 := mul_log_mono ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε + 1)
      ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε + 1)
      (by linarith) (by linarith)
    have hlogTU : Real.log (max 1 T) ≤ Real.log U :=
      Real.log_le_log (lt_of_lt_of_le one_pos (le_max_left _ _)) (max_le hU1 hTU)
    have hlogT0 : 0 ≤ Real.log (max 1 T) := Real.log_nonneg (le_max_left _ _)
    have hlogU0 : 0 ≤ Real.log U := Real.log_nonneg hU1
    have a4 : ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε) * Real.log (max 1 T) ≤
        ((i : ℝ) + 3 * satNBound (24 * U ^ (i + 1)) ε) * Real.log U :=
      mul_le_mul (by linarith) hlogTU hlogT0 (by linarith)
    have e : 2 * Real.pi * β * T ^ 2 = 2 * L := by rw [← hTsq]; ring
    rw [e]
    linarith
  have hGB : ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) *
        Real.log ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) +
      ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε) *
        Real.log (max 1 T') +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T' := by
    rw [hlogT']; linarith
  obtain ⟨n, nE, hn, hnE, -, -, h⟩ :=
    saddleTotalErr_le_sized i c β K R T T' ε hε hβ hK hR hTpos hT'pos hK1 hcK hb hbT hpbK h1
      hQ hA hΛ hDb hGB
  exact ⟨n, nE, hn, hnE, h⟩

end ThreeTen
end DirichletDivisor

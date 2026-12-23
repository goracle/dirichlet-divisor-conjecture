module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsKBudget

@[expose] public section

set_option linter.style.whitespace false

/-!
# The cap `U` can always be chosen (Hiary Lemma 5.5, saddle regime `β ≥ 1`)

`saddleTotalErr_le_cap_budget` needs a cap `U ≥ 1` with `satCapL ≤ π β U²`.  Here `satCapL` grows
only polylogarithmically in `U`, so `satCapL ≤ C₀ U` for a constant `C₀` (depending on `i, c, R, ε`
only), and `U = max 1 (C₀ / (π β))` works.  The result is the saddle error bound with no
hypothesis relating `β` to the Gaussian exponent: every `β ≥ 1` (not only `β ≥ L/π`) is covered.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem satNBound_le_lin (i : ℕ) (ε U : ℝ) (hε : 0 < ε) (hU : 1 ≤ U) :
    satNBound (24 * U ^ (i + 1)) ε ≤
      (2 * |Real.log (24 / ε)| + 2) + 2 * ((i : ℝ) + 1) * Real.log U := by
  have hU0 : 0 < U := by linarith
  have hl0 : 0 ≤ Real.log U := Real.log_nonneg hU
  have hy : 0 < 24 * U ^ (i + 1) / ε := by positivity
  have hlogy : Real.log (24 * U ^ (i + 1) / ε) =
      Real.log (24 / ε) + ((i : ℝ) + 1) * Real.log U := by
    have e : 24 * U ^ (i + 1) / ε = (24 / ε) * U ^ (i + 1) := by ring
    rw [e, Real.log_mul (by positivity) (by positivity), Real.log_pow]
    push_cast
    ring
  have hil : 0 ≤ ((i : ℝ) + 1) * Real.log U := mul_nonneg (by positivity) hl0
  have hTn : 0 ≤ |Real.log (24 / ε)| + ((i : ℝ) + 1) * Real.log U := by
    have := abs_nonneg (Real.log (24 / ε)); linarith
  have hb : max 0 (Real.logb 2 (24 * U ^ (i + 1) / ε)) ≤
      2 * (|Real.log (24 / ε)| + ((i : ℝ) + 1) * Real.log U) := by
    apply max_le
    · linarith
    · rw [Real.logb, hlogy]
      have hs : Real.log (24 / ε) + ((i : ℝ) + 1) * Real.log U ≤
          |Real.log (24 / ε)| + ((i : ℝ) + 1) * Real.log U := by
        linarith [le_abs_self (Real.log (24 / ε))]
      have h2 := Real.log_two_gt_d9
      by_cases h : Real.log (24 / ε) + ((i : ℝ) + 1) * Real.log U ≤ 0
      · have : (Real.log (24 / ε) + ((i : ℝ) + 1) * Real.log U) / Real.log 2 ≤ 0 :=
          div_nonpos_of_nonpos_of_nonneg h (by linarith)
        linarith
      · push Not at h
        rw [div_le_iff₀ (by linarith)]
        nlinarith [mul_nonneg hTn (show (0 : ℝ) ≤ Real.log 2 - 1 / 2 by linarith)]
  unfold satNBound
  linarith

theorem satCapL_le_linear (i : ℕ) (c R ε : ℝ) (hε : 0 < ε) :
    ∃ C0 : ℝ, 1 ≤ C0 ∧ ∀ U : ℝ, 1 ≤ U → satCapL i c R ε U ≤ C0 * U := by
  obtain ⟨a, ha⟩ : ∃ a : ℝ, a = 2 * |Real.log (24 / ε)| + 2 := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b : ℝ, b = 2 * ((i : ℝ) + 1) := ⟨_, rfl⟩
  obtain ⟨m, hm⟩ : ∃ m : ℝ, m = Real.log (max 1 (2 * Real.pi * |c|)) := ⟨_, rfl⟩
  obtain ⟨p, hp⟩ : ∃ p : ℝ, p = (i : ℝ) + 3 * a + 1 := ⟨_, rfl⟩
  obtain ⟨q, hq⟩ : ∃ q : ℝ, q = 3 * b := ⟨_, rfl⟩
  obtain ⟨A6, hA6⟩ : ∃ A6 : ℝ, A6 = |Real.log (6 / ε)| := ⟨_, rfl⟩
  obtain ⟨c0, hc0⟩ : ∃ c0 : ℝ, c0 = a + a * m + p ^ 2 + A6 := ⟨_, rfl⟩
  obtain ⟨c1, hc1⟩ : ∃ c1 : ℝ, c1 = b + b * m + 2 * p * q + p := ⟨_, rfl⟩
  obtain ⟨c2, hc2⟩ : ∃ c2 : ℝ, c2 = q ^ 2 + q := ⟨_, rfl⟩
  obtain ⟨S, hS⟩ : ∃ S : ℝ, S = c0 + c1 + 4 * c2 := ⟨_, rfl⟩
  obtain ⟨AR, hAR⟩ : ∃ AR : ℝ, AR = |Real.log (R ^ (i + 1) / (ε / 6))| := ⟨_, rfl⟩
  have hi0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i
  have ha0 : 2 ≤ a := by rw [ha]; have := abs_nonneg (Real.log (24 / ε)); linarith
  have hb0 : 0 ≤ b := by rw [hb]; linarith
  have hm0 : 0 ≤ m := by rw [hm]; exact Real.log_nonneg (le_max_left _ _)
  have hp0 : 0 ≤ p := by rw [hp]; linarith
  have hq0 : 0 ≤ q := by rw [hq]; linarith
  have hA60 : 0 ≤ A6 := by rw [hA6]; exact abs_nonneg _
  have hAR0 : 0 ≤ AR := by rw [hAR]; exact abs_nonneg _
  have hc00 : 0 ≤ c0 := by rw [hc0]; positivity
  have hc10 : 0 ≤ c1 := by rw [hc1]; positivity
  have hc20 : 0 ≤ c2 := by rw [hc2]; positivity
  have hS0 : 0 ≤ S := by rw [hS]; linarith
  refine ⟨1 + AR + S, by linarith, ?_⟩
  intro U hU
  have hU0 : 0 < U := by linarith
  have hl0 : 0 ≤ Real.log U := Real.log_nonneg hU
  have hlU : Real.log U ≤ U := by
    have := Real.log_le_sub_one_of_pos hU0; linarith
  have hl2 : (Real.log U) ^ 2 ≤ 4 * U := by
    have hsq : 0 < Real.sqrt U := Real.sqrt_pos.2 hU0
    have h1 := Real.log_le_sub_one_of_pos hsq
    rw [Real.log_sqrt hU0.le] at h1
    have h2 : Real.log U ≤ 2 * Real.sqrt U := by linarith
    have h3 := Real.sq_sqrt hU0.le
    nlinarith
  have hNle := satNBound_le_lin i ε U hε hU
  have hN2 := satNBound_ge_two (24 * U ^ (i + 1)) ε
  have hNle' : satNBound (24 * U ^ (i + 1)) ε ≤ a + b * Real.log U := by
    rw [ha, hb]; linarith
  have hexp : (1 + AR + S) * U = U + AR * U + S * U := by ring
  have hARU : AR ≤ AR * U := le_mul_of_one_le_right hAR0 hU
  have hARU0 : 0 ≤ AR * U := by positivity
  have hSU : S * U = c0 * U + c1 * U + 4 * c2 * U := by rw [hS]; ring
  have e0 : c0 ≤ c0 * U := by nlinarith [mul_nonneg hc00 (sub_nonneg.2 hU)]
  have e1 : c1 * Real.log U ≤ c1 * U := mul_le_mul_of_nonneg_left hlU hc10
  have e2 : c2 * (Real.log U) ^ 2 ≤ c2 * (4 * U) := mul_le_mul_of_nonneg_left hl2 hc20
  have hSU0 : 0 ≤ S * U := by positivity
  unfold satCapL
  refine max_le (by nlinarith) (max_le ?_ ?_)
  · have : Real.log (R ^ (i + 1) / (ε / 6)) ≤ AR := by rw [hAR]; exact le_abs_self _
    linarith
  · have hNle2 := hNle'
    have hlogM := hm
    generalize satNBound (24 * U ^ (i + 1)) ε = N at hNle2 hN2 ⊢
    rw [← hm]
    have t1 : Real.log N ≤ N - 1 := Real.log_le_sub_one_of_pos (by linarith)
    have t2 : N * m ≤ (a + b * Real.log U) * m := mul_le_mul_of_nonneg_right hNle2 hm0
    have hX1 : 1 ≤ (i : ℝ) + 3 * N + 1 := by linarith
    have t3a : Real.log ((i : ℝ) + 3 * N + 1) ≤ (i : ℝ) + 3 * N + 1 := by
      have := Real.log_le_sub_one_of_pos (show 0 < (i : ℝ) + 3 * N + 1 by linarith)
      linarith
    have t3b : ((i : ℝ) + 3 * N + 1) * Real.log ((i : ℝ) + 3 * N + 1) ≤
        ((i : ℝ) + 3 * N + 1) * ((i : ℝ) + 3 * N + 1) :=
      mul_le_mul_of_nonneg_left t3a (by linarith)
    have hXle : (i : ℝ) + 3 * N + 1 ≤ p + q * Real.log U := by
      rw [hp, hq, hb]; nlinarith
    have t3c : ((i : ℝ) + 3 * N + 1) * ((i : ℝ) + 3 * N + 1) ≤
        (p + q * Real.log U) * (p + q * Real.log U) :=
      mul_self_le_mul_self (by linarith) hXle
    have t4 : ((i : ℝ) + 3 * N) * Real.log U ≤ (p + q * Real.log U) * Real.log U :=
      mul_le_mul_of_nonneg_right (by linarith) hl0
    have t5 : Real.log (6 / ε) ≤ A6 := by rw [hA6]; exact le_abs_self _
    have key : (a + b * Real.log U) + (a + b * Real.log U) * m +
        (p + q * Real.log U) * (p + q * Real.log U) +
        (p + q * Real.log U) * Real.log U + A6 =
        c0 + c1 * Real.log U + c2 * (Real.log U) ^ 2 := by
      rw [hc0, hc1, hc2]; ring
    have hlogN : Real.log N ≤ a + b * Real.log U := by linarith
    have hLam : Real.log N + N * m + ((i : ℝ) + 3 * N + 1) * Real.log ((i : ℝ) + 3 * N + 1) +
        ((i : ℝ) + 3 * N) * Real.log U + Real.log (6 / ε) ≤
        c0 + c1 * Real.log U + c2 * (Real.log U) ^ 2 := by
      linarith
    have hfin : c0 + c1 * Real.log U + c2 * (Real.log U) ^ 2 ≤ S * U := by
      rw [hSU]; nlinarith
    linarith

theorem saddleTotalErr_exists_cap (i : ℕ) (c β K V R ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hK1 : 1 ≤ K)
    (hpbK : 1 ≤ Real.pi * β * K) (hKV : K ≤ V) (hR : 0 < R)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hB : 15 * β + ((i : ℝ) + 3 * satNV i V ε + 1) *
        Real.log ((i : ℝ) + 3 * satNV i V ε + 1) +
      (i : ℝ) * Real.log (2 * V) + Real.log (6 / ε) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β))) :
    ∃ U : ℝ, 1 ≤ U ∧ ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧
      saddleTotalErr i c β K R (Real.sqrt (satCapL i c R ε U / (Real.pi * β)))
        (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hpb : 0 < Real.pi * β := mul_pos Real.pi_pos hβ
  obtain ⟨C0, hC0, hC⟩ := satCapL_le_linear i c R ε hε
  set U : ℝ := max 1 (C0 / (Real.pi * β)) with hUdef
  have hU1 : 1 ≤ U := le_max_left _ _
  have hCU : C0 ≤ Real.pi * β * U := by
    have h : C0 / (Real.pi * β) ≤ U := le_max_right _ _
    rw [div_le_iff₀ hpb] at h
    linarith
  have hLU : satCapL i c R ε U ≤ Real.pi * β * U ^ 2 := by
    refine le_trans (hC U hU1) ?_
    have := mul_le_mul_of_nonneg_right hCU (show (0 : ℝ) ≤ U by linarith)
    nlinarith
  exact ⟨U, hU1, saddleTotalErr_le_cap_budget i c β K V R U ε hε hβ hb hK1 hpbK hKV hR hU1 hcK hTK
    hLU hB⟩

/-- `πβK/√(8πβ) ≥ K/6` once `4πβ ≥ 1`. -/
theorem saddle_rhs_ge (β K : ℝ) (hβ : 0 < β) (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hK : 0 ≤ K) :
    K / 6 ≤ Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)) := by
  have h8 : 0 < 8 * Real.pi * β := by have := Real.pi_pos; positivity
  have hs : 4 / 3 ≤ Real.sqrt (8 * Real.pi * β) := by
    have h := Real.sqrt_le_sqrt (show ((4 : ℝ) / 3) ^ 2 ≤ 8 * Real.pi * β by nlinarith [hb])
    rwa [Real.sqrt_sq (by norm_num)] at h
  set s := Real.sqrt (8 * Real.pi * β) with hsdef
  have hs0 : 0 < s := by linarith
  have hs2 : s ^ 2 = 8 * Real.pi * β := Real.sq_sqrt h8.le
  have e : Real.pi * β * K * (1 / s) = K * s / 8 := by
    rw [show Real.pi * β = s ^ 2 / 8 by linarith]
    field_simp
    try ring
  rw [e]
  nlinarith

/-- Simplified saddle bound: `β` in a window, `|c|K ≤ 1/100`, and one polylog budget
`15 β₁ + Φ_V ≤ K/6`.  No separate hypotheses on `1/√(8πβ) ≤ K` or `|c|K ≤ β/3`. -/
theorem saddleTotalErr_exists_cap_simple (i : ℕ) (c β β1 K V R ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hββ1 : β ≤ β1)
    (hK1 : 1 ≤ K) (hpbK : 1 ≤ Real.pi * β * K) (hKV : K ≤ V) (hR : 0 < R)
    (hc : |c| * K ≤ 1 / 100)
    (hB : 15 * β1 + (((i : ℝ) + 3 * satNV i V ε + 1) *
        Real.log ((i : ℝ) + 3 * satNV i V ε + 1) +
      (i : ℝ) * Real.log (2 * V) + Real.log (6 / ε)) ≤ K / 6) :
    ∃ U : ℝ, 1 ≤ U ∧ ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧
      saddleTotalErr i c β K R (Real.sqrt (satCapL i c R ε U / (Real.pi * β)))
        (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have h8 : 0 < 8 * Real.pi * β := by have := Real.pi_pos; positivity
  have hs : 4 / 3 ≤ Real.sqrt (8 * Real.pi * β) := by
    have h := Real.sqrt_le_sqrt (show ((4 : ℝ) / 3) ^ 2 ≤ 8 * Real.pi * β by nlinarith [hb])
    rwa [Real.sqrt_sq (by norm_num)] at h
  have hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K := by
    have hs0 : 0 < Real.sqrt (8 * Real.pi * β) := by linarith
    rw [div_le_iff₀ hs0]
    nlinarith
  have hβ16 : 1 / 16 ≤ β := by
    nlinarith [mul_le_mul_of_nonneg_right Real.pi_le_four hβ.le]
  have hcK : |c| * K ≤ β / 3 := by linarith
  have hrhs := saddle_rhs_ge β K hβ hb (by linarith)
  exact saddleTotalErr_exists_cap i c β K V R ε hε hβ hb hK1 hpbK hKV hR hcK hTK (by linarith)

end ThreeTen
end DirichletDivisor

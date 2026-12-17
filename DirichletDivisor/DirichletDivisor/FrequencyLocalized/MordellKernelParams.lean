module

public import DirichletDivisor.FrequencyLocalized.MordellKernelEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter choice for the Mordell kernel evaluator

For `σ ∈ (0,1]`, `0 ≤ v ≤ V`, and `48(V+1) ≤ 2^q`, taking `m = 7N+q` gives
`EerrBd σ v m N ≤ 2/(σ·2^N)` (`EerrBd_le`).  The remainder satisfies
`RerrBd ≤ 32·2^{-J}` once `32 J ≤ Re rate(u+K)` (`RerrBd_le`).  Everything is linear in
`p + log(1/σ)` for a target accuracy `2^{-p}` (`mordellK_params`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset
open scoped Classical

theorem exp_four_N_two_le (N : ℕ) : Real.exp (4 * (N : ℝ) + 2) ≤ 2 ^ (6 * N + 3) := by
  have h1 : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have e4 : Real.exp 4 = Real.exp 1 ^ 4 := by
    rw [← Real.exp_natCast_mul]; norm_num
  have e2 : Real.exp 2 = Real.exp 1 ^ 2 := by
    rw [← Real.exp_natCast_mul]; norm_num
  have hp : (0 : ℝ) < Real.exp 1 := Real.exp_pos 1
  have h4 : Real.exp 4 ≤ 64 := by
    rw [e4]
    have : Real.exp 1 ^ 4 ≤ (2.7182818286 : ℝ) ^ 4 := pow_le_pow_left₀ hp.le h1.le 4
    refine this.trans ?_
    norm_num
  have h2 : Real.exp 2 ≤ 8 := by
    rw [e2]
    have : Real.exp 1 ^ 2 ≤ (2.7182818286 : ℝ) ^ 2 := pow_le_pow_left₀ hp.le h1.le 2
    refine this.trans ?_
    norm_num
  have : Real.exp (4 * (N : ℝ) + 2) = Real.exp 4 ^ N * Real.exp 2 := by
    rw [show 4 * (N : ℝ) + 2 = (N : ℝ) * 4 + 2 by ring, Real.exp_add, Real.exp_natCast_mul]
  rw [this]
  calc Real.exp 4 ^ N * Real.exp 2 ≤ 64 ^ N * 8 :=
        mul_le_mul (pow_le_pow_left₀ (Real.exp_pos 4).le h4 N) h2 (Real.exp_pos 2).le
          (by positivity)
    _ = 2 ^ (6 * N + 3) := by
        rw [pow_add, pow_mul]; norm_num

theorem EerrBd_le (σ v V : ℝ) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hv0 : 0 ≤ v) (hvV : v ≤ V)
    (N q : ℕ) (hq : 48 * (V + 1) ≤ 2 ^ q) :
    EerrBd σ v (7 * N + q) N ≤ 2 / (σ * 2 ^ N) := by
  unfold EerrBd
  by_cases h : useWatson σ v N
  · rw [if_pos h]
    obtain ⟨hvpos, hw⟩ := h
    have hw2 : 2 ≤ mordellW σ v := by
      have : (0 : ℝ) ≤ N := Nat.cast_nonneg N
      linarith
    have hW : mordellW σ v = Real.pi * v ^ 2 / σ := rfl
    have hsq : σ ^ 2 ≤ (Real.pi * v) ^ 2 := by
      rw [hW, le_div_iff₀ hσ0] at hw2
      nlinarith [Real.pi_gt_three]
    have hσπ : σ ≤ Real.pi * v := by
      by_contra hcon
      push Not at hcon
      nlinarith [Real.pi_pos, mul_pos Real.pi_pos hvpos]
    have hre : Real.pi * v ≤ (mordellRate v).re := by
      rw [mordellRate_re]
      have := mordellC_ge_half
      nlinarith [Real.pi_pos, mul_pos Real.pi_pos hvpos]
    have hrσ : σ ≤ (mordellRate v).re := hσπ.trans hre
    have h1 : 1 / (mordellRate v).re ≤ 1 / σ := one_div_le_one_div_of_le hσ0 hrσ
    have hpow : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ N := by positivity
    calc (1 / 2 : ℝ) ^ N * (1 / (mordellRate v).re) ≤ (1 / 2 : ℝ) ^ N * (1 / σ) :=
          mul_le_mul_of_nonneg_left h1 hpow
      _ ≤ 2 / (σ * 2 ^ N) := by
          have e : (1 / 2 : ℝ) ^ N * (1 / σ) = 1 / (σ * 2 ^ N) := by
            rw [one_div_pow]; field_simp
          rw [e]
          exact div_le_div_of_nonneg_right (by norm_num) (by positivity)
  · rw [if_neg h]
    have hV : 0 ≤ V := hv0.trans hvV
    have hw : mordellW σ v ≤ 4 * (N : ℝ) + 2 := by
      by_cases hv : 0 < v
      · have h' : ¬ (4 * (N : ℝ) + 2 ≤ mordellW σ v) := fun hh => h ⟨hv, hh⟩
        linarith [not_le.mp h']
      · have : v = 0 := le_antisymm (not_lt.1 hv) hv0
        rw [this]
        unfold mordellW
        simp
        positivity
    have hexp : Real.exp (mordellW σ v) ≤ 2 ^ (6 * N + 3) :=
      (Real.exp_le_exp.2 hw).trans (exp_four_N_two_le N)
    have hamp : mordellAmp σ v ≤ (V + 1) / σ := by
      unfold mordellAmp
      refine max_le ?_ ?_
      · set s := Real.sqrt σ with hs
        have hs0 : 0 < s := Real.sqrt_pos.2 hσ0
        have hs2 : s ^ 2 = σ := Real.sq_sqrt hσ0.le
        have hs1 : s ≤ 1 := by
          rw [hs]; rw [show (1 : ℝ) = Real.sqrt 1 by simp]
          exact Real.sqrt_le_sqrt hσ1
        rw [← hs2, div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith
      · rw [abs_of_nonneg hv0]
        exact div_le_div_of_nonneg_right (by linarith) hσ0.le
    have hpow : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ (7 * N + q) := by positivity
    have hA0 : 0 ≤ mordellAmp σ v := by
      unfold mordellAmp
      exact le_max_of_le_right (by positivity)
    calc 16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ (7 * N + q)
        ≤ 16 / 3 * ((V + 1) / σ) * 2 ^ (6 * N + 3) * (1 / 2 : ℝ) ^ (7 * N + q) := by
          apply mul_le_mul_of_nonneg_right _ hpow
          apply mul_le_mul (mul_le_mul_of_nonneg_left hamp (by norm_num)) hexp
            (Real.exp_pos _).le (by positivity)
      _ = (128 / 3 * (V + 1)) / (σ * 2 ^ N * 2 ^ q) := by
          have h7 : (2 : ℝ) ^ (7 * N) = 2 ^ (6 * N) * 2 ^ N := by
            rw [← pow_add]; ring_nf
          have h6 : (2 : ℝ) ^ (6 * N + 3) = 2 ^ (6 * N) * 8 := by
            rw [pow_add]; norm_num
          rw [one_div_pow, pow_add (2 : ℝ) (7 * N) q, h7, h6]
          field_simp
          ring
      _ ≤ 2 / (σ * 2 ^ N) := by
          have ht : (0 : ℝ) < 2 ^ N := by positivity
          have hs : (0 : ℝ) < 2 ^ q := by positivity
          have hle : 128 / 3 * (V + 1) ≤ 2 * 2 ^ q := by linarith
          rw [div_le_div_iff₀ (by positivity) (by positivity)]
          have := mul_le_mul_of_nonneg_right hle (mul_pos hσ0 ht).le
          nlinarith [this]

theorem RerrBd_le (σ u : ℝ) (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) (K J : ℕ)
    (hβ : 32 * (J : ℝ) ≤ (mordellRate (u + K)).re) (hβ1 : 1 ≤ (mordellRate (u + K)).re) :
    RerrBd σ u K J ≤ 32 * (1 / 2 : ℝ) ^ J := by
  unfold RerrBd
  set β := (mordellRate (u + K)).re with hβdef
  have hβ0 : 0 < β := by linarith
  have hJ0 : (0 : ℝ) ≤ J := Nat.cast_nonneg J
  have hfac : (J.factorial : ℝ) ≤ (J : ℝ) ^ J := by exact_mod_cast Nat.factorial_le_pow J
  have h1 : (8 : ℝ) ^ J * ((J.factorial : ℝ) / β ^ (J + 1)) ≤
      8 ^ J * (((J : ℝ) ^ J) / β ^ (J + 1)) :=
    mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hfac (by positivity)) (by positivity)
  have h2 : (8 : ℝ) ^ J * (((J : ℝ) ^ J) / β ^ (J + 1)) = (8 * (J : ℝ) / β) ^ J * (1 / β) := by
    rw [div_pow, mul_pow, pow_succ]
    field_simp
  have h3 : (8 * (J : ℝ) / β) ^ J ≤ (1 / 4 : ℝ) ^ J :=
    pow_le_pow_left₀ (by positivity) (by rw [div_le_iff₀ hβ0]; linarith) J
  have h4 : 1 / β ≤ 1 := by rw [div_le_one hβ0]; exact hβ1
  have h5 : (8 : ℝ) ^ J * ((J.factorial : ℝ) / β ^ (J + 1)) ≤ (1 / 4 : ℝ) ^ J := by
    refine h1.trans ?_
    rw [h2]
    calc (8 * (J : ℝ) / β) ^ J * (1 / β) ≤ (1 / 4 : ℝ) ^ J * 1 :=
          mul_le_mul h3 h4 (by positivity) (by positivity)
      _ = _ := mul_one _
  have hremD : remD σ J ≤ 7 * ((J : ℝ) + 2) := by
    unfold remD
    have he : Real.exp (Real.pi * σ / 16) ≤ Real.exp 1 := by
      apply Real.exp_le_exp.2
      nlinarith [Real.pi_le_four, Real.pi_pos]
    have h1' : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
    nlinarith
  have hJ2 : (J : ℝ) + 2 ≤ 2 ^ (J + 1) := by
    have := Nat.lt_two_pow_self (n := J + 1)
    have h' : J + 2 ≤ 2 ^ (J + 1) := this
    exact_mod_cast h'
  have hremD0 : 0 ≤ remD σ J := by unfold remD; positivity
  have hq0 : (0 : ℝ) ≤ (1 / 4 : ℝ) ^ J := by positivity
  calc remD σ J * 8 ^ J * ((J.factorial : ℝ) / β ^ (J + 1))
      = remD σ J * ((8 : ℝ) ^ J * ((J.factorial : ℝ) / β ^ (J + 1))) := by ring
    _ ≤ remD σ J * (1 / 4 : ℝ) ^ J := mul_le_mul_of_nonneg_left h5 hremD0
    _ ≤ 7 * ((J : ℝ) + 2) * (1 / 4 : ℝ) ^ J := mul_le_mul_of_nonneg_right hremD hq0
    _ ≤ 7 * 2 ^ (J + 1) * (1 / 4 : ℝ) ^ J := by
        apply mul_le_mul_of_nonneg_right _ hq0
        linarith
    _ = 14 * (1 / 2 : ℝ) ^ J := by
        have : (2 : ℝ) ^ J * (1 / 4 : ℝ) ^ J = (1 / 2 : ℝ) ^ J := by
          rw [← mul_pow]; norm_num
        calc 7 * (2 : ℝ) ^ (J + 1) * (1 / 4 : ℝ) ^ J
            = 14 * ((2 : ℝ) ^ J * (1 / 4 : ℝ) ^ J) := by rw [pow_succ]; ring
          _ = _ := by rw [this]
    _ ≤ 32 * (1 / 2 : ℝ) ^ J := by
        have : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ J := by positivity
        linarith

theorem halfErrBd_le (σ u : ℝ) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (K N q Jr : ℕ)
    (hu0 : -(1 / 2) ≤ u) (hu1 : u ≤ 1 / 2) (hq : 48 * ((K : ℝ) + 1) ≤ 2 ^ q) :
    halfErrBd σ u K (7 * N + q) N Jr ≤
      2 * ((K : ℝ) * (2 / (σ * 2 ^ N))) + RerrBd σ u K Jr := by
  unfold halfErrBd
  have hs : ∑ l ∈ range K, EerrBd σ (u + (2 * (l : ℝ) + 1) / 2) (7 * N + q) N ≤
      ∑ l ∈ range K, 2 / (σ * 2 ^ N) := by
    refine Finset.sum_le_sum (fun l hl => ?_)
    have hl' : l < K := mem_range.1 hl
    have hl'' : (l : ℝ) + 1 ≤ K := by exact_mod_cast hl'
    have hl0 : (0 : ℝ) ≤ l := Nat.cast_nonneg l
    exact EerrBd_le σ _ (K : ℝ) hσ0 hσ1 (by linarith) (by linarith) N q hq
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hs
  linarith

theorem rate_re_ge (u K : ℝ) (h : 0 ≤ u + K) : Real.pi * (u + K) ≤ (mordellRate (u + K)).re := by
  rw [mordellRate_re]
  have := mordellC_ge_half
  nlinarith [Real.pi_pos, mul_nonneg Real.pi_pos.le h]

theorem mordellK_params_aux (τ u : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hu0 : -(1 / 2) ≤ u) (hu1 : u ≤ 1 / 2) (p L K N q m : ℕ) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (hK : K = 11 * (p + 7)) (hN : N = p + L + 4 + K) (hq : q = 6 + K) (hm : m = 7 * N + q) :
    ‖mordellKApprox τ u K m N (p + 7) - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p := by
  subst hm
  have hσ0 : 0 < 2 * τ := by linarith
  have hσ1 : 2 * τ ≤ 1 := by linarith
  have hp0 : (0 : ℝ) ≤ p := Nat.cast_nonneg p
  have hK' : (K : ℝ) = 11 * ((p : ℝ) + 7) := by rw [hK]; push_cast; ring
  have hKr : (77 : ℝ) ≤ K := by linarith
  have hKq : 48 * ((K : ℝ) + 1) ≤ 2 ^ q := by
    have h1 : K + 1 ≤ 2 ^ K := Nat.lt_two_pow_self (n := K)
    have h2 : (K : ℝ) + 1 ≤ 2 ^ K := by exact_mod_cast h1
    rw [hq, pow_add]
    have h3 : (0 : ℝ) < 2 ^ K := by positivity
    norm_num
    linarith
  have hu1' : 0 < u + K := by linarith
  have hu2' : 0 < -u + K := by linarith
  have hmain := mordellK_approx_err τ u hτ K (7 * N + q) N (p + 7) hu1' hu2'
  refine hmain.trans ?_
  unfold mordellKErrBd
  have hA := halfErrBd_le (2 * τ) u hσ0 hσ1 K N q (p + 7) hu0 hu1 hKq
  have hB := halfErrBd_le (2 * τ) (-u) hσ0 hσ1 K N q (p + 7) (by linarith) (by linarith) hKq
  have hβ : ∀ u' : ℝ, -(1 / 2) ≤ u' → 32 * (((p + 7 : ℕ) : ℝ)) ≤ (mordellRate (u' + K)).re := by
    intro u' hu'
    have hx : 0 ≤ u' + K := by linarith
    have hge := rate_re_ge u' K hx
    have h3 := mul_le_mul_of_nonneg_right Real.pi_gt_three.le hx
    push_cast
    linarith
  have hR : ∀ u' : ℝ, -(1 / 2) ≤ u' → RerrBd (2 * τ) u' K (p + 7) ≤ (1 / 4 : ℝ) * (1 / 2) ^ p := by
    intro u' hu'
    have h32 := hβ u' hu'
    have h1 : (1 : ℝ) ≤ (mordellRate (u' + K)).re := by
      push_cast at h32; linarith
    have := RerrBd_le (2 * τ) u' hσ0.le hσ1 K (p + 7) h32 h1
    refine this.trans (le_of_eq ?_)
    rw [pow_add]; norm_num; ring
  have hRA := hR u hu0
  have hRB := hR (-u) (by linarith)
  have hσL : 1 ≤ (2 * τ) * 2 ^ L := by linarith
  have hE : 2 * ((K : ℝ) * (2 / ((2 * τ) * 2 ^ N))) ≤ (1 / 4 : ℝ) * (1 / 2) ^ p := by
    have h2N : (2 : ℝ) ^ N = 2 ^ p * 2 ^ L * 16 * 2 ^ K := by
      rw [hN, pow_add, pow_add, pow_add]; norm_num
    have hK2 : (K : ℝ) ≤ 2 ^ K := by
      have : K < 2 ^ K := Nat.lt_two_pow_self (n := K)
      exact_mod_cast this.le
    have hpos : (0 : ℝ) < 2 ^ K := by positivity
    have hp2 : (0 : ℝ) < 2 ^ p := by positivity
    have hL2 : (0 : ℝ) < 2 ^ L := by positivity
    have e : 2 * ((K : ℝ) * (2 / ((2 * τ) * 2 ^ N))) =
        4 * K / ((2 * τ) * 2 ^ L * 16 * 2 ^ K * 2 ^ p) := by
      rw [h2N]; field_simp; ring
    rw [e, one_div_pow, div_le_iff₀ (by positivity)]
    have : (1 / 4 : ℝ) * (1 / 2 ^ p) * ((2 * τ) * 2 ^ L * 16 * 2 ^ K * 2 ^ p) =
        4 * ((2 * τ) * 2 ^ L) * 2 ^ K := by
      field_simp <;> norm_num
    rw [this]
    nlinarith [mul_le_mul_of_nonneg_right hσL hpos.le]
  linarith

/-- **Parameters for accuracy `2^{-p}`.**  All sizes are linear in `p + L`, where `2^{-L} ≤ 2τ`. -/
theorem mordellK_params (τ u : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hu0 : -(1 / 2) ≤ u) (hu1 : u ≤ 1 / 2) (p L : ℕ) (hL : 1 ≤ 2 ^ L * (2 * τ)) :
    ‖mordellKApprox τ u (11 * (p + 7)) (7 * (p + L + 4 + 11 * (p + 7)) + (6 + 11 * (p + 7)))
        (p + L + 4 + 11 * (p + 7)) (p + 7) - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p :=
  mordellK_params_aux τ u hτ hτ4 hu0 hu1 p L _ _ _ _ hL rfl rfl rfl rfl

end ThreeTen
end DirichletDivisor

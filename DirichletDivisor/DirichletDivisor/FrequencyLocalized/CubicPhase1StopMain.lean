module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Bridge
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Exists
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Piece
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Params
public import DirichletDivisor.FrequencyLocalized.QuadPhase1Hand
public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableForm
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Stop2
public import DirichletDivisor.FrequencyLocalized.QuadPhase1NearData

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1, stop level with `N_r ≥ Λ` (WP5 part (b))

At the stop level `r` of `phase1_stop_exists` either `N_r < Λ` (boundary stop,
`CubicPhase1Stop2`) or `N_r ≥ Λ` and `c_r N_r² ≤ 2/Λ`.  In the second case Euler–Maclaurin applies
exactly as at a level: `cubic_phase1_piece` on `[-1/4, 1/4]` gives the same lead + endpoint
form with error `B ε /2 + η·w + δ`, provided `Λ ≥ 96` (so that `2/Λ ≤ 1/48`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_stop_len_cond (Λ c₀ : ℝ) (R s r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀) (hrR : r ≤ R)
    (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧ |8 ^ r * c₀| * (K : ℝ) ^ 2 ≤ 1 / 48 := by
  have hNe := phase1N_eq_len R s r hrR
  have hge : (96 : ℝ) ≤ ((2 ^ (R - r) * s : ℕ) : ℝ) := by rw [← hNe]; linarith
  have hpos : 1 ≤ 2 ^ (R - r) * s := by
    have : (1 : ℝ) ≤ ((2 ^ (R - r) * s : ℕ) : ℝ) := by linarith
    exact_mod_cast this
  obtain ⟨K, hK⟩ : ∃ K, 2 ^ (R - r) * s = K + 1 := ⟨2 ^ (R - r) * s - 1, by omega⟩
  have hKN : (K : ℝ) + 1 = phase1N (((2 ^ R * s : ℕ)) : ℝ) r := by
    rw [hNe, hK]; push_cast; ring
  have hK4 : 4 ≤ K := by
    have : (96 : ℝ) ≤ (K : ℝ) + 1 := by rw [hKN]; linarith
    have : (95 : ℝ) ≤ K := by linarith
    exact_mod_cast (show 4 ≤ K by
      have : (4 : ℝ) ≤ K := by linarith
      exact_mod_cast this)
  refine ⟨K, hK, hK4, ?_⟩
  have hc' : 0 ≤ 8 ^ r * c₀ := by positivity
  rw [abs_of_nonneg hc']
  have hKle : (K : ℝ) ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r := by rw [← hKN]; linarith
  have h1 : (K : ℝ) ^ 2 ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 :=
    pow_le_pow_left₀ (by positivity) hKle 2
  have h2 : 2 / Λ ≤ 1 / 48 := by
    rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith
  unfold phase1c at hcN
  calc 8 ^ r * c₀ * (K : ℝ) ^ 2 ≤ 8 ^ r * c₀ * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 :=
        mul_le_mul_of_nonneg_left h1 hc'
    _ ≤ 2 / Λ := hcN
    _ ≤ 1 / 48 := h2

/-- **Stop level `r` with `N_r ≥ Λ`, EM form.** -/
theorem phase1_stop_main_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀) (hrR : r ≤ R)
    (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧
      ∀ (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (M : ℕ) (hM1 : 1 ≤ M)
        (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ)) (hΛ' : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4)
        (η δ : ℝ) (T : ℝ → ℕ → ℂ) (L : ℂ)
        (hT0 : ∀ l ≤ 2 * M, ‖T 0 l - l53G (phase1G G₀ r) l 0 (-1 / 4) (1 / 4)‖ ≤ η)
        (hTK : ∀ l ≤ 2 * M, ‖T (K : ℝ) l - l53G (phase1G G₀ r) l (K : ℝ) (-1 / 4) (1 / 4)‖ ≤ η)
        (hL : ‖L - ∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ r x *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ r * c₀) y)‖ ≤ δ),
        ‖((K : ℂ) ^ j)⁻¹ * phase1Main G₀ R s j c₀ r -
            (L + cubicEndpointsApprox K j M (8 ^ r * c₀) T)‖ ≤
          B * ε * (1 / 2) + η * cubicEndpointsWeight K j M (8 ^ r * c₀) + δ := by
  obtain ⟨K, hlen, h4, hcK⟩ := phase1_stop_len_cond Λ c₀ R s r hΛ hc hrR hN hcN
  refine ⟨K, hlen, h4, fun ε hε0 hε1 M hM1 hM hΛ' η δ T L hT0 hTK hL => ?_⟩
  have := cubic_phase1_piece (phase1G G₀ r) (phase1G_continuous G₀ hG r) B
    (fun x _ => phase1G_norm_le G₀ B hB r x) K j h4 (8 ^ r * c₀) hcK hε0 hε1 hM1 hM hΛ'
    (u := -1 / 4) (v := 1 / 4) (by norm_num [abs_of_pos, abs_neg]) (by norm_num [abs_of_pos])
    η δ T L hT0 hTK hL
  have e : |(1 / 4 : ℝ) - -1 / 4| = 1 / 2 := by norm_num [abs_of_pos]
  rw [e] at this
  unfold phase1Main
  rw [hlen]
  exact this

/-- **Stop level (`N_r ≥ Λ`) for the theta sum with near-evaluator tables.**  There are `K`, a table
`T` of explicit `nearTotal` sums (data exposed through `phase1_table_family`) and a lead value `L`
such that, once `Λ`-largeness holds, `K^{-j} phase1Main r` is within `Bε/2 + ξ/2` of
`L + cubicEndpointsApprox`. -/
theorem phase1_stop_theta_near (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : 0 < αG) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀)
    (hrR : r ≤ R) (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (T : ℝ → ℕ → ℂ) (L : ℂ),
          ‖((K : ℂ) ^ j)⁻¹ * phase1Main (thetaG0 n0 a0 αG b0) R s j c₀ r -
              (L + cubicEndpointsApprox K j M (8 ^ r * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2) := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_stop_main_error (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j r
    hΛ hc hrR hN hcN
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨M, hM1, hM, hM4⟩ := phase1_M_choice K j ε hε0 hε1 h4 hΛ'
  obtain ⟨η, δ, hη, hδ, hηδ⟩ := phase1_eta_delta_choice
    (cubicEndpointsWeight K j M (8 ^ r * c₀)) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  obtain ⟨T, -, -, -, -, -, -, -, hacc⟩ := phase1_table_family n0 hn0 a0 αG b0 0 hα r (-1 / 4) (1 / 4)
    (by norm_num) η hη cc
  have hKp : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have hs : 0 < schedLens (phase1State a0 αG b0 r) n0 0 := by simpa [schedLens] using (by omega : 0 < n0)
  obtain ⟨L, hL⟩ := phase1_L_exists_edge n0 a0 αG b0 r 0 K j (8 ^ r * c₀) (-1 / 4) (1 / 4)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  refine ⟨M, T, L, ?_⟩
  have := hmain ε hε0 hε1 M hM1 hM hM4 η δ T L
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc (K : ℝ) l) hL
  linarith

/-- **Stop dispatch for `K = 2^R`** (block length `s = 1`): the least stop level `m ≤ R` together with
minimality (`hmin` for all earlier levels), the stop disjunction and `c_m N_m² ≤ 2/Λ`. -/
theorem phase1_stop_dispatch (Λ c₀ : ℝ) (R : ℕ) (hΛ : 1 < Λ) (hc : 0 ≤ c₀)
    (h0 : c₀ * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ) :
    ∃ m ≤ R, (∀ i < m, ¬(phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i < Λ ∨
        1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i ^ 2)) ∧
      (phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m < Λ ∨
        1 / Λ < phase1c c₀ m * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ^ 2) ∧
      phase1c c₀ m * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ^ 2 ≤ 2 / Λ := by
  classical
  have hK : (((2 ^ R * 1 : ℕ)) : ℝ) = (2 : ℝ) ^ R := by push_cast; ring
  rw [hK]
  set K : ℝ := (2 : ℝ) ^ R with hKdef
  let P : ℕ → Prop := fun m => phase1N K m < Λ ∨ 1 / Λ < phase1c c₀ m * phase1N K m ^ 2
  have hPR : P R := by
    left
    unfold phase1N
    rw [hKdef, div_self (by positivity)]
    exact hΛ
  have hex : ∃ m, P m := ⟨R, hPR⟩
  refine ⟨Nat.find hex, Nat.find_min' hex hPR, fun i hi => Nat.find_min hex hi,
    Nat.find_spec hex, ?_⟩
  have hΛ0 : 0 < Λ := by linarith
  rcases Nat.eq_zero_or_pos (Nat.find hex) with h | h
  · rw [h, phase1_cN_sq]
    simp only [pow_zero, one_mul]
    have : (0 : ℝ) ≤ 1 / Λ := by positivity
    have h2 : 1 / Λ ≤ 2 / Λ := by gcongr; norm_num
    linarith
  · have hmin := Nat.find_min hex (show Nat.find hex - 1 < Nat.find hex by omega)
    simp only [P, not_or, not_lt] at hmin
    obtain ⟨_, hle⟩ := hmin
    rw [phase1_cN_sq] at hle ⊢
    have e : (2 : ℝ) ^ Nat.find hex = 2 * 2 ^ (Nat.find hex - 1) := by
      rw [← pow_succ']; congr 1; omega
    rw [e]
    have : 2 * 2 ^ (Nat.find hex - 1) * c₀ * K ^ 2 = 2 * (2 ^ (Nat.find hex - 1) * c₀ * K ^ 2) := by
      ring
    rw [this, show 2 / Λ = 2 * (1 / Λ) by ring]
    linarith

/-- Closed form of `∫_{-1/4}^{1/4} e(t x) dx` (zero frequency gives `1/2`). -/
noncomputable def halfSinc (t : ℝ) : ℂ :=
  if t = 0 then 1 / 2 else (unitPhase (t / 4) - unitPhase (-t / 4)) / (2 * Real.pi * Complex.I * t)

theorem integral_unitPhase_mul (t : ℝ) :
    (∫ x in (-1 / 4 : ℝ)..(1 / 4), unitPhase (t * x)) = halfSinc t := by
  unfold halfSinc
  split_ifs with h
  · subst h; simp [unitPhase]; norm_num
  · have hc : (2 * Real.pi * Complex.I * (t : ℂ)) ≠ 0 := by
      have : (t : ℂ) ≠ 0 := by exact_mod_cast h
      simp [Real.pi_ne_zero, Complex.I_ne_zero, this]
    have e : ∀ x : ℝ, unitPhase (t * x) = Complex.exp ((2 * Real.pi * Complex.I * (t : ℂ)) * (x : ℂ)) := by
      intro x; unfold unitPhase; push_cast; ring_nf
    simp_rw [e]
    rw [integral_exp_mul_complex hc]
    unfold unitPhase
    push_cast
    congr 2 <;> ring_nf

/-- **Boundary stop for the theta sum, exact closed form.**  Every term is an integral of a pure
exponential, so `phase1Main i` equals an explicit finite sum of `halfSinc` values: no evaluator,
no error. -/
theorem phase1_main_theta_closed (n0 : ℕ) (a0 αG b0 c₀ : ℝ) (R s j i : ℕ) :
    phase1Main (thetaG0 n0 a0 αG b0) R s j c₀ i =
      ∑ k ∈ Finset.range (2 ^ (R - i) * s), ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c₀ * (k : ℝ) ^ 3) *
        ∑ m ∈ Finset.range n0, unitPhase (a0 * (m : ℝ) + b0 * (m : ℝ) ^ 2) *
          halfSinc (αG / 2 ^ i * (m : ℝ) + (k : ℝ)) := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  rw [phase1_main_expand _ hG]
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1
  have h1 : ∀ x : ℝ, phase1G (thetaG0 n0 a0 αG b0) i x * unitPhase ((k : ℝ) * x) =
      ∑ m ∈ Finset.range n0, unitPhase (a0 * (m : ℝ) + b0 * (m : ℝ) ^ 2) *
        unitPhase ((αG / 2 ^ i * (m : ℝ) + (k : ℝ)) * x) := by
    intro x
    rw [phase1G_theta]
    unfold thetaSum phase1State
    simp only
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [← unitPhase_add, ← unitPhase_add]
    congr 1
    ring
  simp_rw [h1]
  rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl fun m _ => ?_
    rw [intervalIntegral.integral_const_mul, integral_unitPhase_mul]
  · intro m _
    exact (continuous_const.mul (unitPhase_continuous.comp
      (continuous_const.mul continuous_id))).intervalIntegrable _ _

/-- **Stop-level value for the theta sum (part (b) closed).**  For block length `2^R` and
`c₀ 4^R ≤ 1/Λ`, `Λ ≥ 96`, there is a stop level `m ≤ R` with the minimality hypothesis `hmin`
(so levels `< m` fall under `phase1_total_explicit`) and either an exact closed form (boundary stop
`N_m < Λ`) or the EM-form value with near-evaluator table and lead (`N_m ≥ Λ`). -/
theorem phase1_stop_value (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : 0 < αG) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R j : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀)
    (h0 : c₀ * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) (cc : ℕ) :
    ∃ m ≤ R, (∀ i < m, ¬(phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i < Λ ∨
        1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i ^ 2)) ∧
      ((phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m < Λ ∧
        phase1Main (thetaG0 n0 a0 αG b0) R 1 j c₀ m =
          ∑ k ∈ Finset.range (2 ^ (R - m) * 1), ((k : ℕ) : ℂ) ^ j *
            unitPhase (8 ^ m * c₀ * (k : ℝ) ^ 3) *
            ∑ q ∈ Finset.range n0, unitPhase (a0 * (q : ℝ) + b0 * (q : ℝ) ^ 2) *
              halfSinc (αG / 2 ^ m * (q : ℝ) + (k : ℝ))) ∨
       (Λ ≤ phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ∧
        ∃ K : ℕ, 2 ^ (R - m) * 1 = K + 1 ∧ 4 ≤ K ∧
          (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
            ∃ (M : ℕ) (T : ℝ → ℕ → ℂ) (L : ℂ),
              ‖((K : ℂ) ^ j)⁻¹ * phase1Main (thetaG0 n0 a0 αG b0) R 1 j c₀ m -
                  (L + cubicEndpointsApprox K j M (8 ^ m * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2))) := by
  obtain ⟨m, hmR, hmin, hstop, hcN⟩ := phase1_stop_dispatch Λ c₀ R (by linarith) hc h0
  refine ⟨m, hmR, hmin, ?_⟩
  by_cases hlt : phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m < Λ
  · exact Or.inl ⟨hlt, phase1_main_theta_closed n0 a0 αG b0 c₀ R 1 j m⟩
  · refine Or.inr ⟨not_lt.1 hlt, ?_⟩
    exact phase1_stop_theta_near n0 hn0 a0 αG b0 hα B hB Λ c₀ R 1 j m hΛ hc hmR (not_lt.1 hlt) hcN
      ε ξ hε0 hε1 hξ cc

/-- **Stop level for `αG < 0` (decoupled orientation).**  There are `K`, a table
`T` of explicit `nearTotal` sums (data exposed through `phase1_table_family`) and a lead value `L`
such that, once `Λ`-largeness holds, `K^{-j} phase1Main r` is within `Bε/2 + ξ/2` of
`L + cubicEndpointsApprox`. -/
theorem phase1_stop_theta_near_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀)
    (hrR : r ≤ R) (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (T : ℝ → ℕ → ℂ) (L : ℂ),
          ‖((K : ℂ) ^ j)⁻¹ * phase1Main (thetaG0 n0 a0 αG b0) R s j c₀ r -
              (L + cubicEndpointsApprox K j M (8 ^ r * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2) := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_stop_main_error (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j r
    hΛ hc hrR hN hcN
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨M, hM1, hM, hM4⟩ := phase1_M_choice K j ε hε0 hε1 h4 hΛ'
  obtain ⟨η, δ, hη, hδ, hηδ⟩ := phase1_eta_delta_choice
    (cubicEndpointsWeight K j M (8 ^ r * c₀)) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  obtain ⟨T, -, -, -, -, -, -, -, hacc⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 0 hα r (-1 / 4) (1 / 4)
    (by norm_num) η hη cc
  have hKp : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have hs : 0 < schedLens (phase1State a0 αG b0 r) n0 0 := by simpa [schedLens] using (by omega : 0 < n0)
  obtain ⟨L, hL⟩ := phase1_L_exists_edge n0 a0 αG b0 r 0 K j (8 ^ r * c₀) (-1 / 4) (1 / 4)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  refine ⟨M, T, L, ?_⟩
  have := hmain ε hε0 hε1 M hM1 hM hM4 η δ T L
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc (K : ℝ) l) hL
  linarith

/-- **Stop-level value, `αG < 0`.**  For block length `2^R` and
`c₀ 4^R ≤ 1/Λ`, `Λ ≥ 96`, there is a stop level `m ≤ R` with the minimality hypothesis `hmin`
(so levels `< m` fall under `phase1_total_explicit`) and either an exact closed form (boundary stop
`N_m < Λ`) or the EM-form value with near-evaluator table and lead (`N_m ≥ Λ`). -/
theorem phase1_stop_value_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R j : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀)
    (h0 : c₀ * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) (cc : ℕ) :
    ∃ m ≤ R, (∀ i < m, ¬(phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i < Λ ∨
        1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i ^ 2)) ∧
      ((phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m < Λ ∧
        phase1Main (thetaG0 n0 a0 αG b0) R 1 j c₀ m =
          ∑ k ∈ Finset.range (2 ^ (R - m) * 1), ((k : ℕ) : ℂ) ^ j *
            unitPhase (8 ^ m * c₀ * (k : ℝ) ^ 3) *
            ∑ q ∈ Finset.range n0, unitPhase (a0 * (q : ℝ) + b0 * (q : ℝ) ^ 2) *
              halfSinc (αG / 2 ^ m * (q : ℝ) + (k : ℝ))) ∨
       (Λ ≤ phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ∧
        ∃ K : ℕ, 2 ^ (R - m) * 1 = K + 1 ∧ 4 ≤ K ∧
          (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
            ∃ (M : ℕ) (T : ℝ → ℕ → ℂ) (L : ℂ),
              ‖((K : ℂ) ^ j)⁻¹ * phase1Main (thetaG0 n0 a0 αG b0) R 1 j c₀ m -
                  (L + cubicEndpointsApprox K j M (8 ^ m * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2))) := by
  obtain ⟨m, hmR, hmin, hstop, hcN⟩ := phase1_stop_dispatch Λ c₀ R (by linarith) hc h0
  refine ⟨m, hmR, hmin, ?_⟩
  by_cases hlt : phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m < Λ
  · exact Or.inl ⟨hlt, phase1_main_theta_closed n0 a0 αG b0 c₀ R 1 j m⟩
  · refine Or.inr ⟨not_lt.1 hlt, ?_⟩
    exact phase1_stop_theta_near_neg n0 hn0 a0 αG b0 hα B hB Λ c₀ R 1 j m hΛ hc hmR (not_lt.1 hlt) hcN
      ε ξ hε0 hε1 hξ cc

/-- The decoupled quadratic factor is the theta factor with `αG = -1`. -/
theorem quadSumF_fun_eq_thetaG0 (n0 : ℕ) (a b : ℝ) :
    (fun x : ℝ => quadSumF n0 a b x) = thetaG0 n0 a (-1) b := by
  funext x
  rw [quadSumF_eq_thetaSum]
  unfold thetaG0
  congr 1
  ring

/-- **Level-0 decomposition (c2).**  The power-of-two cubic sum is the level-0 edge plus the level-0
main term of Phase 1, with `G₀ = thetaG0 (2^R) a (-1) b`. -/
theorem cubicSumW_eq_phase1_zero (R j : ℕ) (a b c : ℝ) :
    cubicSumW (2 ^ R) j a b c =
      phase1Edge (thetaG0 (2 ^ R) a (-1) b) R 1 j c 0 +
        phase1Main (thetaG0 (2 ^ R) a (-1) b) R 1 j c 0 := by
  rw [cubic_decouple_split]
  have hG : (fun x : ℝ => quadSumF (2 ^ R) a b x) = thetaG0 (2 ^ R) a (-1) b :=
    quadSumF_fun_eq_thetaG0 _ a b
  unfold decoupleIntegrand phase1Edge phase1Main cubicS phase1G
  simp only [pow_zero, div_one, Nat.sub_zero, mul_one]
  have hfun : ∀ x : ℝ, quadSumF (2 ^ R) a b x = thetaG0 (2 ^ R) a (-1) b x := fun x =>
    congrFun hG x
  simp_rw [hfun]
  ring

/-- **Level-0 edge error (c2).**  For block length `2^R ≥ Λ ≥ 96` and `c · 4^R ≤ 2/Λ`, the level-0
edge `phase1Edge … 0` is approximated in EM form exactly as at a level. -/
theorem phase1_edge0_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c : ℝ) (R j : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c)
    (hN : Λ ≤ (2 : ℝ) ^ R) (hcN : c * ((2 : ℝ) ^ R) ^ 2 ≤ 2 / Λ) :
    ∃ K : ℕ, 2 ^ R = K + 1 ∧ 4 ≤ K ∧
      ∀ (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (M : ℕ) (hM1 : 1 ≤ M)
        (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ)) (hΛ' : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4)
        (η δ : ℝ) (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ)
        (hT10 : ∀ l ≤ 2 * M, ‖T₁ 0 l - l53G (phase1G G₀ 0) l 0 (-1 / 2) (-1 / 4)‖ ≤ η)
        (hT1K : ∀ l ≤ 2 * M,
          ‖T₁ (K : ℝ) l - l53G (phase1G G₀ 0) l (K : ℝ) (-1 / 2) (-1 / 4)‖ ≤ η)
        (hL1 : ‖L₁ - ∫ x in (-1 / 2 : ℝ)..(-1 / 4), phase1G G₀ 0 x *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)‖ ≤ δ)
        (hT30 : ∀ l ≤ 2 * M, ‖T₃ 0 l - l53G (phase1G G₀ 0) l 0 (1 / 4) (1 / 2)‖ ≤ η)
        (hT3K : ∀ l ≤ 2 * M,
          ‖T₃ (K : ℝ) l - l53G (phase1G G₀ 0) l (K : ℝ) (1 / 4) (1 / 2)‖ ≤ η)
        (hL3 : ‖L₃ - ∫ x in (1 / 4 : ℝ)..(1 / 2), phase1G G₀ 0 x *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)‖ ≤ δ),
        ‖((K : ℂ) ^ j)⁻¹ * phase1Edge G₀ R 1 j c 0 -
            ((L₁ + cubicEndpointsApprox K j M c T₁) +
              (L₃ + cubicEndpointsApprox K j M c T₃))‖ ≤
          2 * (B * ε * (1 / 4) + η * cubicEndpointsWeight K j M c + δ) := by
  have hN' : Λ ≤ phase1N (((2 ^ R * 1 : ℕ)) : ℝ) 0 := by
    unfold phase1N; push_cast; simpa using hN
  have hcN' : phase1c c 0 * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) 0 ^ 2 ≤ 2 / Λ := by
    unfold phase1c phase1N; push_cast; simpa using hcN
  obtain ⟨K, hlen, h4, hcK⟩ := phase1_stop_len_cond Λ c R 1 0 hΛ hc (Nat.zero_le _) hN' hcN'
  refine ⟨K, by simpa using hlen, h4, fun ε hε0 hε1 M hM1 hM hΛ' η δ T₁ T₃ L₁ L₃ hT10 hT1K hL1 hT30 hT3K hL3 => ?_⟩
  simp only [pow_zero, one_mul] at hcK
  have := phase1_edge_error (phase1G G₀ 0) (phase1G_continuous G₀ hG 0) B
    (fun x _ => phase1G_norm_le G₀ B hB 0 x) K j h4 c hcK hε0 hε1 hM1 hM hΛ' η δ
    T₁ T₃ L₁ L₃ hT10 hT1K hL1 hT30 hT3K hL3
  unfold phase1Edge
  have hl : 2 ^ (R - 0) * 1 = K + 1 := hlen
  rw [hl]
  simpa using this

/-- **Level-0 edge for `αG < 0` with near-evaluator tables and leads.** -/
theorem phase1_edge0_theta_near_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c : ℝ) (R j : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c)
    (hN : Λ ≤ (2 : ℝ) ^ R) (hcN : c * ((2 : ℝ) ^ R) ^ 2 ≤ 2 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ) :
    ∃ K : ℕ, 2 ^ R = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ),
          ‖((K : ℂ) ^ j)⁻¹ * phase1Edge (thetaG0 n0 a0 αG b0) R 1 j c 0 -
              ((L₁ + cubicEndpointsApprox K j M c T₁) +
                (L₃ + cubicEndpointsApprox K j M c T₃))‖ ≤ 2 * (B * ε * (1 / 4)) + ξ) := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_edge0_error (thetaG0 n0 a0 αG b0) hG B hB Λ c R j hΛ hc hN hcN
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨M, hM1, hM, hM4⟩ := phase1_M_choice K j ε hε0 hε1 h4 hΛ'
  obtain ⟨η, δ, hη, hδ, hηδ⟩ := phase1_eta_delta_choice
    (cubicEndpointsWeight K j M c) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  obtain ⟨T₁, -, -, -, -, -, -, -, hacc1⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 0 hα 0
    (-1 / 2) (-1 / 4) (by norm_num) η hη cc
  obtain ⟨T₃, -, -, -, -, -, -, -, hacc3⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 0 hα 0
    (1 / 4) (1 / 2) (by norm_num) η hη cc
  have hKp : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have hs : 0 < schedLens (phase1State a0 αG b0 0) n0 0 := by
    simpa [schedLens] using (by omega : 0 < n0)
  obtain ⟨L₁, hL1⟩ := phase1_L_exists_edge n0 a0 αG b0 0 0 K j c (-1 / 2) (-1 / 4)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  obtain ⟨L₃, hL3⟩ := phase1_L_exists_edge n0 a0 αG b0 0 0 K j c (1 / 4) (1 / 2)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  refine ⟨M, T₁, T₃, L₁, L₃, ?_⟩
  have := hmain ε hε0 hε1 M hM1 hM hM4 η δ T₁ T₃ L₁ L₃
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc1 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc1 (K : ℝ) l) hL1
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc3 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc3 (K : ℝ) l) hL3
  linarith

/-- **Half-threshold dispatch.**  With the stop rule at `Λ ≥ 192`, every level `i ≤ m` (the stop
level included) satisfies the level hypothesis at threshold `Λ/2`: `N_i ≥ Λ/2` and
`c_i N_i² ≤ 2/Λ`.  This makes the stop level an ordinary EM level, so no separate boundary
branch is needed. -/
theorem phase1_dispatch_half (Λ c₀ : ℝ) (R : ℕ) (hΛ : 192 ≤ Λ) (hc : 0 ≤ c₀)
    (hN0 : Λ ≤ (2 : ℝ) ^ R) (h0 : c₀ * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ) :
    ∃ m ≤ R, (∀ i < m + 1, ¬(phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i < Λ / 2 ∨
        1 / (Λ / 2) < phase1c c₀ i * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) i ^ 2)) ∧
      Λ / 2 ≤ phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ∧
      phase1c c₀ m * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ^ 2 ≤ 2 / Λ := by
  obtain ⟨m, hmR, hmin, -, hcN⟩ := phase1_stop_dispatch Λ c₀ R (by linarith) hc h0
  have hΛ0 : 0 < Λ := by linarith
  have h12 : 1 / Λ ≤ 2 / Λ := by gcongr; norm_num
  have hdiv : 1 / (Λ / 2) = 2 / Λ := by field_simp
  have hNm : Λ / 2 ≤ phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · subst h
      unfold phase1N
      have : ((2 ^ R * 1 : ℕ) : ℝ) = (2 : ℝ) ^ R := by push_cast; ring
      rw [this]; simp only [pow_zero, div_one]; linarith
    · have h1 := hmin (m - 1) (by omega)
      simp only [not_or, not_lt] at h1
      have e : phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m = phase1N (((2 ^ R * 1 : ℕ)) : ℝ) (m - 1) / 2 := by
        unfold phase1N
        have : (2 : ℝ) ^ m = 2 ^ (m - 1) * 2 := by rw [← pow_succ]; congr 1; omega
        rw [this]; field_simp
      rw [e]; linarith [h1.1]
  refine ⟨m, hmR, fun i hi => ?_, hNm, hcN⟩
  rw [hdiv]
  by_cases him : i < m
  · have h1 := hmin i him
    simp only [not_or, not_lt] at h1 ⊢
    refine ⟨by linarith [h1.1], by linarith [h1.2]⟩
  · have : i = m := by omega
    subst this
    simp only [not_or, not_lt]
    exact ⟨hNm, hcN⟩

/-- **Power-of-two cubic sum, assembled (c3).**  For `2^R ≥ Λ ≥ 192` and `c·4^R ≤ 1/Λ`, the cubic sum
`∑_{k<2^R} k^j e(ak + bk² + ck³)` equals, up to an explicit error, the level-0 edge value plus the
Phase 1 level terms plus the stop term, all in EM form with near-evaluator tables and leads. -/
theorem cubic_pow2_assembly (R j : ℕ) (hR : 1 ≤ R) (a b c : ℝ) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 (2 ^ R) a (-1) b x‖ ≤ B) (Λ : ℝ) (hΛ : 192 ≤ Λ) (hc : 0 ≤ c)
    (hN0 : Λ ≤ (2 : ℝ) ^ R) (h0 : c * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ)
    (hlarge : ∀ K : ℕ, Λ / 2 ≤ (K : ℝ) + 1 → 32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ m ≤ R, ∃ (Kc Mf Me : ℕ → ℕ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
      (K0 M0 Ms : ℕ) (T₁ T₃ Ts : ℝ → ℕ → ℂ) (L₁ L₃ Ls : ℂ),
      (∀ i ≤ m, 2 ^ (R - i) = Kc i + 1) ∧ 2 ^ R = K0 + 1 ∧
      ‖cubicSumW (2 ^ R) j a b c -
          (((K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))) +
            (2 ^ (m * j) * ((Kc m : ℂ) ^ j * (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts)) +
              ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i)))))‖ ≤
        (K0 : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ) +
          (2 ^ (m * j) * ((Kc m : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) +
            ∑ i ∈ Finset.range m, 2 ^ (i * j) *
              (2 ^ j * ((Kc (i + 1) : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ)) +
                (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2))) := by
  have hΛ0 : 0 < Λ := by linarith
  have hn0 : 2 ≤ 2 ^ R := by
    calc 2 = 2 ^ 1 := by norm_num
      _ ≤ 2 ^ R := Nat.pow_le_pow_right (by norm_num) hR
  obtain ⟨m, hmR, hmin, hNm, hcm⟩ := phase1_dispatch_half Λ c R hΛ hc hN0 h0
  have hdiv : (2 : ℝ) / Λ ≤ 2 / (Λ / 2) := by
    rw [div_le_div_iff₀ hΛ0 (by linarith)]; nlinarith
  have hNm' : Λ / 2 ≤ ((2 ^ (R - m) * 1 : ℕ) : ℝ) := by
    rw [← phase1N_eq_len R 1 m hmR]; exact hNm
  have hN_i : ∀ i ≤ m, ∀ K : ℕ, 2 ^ (R - i) * 1 = K + 1 → Λ / 2 ≤ (K : ℝ) + 1 := by
    intro i hi K hK
    have hmono : ((2 ^ (R - m) * 1 : ℕ) : ℝ) ≤ ((2 ^ (R - i) * 1 : ℕ) : ℝ) := by
      exact_mod_cast Nat.mul_le_mul_right 1 (Nat.pow_le_pow_right (by norm_num) (by omega))
    rw [hK] at hmono
    have hNm'' := hNm'
    push_cast at hmono hNm''
    linarith
  -- totals over the levels `i < m`, with the stop level an ordinary EM level
  obtain ⟨Kc, Mf, Me, T, Te₁, Te₃, L, Le₁, Le₃, -, -, -, -, hKc, htot⟩ :=
    phase1_total_theta_near_neg (2 ^ R) hn0 a (-1) b (by norm_num) B hB (Λ / 2) c R 1 j
      (by linarith) hc (m + 1) hmin m (by omega) hmR ε ξ hε0 hε1 hξ cc
      (fun i hi K hK => hlarge K (hN_i i hi K hK))
  -- stop term
  have hcm' : phase1c c m * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ^ 2 ≤ 2 / (Λ / 2) := hcm.trans hdiv
  obtain ⟨Ks, hlens, h4s, hms⟩ := phase1_stop_theta_near_neg (2 ^ R) hn0 a (-1) b (by norm_num) B hB
    (Λ / 2) c R 1 j m (by linarith) hc hmR hNm hcm' ε ξ hε0 hε1 hξ cc
  have hKcm := (hKc m le_rfl)
  have hKeq : Ks = Kc m := by omega
  subst hKeq
  obtain ⟨Ms, Ts, Ls, hstop⟩ := hms (hlarge (Kc m) (hN_i m le_rfl (Kc m) hlens))
  -- level-0 edge
  have hN0' : Λ / 2 ≤ (2 : ℝ) ^ R := by linarith
  have hc0 : c * ((2 : ℝ) ^ R) ^ 2 ≤ 2 / (Λ / 2) := by
    refine h0.trans ?_
    rw [div_le_div_iff₀ hΛ0 (by linarith)]; nlinarith
  obtain ⟨K0, hK0, h40, hedge⟩ := phase1_edge0_theta_near_neg (2 ^ R) hn0 a (-1) b (by norm_num) B hB
    (Λ / 2) c R j (by linarith) hc hN0' hc0 ε ξ hε0 hε1 hξ cc
  obtain ⟨M0, T₁, T₃, L₁, L₃, hedge'⟩ := hedge (hlarge K0 (by
    have : ((2 ^ R : ℕ) : ℝ) = (K0 : ℝ) + 1 := by exact_mod_cast hK0
    push_cast at this; linarith))
  refine ⟨m, hmR, Kc, Mf, Me, T, Te₁, Te₃, L, Le₁, Le₃, K0, M0, Ms, T₁, T₃, Ts, L₁, L₃, Ls,
    fun i hi => by simpa using (hKc i hi).1, hK0, ?_⟩
  set G0 := thetaG0 (2 ^ R) a (-1) b with hG0
  have hK0pos : (0 : ℝ) < (K0 : ℝ) := by exact_mod_cast (by omega : 0 < K0)
  have hKspos : (0 : ℝ) < (Kc m : ℝ) := by exact_mod_cast (by omega : 0 < Kc m)
  have e1 := norm_unnormalize (K0 : ℝ) hK0pos j _ _ _ (by simpa using hedge')
  have e2 := norm_unnormalize (Kc m : ℝ) hKspos j _ _ _ (by simpa using hstop)
  rw [cubicSumW_eq_phase1_zero R j a b c]
  have h2n : ‖(2 : ℂ) ^ (m * j)‖ = 2 ^ (m * j) := by simp
  have key : phase1Edge G0 R 1 j c 0 + phase1Main G0 R 1 j c 0 -
      (((K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))) +
            (2 ^ (m * j) * ((Kc m : ℂ) ^ j * (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts)) +
              ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i))))) =
      (phase1Edge G0 R 1 j c 0 - (K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))) +
      ((phase1Main G0 R 1 j c 0 - 2 ^ (m * j) * phase1Main G0 R 1 j c m -
          ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i))) ) +
        2 ^ (m * j) * (phase1Main G0 R 1 j c m - (Kc m : ℂ) ^ j *
          (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts))) := by
    ring
  rw [key]
  refine (norm_add_le _ _).trans ?_
  have hmul : ‖(2 : ℂ) ^ (m * j) * (phase1Main G0 R 1 j c m - (Kc m : ℂ) ^ j *
          (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts))‖ ≤
        2 ^ (m * j) * ((Kc m : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) := by
    rw [norm_mul, h2n]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    simpa using e2
  have h1 : ‖phase1Edge G0 R 1 j c 0 - (K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))‖ ≤ (K0 : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ) := by
    simpa using e1
  have h3 := htot
  have h4 := norm_add_le ((phase1Main G0 R 1 j c 0 - 2 ^ (m * j) * phase1Main G0 R 1 j c m -
          ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i))) ))
    (2 ^ (m * j) * (phase1Main G0 R 1 j c m - (Kc m : ℂ) ^ j *
          (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts))
    )
  linarith [h1, h3, hmul, h4]

end ThreeTen
end DirichletDivisor

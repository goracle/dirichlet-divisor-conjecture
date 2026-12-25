module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Level

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 bridge: levels of the unrolled recursion satisfy the Euler–Maclaurin side conditions

At level `i < m` (before the stop) with `Λ ≥ 48`, the length `2^(R-i)·s` equals `K_i + 1` with
`4 ≤ K_i` and `|8^i c₀| K_i² ≤ 1/48`; the level factor `phase1G G₀ i` is continuous and bounded by
`B` if `G₀` is, and so is its `-1/2` shift on `[-3/4, 3/4]`.  This produces `phase1_level_edge_error`
and `phase1_level_four_error`, the one-level bounds for `phase1Edge i` and `phase1Four i` with every
side condition discharged except the evaluator data `T, L` and the parameters `ε, M, η, δ`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1N_eq_len (R s i : ℕ) (hi : i ≤ R) :
    phase1N (((2 ^ R * s : ℕ)) : ℝ) i = ((2 ^ (R - i) * s : ℕ) : ℝ) := by
  unfold phase1N
  have h : (2 : ℝ) ^ R = 2 ^ i * 2 ^ (R - i) := by rw [← pow_add]; congr 1; omega
  push_cast
  rw [h]
  have : (2 : ℝ) ^ i ≠ 0 := by positivity
  field_simp

theorem phase1G_continuous (G₀ : ℝ → ℂ) (hG : Continuous G₀) (i : ℕ) :
    Continuous (phase1G G₀ i) :=
  hG.comp (continuous_id.div_const _)

theorem phase1G_norm_le (G₀ : ℝ → ℂ) (B : ℝ) (hB : ∀ x, ‖G₀ x‖ ≤ B) (i : ℕ) (x : ℝ) :
    ‖phase1G G₀ i x‖ ≤ B := hB _

/-- Level lengths: for `i < m` before the stop. -/
theorem phase1_level_len_cond (Λ c₀ : ℝ) (R s : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (i : ℕ) (hi : i < m) (hiR : i ≤ R) :
    ∃ K : ℕ, 2 ^ (R - i) * s = K + 1 ∧ 4 ≤ K ∧ |8 ^ i * c₀| * (K : ℝ) ^ 2 ≤ 1 / 48 := by
  have hN := phase1N_eq_len R s i hiR
  have h1 := hmin i hi
  simp only [not_or, not_lt] at h1
  have hge : (48 : ℝ) ≤ ((2 ^ (R - i) * s : ℕ) : ℝ) := by rw [← hN]; linarith [h1.1]
  have hpos : 1 ≤ 2 ^ (R - i) * s := by
    have : (1 : ℝ) ≤ ((2 ^ (R - i) * s : ℕ) : ℝ) := by linarith
    exact_mod_cast this
  obtain ⟨K, hK⟩ : ∃ K, 2 ^ (R - i) * s = K + 1 := ⟨2 ^ (R - i) * s - 1, by omega⟩
  have hKN : (K : ℝ) + 1 = phase1N (((2 ^ R * s : ℕ)) : ℝ) i := by
    rw [hN, hK]; push_cast; ring
  obtain ⟨h4, hcK⟩ := phase1_level_EM_hyp Λ _ c₀ hΛ hc m hmin i hi K hKN
  exact ⟨K, hK, h4, by simpa [phase1c] using hcK⟩

/-- **Level `i` edge pieces, all side conditions discharged.**  There is `K` with
`2^(R-i)·s = K+1` such that, for any parameters and evaluator data, `K^{-j}·phase1Edge i` is
approximated as in `phase1_edge_error`. -/
theorem phase1_level_edge_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (i : ℕ) (hi : i < m) (hiR : i ≤ R) :
    ∃ K : ℕ, 2 ^ (R - i) * s = K + 1 ∧ 4 ≤ K ∧
      ∀ (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (M : ℕ) (hM1 : 1 ≤ M)
        (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ)) (hΛ' : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4)
        (η δ : ℝ) (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ)
        (hT10 : ∀ l ≤ 2 * M, ‖T₁ 0 l - l53G (phase1G G₀ i) l 0 (-1 / 2) (-1 / 4)‖ ≤ η)
        (hT1K : ∀ l ≤ 2 * M,
          ‖T₁ (K : ℝ) l - l53G (phase1G G₀ i) l (K : ℝ) (-1 / 2) (-1 / 4)‖ ≤ η)
        (hL1 : ‖L₁ - ∫ x in (-1 / 2 : ℝ)..(-1 / 4), phase1G G₀ i x *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ)
        (hT30 : ∀ l ≤ 2 * M, ‖T₃ 0 l - l53G (phase1G G₀ i) l 0 (1 / 4) (1 / 2)‖ ≤ η)
        (hT3K : ∀ l ≤ 2 * M,
          ‖T₃ (K : ℝ) l - l53G (phase1G G₀ i) l (K : ℝ) (1 / 4) (1 / 2)‖ ≤ η)
        (hL3 : ‖L₃ - ∫ x in (1 / 4 : ℝ)..(1 / 2), phase1G G₀ i x *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ),
        ‖((K : ℂ) ^ j)⁻¹ * phase1Edge G₀ R s j c₀ i -
            ((L₁ + cubicEndpointsApprox K j M (8 ^ i * c₀) T₁) +
              (L₃ + cubicEndpointsApprox K j M (8 ^ i * c₀) T₃))‖ ≤
          2 * (B * ε * (1 / 4) + η * cubicEndpointsWeight K j M (8 ^ i * c₀) + δ) := by
  obtain ⟨K, hlen, h4, hcK⟩ := phase1_level_len_cond Λ c₀ R s hΛ hc m hmin i hi hiR
  refine ⟨K, hlen, h4, fun ε hε0 hε1 M hM1 hM hΛ' η δ T₁ T₃ L₁ L₃ hT10 hT1K hL1 hT30 hT3K hL3 => ?_⟩
  have := phase1_edge_error (phase1G G₀ i) (phase1G_continuous G₀ hG i) B
    (fun x _ => phase1G_norm_le G₀ B hB i x) K j h4 (8 ^ i * c₀) hcK hε0 hε1 hM1 hM hΛ' η δ
    T₁ T₃ L₁ L₃ hT10 hT1K hL1 hT30 hT3K hL3
  unfold phase1Edge
  rw [hlen]
  exact this

/-- **Level `i` piece `S₄`, all side conditions discharged.** -/
theorem phase1_level_four_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (i : ℕ) (hi : i < m) (hiR : i ≤ R) :
    ∃ K : ℕ, 2 ^ (R - i) * s = K + 1 ∧ 4 ≤ K ∧
      ∀ (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (M : ℕ) (hM1 : 1 ≤ M)
        (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ)) (hΛ' : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4)
        (η δ : ℝ) (T : ℝ → ℕ → ℂ) (L : ℂ)
        (hT0 : ∀ l ≤ 2 * M,
          ‖T 0 l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l 0 (1 / 4) (3 / 4)‖ ≤ η)
        (hTK : ∀ l ≤ 2 * M,
          ‖T (K : ℝ) l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l (K : ℝ) (1 / 4) (3 / 4)‖ ≤ η)
        (hL : ‖L - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G G₀ i (x - 1 / 2) *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ),
        ‖((K : ℂ) ^ j)⁻¹ * phase1Four G₀ R s j c₀ i -
            (L + cubicEndpointsApprox K j M (8 ^ i * c₀) T)‖ ≤
          B * ε * (1 / 2) + η * cubicEndpointsWeight K j M (8 ^ i * c₀) + δ := by
  obtain ⟨K, hlen, h4, hcK⟩ := phase1_level_len_cond Λ c₀ R s hΛ hc m hmin i hi hiR
  refine ⟨K, hlen, h4, fun ε hε0 hε1 M hM1 hM hΛ' η δ T L hT0 hTK hL => ?_⟩
  have := phase1_four_error (fun y => phase1G G₀ i (y - 1 / 2))
    ((phase1G_continuous G₀ hG i).comp (continuous_id.sub continuous_const)) B
    (fun x _ => phase1G_norm_le G₀ B hB i _) K j h4 (8 ^ i * c₀) hcK hε0 hε1 hM1 hM hΛ' η δ
    T L hT0 hTK hL
  unfold phase1Four
  rw [hlen]
  exact this

theorem norm_unnormalize (Kc : ℝ) (hK : 0 < Kc) (j : ℕ) (X Y : ℂ) (e : ℝ)
    (h : ‖((Kc : ℂ) ^ j)⁻¹ * X - Y‖ ≤ e) : ‖X - (Kc : ℂ) ^ j * Y‖ ≤ Kc ^ j * e := by
  have hne : ((Kc : ℂ) ^ j) ≠ 0 := pow_ne_zero _ (by exact_mod_cast hK.ne')
  have : X - (Kc : ℂ) ^ j * Y = (Kc : ℂ) ^ j * (((Kc : ℂ) ^ j)⁻¹ * X - Y) := by
    field_simp
  rw [this, norm_mul]
  have hn : ‖(Kc : ℂ) ^ j‖ = Kc ^ j := by
    rw [norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hK]
  rw [hn]
  exact mul_le_mul_of_nonneg_left h (by positivity)

/-- **Phase 1 total error, from normalised level bounds.**  `Kc i` is the level-`i` sum length
parameter (`K_i`); the level bounds are the `K_i^{-j}`-normalised ones of
`phase1_level_edge_error` / `phase1_level_four_error`. -/
theorem phase1_total_normalized (G₀ : ℝ → ℂ) (R s j : ℕ) (c : ℝ) (hG : Continuous G₀) (r : ℕ)
    (hr : r ≤ R) (Kc : ℕ → ℝ) (hKc : ∀ i, 0 < Kc i) (Eh Fh : ℕ → ℂ) (e f : ℕ → ℝ)
    (hE : ∀ i < r, ‖((Kc (i + 1) : ℂ) ^ j)⁻¹ * phase1Edge G₀ R s j c (i + 1) - Eh i‖ ≤ e i)
    (hF : ∀ i < r, ‖((Kc i : ℂ) ^ j)⁻¹ * phase1Four G₀ R s j c i - Fh i‖ ≤ f i) :
    ‖phase1Main G₀ R s j c 0 - 2 ^ (r * j) * phase1Main G₀ R s j c r -
        ∑ i ∈ Finset.range r, 2 ^ (i * j) *
          (2 ^ j * ((Kc (i + 1) : ℂ) ^ j * Eh i) - (Kc i : ℂ) ^ j * Fh i)‖ ≤
      ∑ i ∈ Finset.range r, 2 ^ (i * j) * (2 ^ j * (Kc (i + 1) ^ j * e i) + Kc i ^ j * f i) := by
  refine phase1_total_error G₀ R s j c hG r hr
    (fun i => 2 ^ j * ((Kc (i + 1) : ℂ) ^ j * Eh i)) (fun i => (Kc i : ℂ) ^ j * Fh i)
    (fun i => 2 ^ j * (Kc (i + 1) ^ j * e i)) (fun i => Kc i ^ j * f i) ?_ ?_
  · intro i hi
    have h := norm_unnormalize (Kc (i + 1)) (hKc _) j _ _ _ (hE i hi)
    have e2 : (2 : ℂ) ^ j * phase1Edge G₀ R s j c (i + 1) - 2 ^ j * ((Kc (i + 1) : ℂ) ^ j * Eh i) =
        2 ^ j * (phase1Edge G₀ R s j c (i + 1) - (Kc (i + 1) : ℂ) ^ j * Eh i) := by ring
    show ‖(2 : ℂ) ^ j * phase1Edge G₀ R s j c (i + 1) - 2 ^ j * ((Kc (i + 1) : ℂ) ^ j * Eh i)‖ ≤ _
    rw [e2, norm_mul]
    have : ‖(2 : ℂ) ^ j‖ = 2 ^ j := by simp
    rw [this]
    exact mul_le_mul_of_nonneg_left h (by positivity)
  · intro i hi
    exact norm_unnormalize (Kc i) (hKc _) j _ _ _ (hF i hi)

end ThreeTen
end DirichletDivisor

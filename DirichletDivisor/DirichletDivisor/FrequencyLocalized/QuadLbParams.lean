module

public import DirichletDivisor.FrequencyLocalized.QuadLbBound
public import DirichletDivisor.FrequencyLocalized.RayMomentExists

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameters from the target accuracy for the explicit large-β lead
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit value of the large-β lead integral on `[0,K]`. -/
noncomputable def lbVal (N : ℕ) (α s β w g K : ℝ) (vG : ℂ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ)
    (rmf : ℝ → ℕ → ℂ) : ℂ :=
  valA N α s β w 0 (lbQ1 α s g K) ovf1 ovf2 rmf + 0 +
    valC N α s β w (lbQ2 α s g K) (lbQ3 α s β w g K) vG ovf1 ovf2 rmf + 0 +
    valE N α s β w (lbQ4 α s β w g K) K ovf1 ovf2 rmf

/-- The ray-moment constant of the whole partition. -/
noncomputable def lbCRho (N : ℕ) (α s β w g K B εo : ℝ) : ℝ :=
  (if 0 < lbQ1 α s g K then (cRho N B εo (-(α + s * lbQ1 α s g K)) (-s) (lbQ1 α s g K) 0 +
          cRho N B εo (2 * β * w - (α + s * lbQ1 α s g K)) (-s) (lbQ1 α s g K) 0) else 0) +
        (if lbQ2 α s g K < lbQ3 α s β w g K then
          (cRho N B εo (α + s * lbQ2 α s g K) s (lbQ2 α s g K) (lbQ3 α s β w g K) +
          cRho N B εo (2 * β * w - (α + s * lbQ3 α s β w g K)) (-s) (lbQ3 α s β w g K)
            (lbQ2 α s g K)) else 0) +
        (if lbQ4 α s β w g K < K then (cRho N B εo (α + s * lbQ4 α s β w g K) s (lbQ4 α s β w g K) K +
          cRho N B εo (α + s * lbQ4 α s β w g K - 2 * β * w) s (lbQ4 α s β w g K) K) else 0)

theorem lbCRho_nonneg (N : ℕ) (α s β w g K B εo : ℝ) (hg : 0 < g) (hs : 0 < s) (hβ : 0 < β)
    (hw : 0 ≤ w) (hK : 0 ≤ K) (hB : 0 ≤ B) (hεo : 0 ≤ εo) : 0 ≤ lbCRho N α s β w g K B εo := by
  obtain ⟨o01, o12, o23, o34, o4K, P1, -, P3, -, P5⟩ := lbQ_props α s β w g K (lbQ1 α s g K)
    (lbQ2 α s g K) (lbQ3 α s β w g K) (lbQ4 α s β w g K) hs hβ hw hg hK rfl rfl rfl rfl
  have hβw : 0 ≤ β * w := mul_nonneg hβ.le hw
  unfold lbCRho
  refine add_nonneg (add_nonneg ?_ ?_) ?_
  · split_ifs with h
    · have := P1 h
      exact add_nonneg (cRho_nonneg _ _ _ _ _ _ _ (by linarith) hB hεo)
        (cRho_nonneg _ _ _ _ _ _ _ (by nlinarith) hB hεo)
    · exact le_rfl
  · split_ifs with h
    · have := P3 h
      exact add_nonneg (cRho_nonneg _ _ _ _ _ _ _ (by linarith [this.1]) hB hεo)
        (cRho_nonneg _ _ _ _ _ _ _ (by linarith [this.2]) hB hεo)
    · exact le_rfl
  · split_ifs with h
    · have := P5 h
      exact add_nonneg (cRho_nonneg _ _ _ _ _ _ _ (by nlinarith) hB hεo)
        (cRho_nonneg _ _ _ _ _ _ _ (by linarith) hB hεo)
    · exact le_rfl


/-- Explicit number of dyadic sweep levels. -/
noncomputable def lbN0 (B σ nmax ε1 : ℝ) : ℕ := Nat.clog 2 (⌈|nmax| * |B| / (σ * ε1)⌉₊ + 1)

theorem lbN0_spec (B σ nmax ε1 : ℝ) (hB : 0 ≤ B) (hσ : 0 < σ) (hε : 0 < ε1) :
    ∀ N : ℕ, lbN0 B σ nmax ε1 ≤ N → ∀ n : ℝ, 0 ≤ n → n ≤ nmax → n * (B / (σ * 2 ^ N)) ≤ ε1 := by
  intro N hN n hn0 hn
  have hx : |nmax| * |B| / (σ * ε1) < (2 : ℝ) ^ lbN0 B σ nmax ε1 := by
    have h1 : (⌈|nmax| * |B| / (σ * ε1)⌉₊ + 1 : ℕ) ≤ 2 ^ lbN0 B σ nmax ε1 := Nat.le_pow_clog (by norm_num) _
    have h2 : |nmax| * |B| / (σ * ε1) ≤ ⌈|nmax| * |B| / (σ * ε1)⌉₊ := Nat.le_ceil _
    have h3 : ((⌈|nmax| * |B| / (σ * ε1)⌉₊ + 1 : ℕ) : ℝ) ≤ 2 ^ lbN0 B σ nmax ε1 := by exact_mod_cast h1
    push_cast at h3
    linarith
  have h2 : (2 : ℝ) ^ lbN0 B σ nmax ε1 ≤ 2 ^ N := pow_le_pow_right₀ (by norm_num) hN
  have hpos : 0 < σ * 2 ^ N := by positivity
  have hsc : |nmax| * |B| ≤ σ * ε1 * 2 ^ N := by
    have := (div_lt_iff₀ (by positivity : 0 < σ * ε1)).1 (hx.trans_le h2)
    linarith
  calc n * (B / (σ * 2 ^ N)) ≤ |nmax| * (|B| / (σ * 2 ^ N)) := by
        have h1 : n ≤ |nmax| := hn.trans (le_abs_self _)
        have h3 : B / (σ * 2 ^ N) ≤ |B| / (σ * 2 ^ N) :=
          div_le_div_of_nonneg_right (le_abs_self _) hpos.le
        exact mul_le_mul h1 h3 (div_nonneg hB hpos.le) (abs_nonneg _)
    _ ≤ ε1 := by
        rw [← mul_div_assoc, div_le_iff₀ hpos]
        linarith

/-- The explicit parameters `(N, g, w', εG, εo, ρ0)` of the large-β lead for target `δ`. -/
noncomputable def lbParE (α s β w K B δ : ℝ) : ℕ × ℝ × ℝ × ℝ × ℝ × ℝ :=
  let ε1 := δ / 60
  let g := δ * s * Real.sqrt β / (80 * B + 1)
  let w' := (60 * B * K + 1) / (δ * β)
  let σG := Real.sqrt (Real.pi / (2 * Real.pi * β))
  let εG := δ / (5 * (σG + 1))
  let N := lbN0 B s (2 * (1 + s * K / g)) ε1
  let εo := ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1))
  let C := lbCRho N α s β w g K B εo
  let ρ0 := ε1 / (C + 1)
  (N, g, w', εG, εo, ρ0)

/-- **Explicit large-β lead: parameters from the target accuracy.** -/
theorem lb_value_exists (c η : ℝ) (j : ℕ) (α s β w K B δ : ℝ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hK : 0 ≤ K) (hB0 : 0 ≤ B) (hδ : 0 < δ) :
    ∃ (N : ℕ) (g w' εG εo ρ0 : ℝ), (N, g, w', εG, εo, ρ0) = lbParE α s β w K B δ ∧
      0 < g ∧ 0 < w' ∧ 0 < εG ∧ 0 < εo ∧ 0 < ρ0 ∧
      ∀ (vG : ℂ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ),
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B) →
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B) →
      ‖(∫ y in lbQ2 α s g K..lbQ3 α s β w g K, airyPhaseTerm c (s ^ 2 / (4 * β))
        (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j y) - vG‖ ≤ εG →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
        ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo) →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
        ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
          ovf2 a' b' m‖ ≤ εo) →
      (∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) →
      (∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0) →
      ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) - lbVal N α s β w g K vG ovf1 ovf2 rmf‖ ≤ δ := by
  have hsq : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  set ε1 := δ / 60 with hε1d
  have hε1 : 0 < ε1 := by positivity
  set g := δ * s * Real.sqrt β / (80 * B + 1) with hgd
  have hg : 0 < g := by positivity
  set w' := (60 * B * K + 1) / (δ * β) with hw'd
  have hw' : 0 < w' := by positivity
  set σG := Real.sqrt (Real.pi / (2 * Real.pi * β)) with hσG
  have hσG0 : 0 ≤ σG := Real.sqrt_nonneg _
  set εG := δ / (5 * (σG + 1)) with hεGd
  have hεG : 0 < εG := by positivity
  have hN0 := lbN0_spec B s (2 * (1 + s * K / g)) ε1 hB0 hs hε1
  set N := lbN0 B s (2 * (1 + s * K / g)) ε1 with hNd
  set εo := ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)) with hεod
  have hS : 0 ≤ ∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k :=
    Finset.sum_nonneg (fun k _ => by positivity)
  have hεo : 0 < εo := by positivity
  set C := lbCRho N α s β w g K B εo with hC
  have hC0 : 0 ≤ C := lbCRho_nonneg N α s β w g K B εo hg hs hβ hw hK hB0 hεo.le
  set ρ0 := ε1 / (C + 1) with hρ0d
  have hρ0 : 0 < ρ0 := by positivity
  refine ⟨N, g, w', εG, εo, ρ0, rfl, hg, hw', hεG, hεo, hρ0, fun vG ovf1 ovf2 rmf ρf hB1 hB2 hvG hor1 hor2
    hrmf hρ => ?_⟩
  obtain ⟨o01, o12, o23, o34, o4K, P1, P2, P3, P4, P5⟩ := lbQ_props α s β w g K (lbQ1 α s g K)
    (lbQ2 α s g K) (lbQ3 α s β w g K) (lbQ4 α s β w g K) hs hβ hw hg hK rfl rfl rfl rfl
  have hρsum : ρ0 * C ≤ ε1 := by
    rw [hρ0d, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith
  have key := lb_value_bound c η j α s β w w' K B εG εo ε1 ρ0 N vG (lbQ1 α s g K) (lbQ2 α s g K)
    (lbQ3 α s β w g K) (lbQ4 α s β w g K) g ovf1 ovf2 rmf ρf hg hs hβ hw hw' hK hB0 hεG.le hεo.le hε1
    o01 o12 o23 o34 o4K P1 P2 P3 P4 P5 hB1 hB2 hvG hor1 hor2 hrmf hρ
    (fun m hm hmn => hN0 N le_rfl m hm hmn) le_rfl hρsum
  have t1 : 13 * ε1 ≤ δ / 4 := by rw [hε1d]; linarith
  have t3 : 12 * (B * K / (2 * β * w')) ≤ δ / 10 := by
    have h2 : 2 * β * w' = 2 * (60 * B * K + 1) / δ := by
      rw [hw'd]; field_simp
    rw [h2]
    have h3 : 12 * (B * K / (2 * (60 * B * K + 1) / δ)) = 6 * δ * (B * K) / (60 * B * K + 1) := by
      field_simp; ring
    rw [h3, div_le_div_iff₀ (by positivity) (by norm_num : (0 : ℝ) < 10)]
    nlinarith [mul_nonneg hB0 hK, mul_nonneg (mul_nonneg hB0 hK) hδ.le]
  have t4 : 2 * (B * (2 * g / s) * (4 / Real.sqrt β)) ≤ δ / 5 := by
    have : 2 * (B * (2 * g / s) * (4 / Real.sqrt β)) = 16 * B * (δ / (80 * B + 1)) := by
      rw [hgd]; field_simp; ring
    rw [this]
    have h80 : 0 < 80 * B + 1 := by positivity
    rw [mul_div_assoc', div_le_div_iff₀ h80 (by norm_num : (0 : ℝ) < 5)]
    nlinarith [mul_nonneg hB0 hδ.le]
  have t5 : σG * εG ≤ δ / 5 := by
    rw [hεGd, mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num : (0 : ℝ) < 5)]
    nlinarith [mul_nonneg hσG0 hδ.le]
  unfold lbVal
  linarith


/-- **Explicit large-β lead, ray moments discharged.** -/
theorem lb_value_final (c η : ℝ) (j : ℕ) (α s β w K B δ : ℝ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hK : 0 ≤ K) (hB0 : 0 ≤ B) (hδ : 0 < δ) :
    ∃ (N : ℕ) (g w' εG εo ρ0 : ℝ), (N, g, w', εG, εo, ρ0) = lbParE α s β w K B δ ∧
      0 < g ∧ 0 < w' ∧ 0 < εG ∧ 0 < εo ∧ 0 < ρ0 ∧
      ∀ (vG : ℂ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ),
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B) →
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B) →
      ‖(∫ y in lbQ2 α s g K..lbQ3 α s β w g K, airyPhaseTerm c (s ^ 2 / (4 * β))
        (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j y) - vG‖ ≤ εG →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
        ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo) →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
        ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
          ovf2 a' b' m‖ ≤ εo) →
      ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) -
        lbVal N α s β w g K vG ovf1 ovf2 (rmfC β ρ0)‖ ≤ δ := by
  obtain ⟨N, g, w', εG, εo, ρ0, hE, hg, hw', hεG, hεo, hρ0, H⟩ := lb_value_exists c η j α s β w K B δ hs hβ hw hK hB0 hδ
  refine ⟨N, g, w', εG, εo, ρ0, hE, hg, hw', hεG, hεo, hρ0, fun vG ovf1 ovf2 hB1 hB2 hvG hor1 hor2 => ?_⟩
  exact H vG ovf1 ovf2 (rmfC β ρ0) (fun _ _ => ρ0) hB1 hB2 hvG hor1 hor2
    (fun m0 hm0 k => rmfC_spec β ρ0 m0 k hm0 hρ0) (fun _ _ _ => ⟨hρ0.le, le_rfl⟩)

end ThreeTen
end DirichletDivisor

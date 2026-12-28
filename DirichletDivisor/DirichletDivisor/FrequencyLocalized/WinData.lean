import DirichletDivisor.FrequencyLocalized.LinCoefSize
import DirichletDivisor.FrequencyLocalized.CoefWinNom
import DirichletDivisor.FrequencyLocalized.SchedLeafOK
import DirichletDivisor.FrequencyLocalized.MomLeaf
import DirichletDivisor.FrequencyLocalized.QuadBandSize
import DirichletDivisor.FrequencyLocalized.MordellLeafSum
import DirichletDivisor.FrequencyLocalized.QuadKLevelAuto

/-!
# Window data: discharging the `kwinErrAll_full` hypotheses from sizes and heights
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The three `MomSize` facts for a quadratic coefficient `y` of bounded height. -/
theorem momSize_triple {p h t : ℕ} {y a η xa xb : ℝ} (hy : RatH h y) (hh : h ≤ p)
    (ha : |a| ≤ 2 ^ p) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p)
    (hη : 0 < η) (hη1 : η ≤ 1) (hinv : 1 / η ≤ 2 ^ t) (ht : t ≤ p) :
    (y < 0 → MomSize p a (-y) xa xb) ∧ (0 < y → MomSize p (-a) y xa xb) ∧
    (¬ y < 0 → ¬ 0 < y → MomSize p a (-(-η)) xa xb) := by
  refine ⟨fun hn => momSize_neg hy hn hh ha hxa hxb, fun hp => momSize_pos hy hp hh (by rwa [abs_neg]) hxa hxb,
    fun _ _ => momSize_eta hη hη1 hinv ht ha hxa hxb⟩

theorem abs_add3_le {A : ℝ} (x y : ℝ) (n : ℕ) (hx : |x| ≤ 2 ^ n) (hy : |y| ≤ 2 ^ n) (hA : (2 : ℝ) ^ n * 2 ≤ 2 ^ (n + 1)) :
    |x + y| ≤ 2 ^ (n + 1) := by
  have := abs_add_le x y
  linarith

theorem bdLam_norm (τ : ℝ) (b i : ℕ) (hτ : 0 < τ) : ‖bdLam τ b i‖ = 2 / Real.sqrt (2 * τ) := by
  unfold bdLam
  rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul, norm_div]
  have : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by linarith)
  rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos this]
  norm_num

theorem bdLam_bits (τ : ℝ) (γ : ℂ) (b i : ℕ) (cg : ℕ) (hτ : 0 < τ) (hτ1 : 2 * τ ≤ 1)
    (hg : ‖γ‖ ≤ 2 ^ cg) :
    ‖γ * bdLam τ b i‖ ≤ 2 ^ (cg + 4 + ⌈lgu (2 * τ)⌉₊) := by
  rw [norm_mul, bdLam_norm τ b i hτ]
  have hs := T4 (2 * τ) (by linarith) hτ1
  have hsq := Real.sqrt_pos.2 (show (0 : ℝ) < 2 * τ by linarith)
  have h2 : 2 / Real.sqrt (2 * τ) ≤ 2 ^ (4 + ⌈lgu (2 * τ)⌉₊) :=
    (div_le_div_of_nonneg_right (by norm_num) hsq.le).trans hs
  calc ‖γ‖ * (2 / Real.sqrt (2 * τ)) ≤ 2 ^ cg * 2 ^ (4 + ⌈lgu (2 * τ)⌉₊) :=
        mul_le_mul hg h2 (by positivity) (by positivity)
    _ = _ := by rw [← pow_add]; congr 1; omega

/-- Uniform nominal width: one `w` works for every start `u` and for both signs of `β`. -/
theorem coefWin_nom2 (σ β δ : ℝ) (q : ℕ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hβ : |β| ≤ 2 ^ q)
    (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    ∃ w : ℝ, ∀ u : ℝ, |u| ≤ 1 / 2 →
      CoefWin σ u β w δ (q + 7 + ⌈lgu σ⌉₊) ∧ CoefWin σ u (-β) w δ (q + 7 + ⌈lgu σ⌉₊) := by
  have ha : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  by_cases hb0 : β = 0
  · refine ⟨1, fun u hu => ?_⟩
    have h1 : (1 : ℝ) ≤ 2 ^ (q + 7 + ⌈lgu σ⌉₊) := one_le_pow₀ (by norm_num)
    have hc : EdgeCellL σ u (|β| * 1) := by
      rw [hb0]; simp; exact edgeCellL_nom σ u 0 hσ hu le_rfl (by linarith)
    refine ⟨⟨hσ, hσ1, one_pos, hu, hc, ?_, hδ, hδ1, by simpa using h1⟩,
      ⟨hσ, hσ1, one_pos, hu, by unfold EdgeCell; rw [abs_neg]; exact hc, ?_, hδ, hδ1, by simpa using h1⟩⟩
    · rw [hb0]; simp
    · rw [hb0]; simp
  · set ℓ := min (edgeA σ / 4) (1 / 20) with hℓ
    have hℓ0 : 0 < ℓ := lt_min (by linarith) (by norm_num)
    have hbpos : 0 < |β| := abs_pos.2 hb0
    have hwinv : 1 / (ℓ / |β|) ≤ 2 ^ (q + 7 + ⌈lgu σ⌉₊) := by
      rw [one_div_div]
      have hs := T4 σ hσ hσ1
      have hsq := Real.sqrt_pos.2 hσ
      have h1 : 1 / ℓ ≤ 64 / Real.sqrt σ := by
        rw [div_le_div_iff₀ hℓ0 hsq, one_mul]
        have : ℓ * 64 ≥ Real.sqrt σ := by
          have hA : edgeA σ / 4 = Real.sqrt σ / 64 := by unfold edgeA; ring
          have h2 : ℓ = Real.sqrt σ / 64 ∨ ℓ = 1 / 20 := by
            rcases min_choice (edgeA σ / 4) (1 / 20) with h | h
            · left; rw [hℓ, h, hA]
            · right; rw [hℓ, h]
          have hs1 : Real.sqrt σ ≤ 1 := Real.sqrt_le_one.2 hσ1
          rcases h2 with h | h <;> rw [h] <;> nlinarith
        linarith
      have h2 : 64 / Real.sqrt σ ≤ 5 * (15 / Real.sqrt σ) := by
        rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right (by norm_num) hsq.le
      calc |β| / ℓ = |β| * (1 / ℓ) := by ring
        _ ≤ 2 ^ q * (5 * 2 ^ (4 + ⌈lgu σ⌉₊)) :=
            mul_le_mul hβ (h1.trans (h2.trans (by linarith))) (by positivity) (by positivity)
        _ ≤ 2 ^ (q + 7 + ⌈lgu σ⌉₊) := by
            have e : (2 : ℝ) ^ (q + 7 + ⌈lgu σ⌉₊) = 2 ^ q * (8 * 2 ^ (4 + ⌈lgu σ⌉₊)) := by
              rw [show q + 7 + ⌈lgu σ⌉₊ = q + (3 + (4 + ⌈lgu σ⌉₊)) by omega, pow_add, pow_add]; norm_num
            rw [e]
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2) (4 + ⌈lgu σ⌉₊)]
    refine ⟨ℓ / |β|, fun u hu => ?_⟩
    have hcell : EdgeCellL σ u (|β| * (ℓ / |β|)) := by
      rw [show |β| * (ℓ / |β|) = ℓ by field_simp]
      exact edgeCellL_nom σ u ℓ hσ hu hℓ0.le (min_le_left _ _)
    have hsm : |β| * (ℓ / |β|) ≤ 1 / 20 := by
      rw [show |β| * (ℓ / |β|) = ℓ by field_simp]; exact min_le_right _ _
    exact ⟨⟨hσ, hσ1, by positivity, hu, hcell, hsm, hδ, hδ1, hwinv⟩,
      ⟨hσ, hσ1, by positivity, hu, by unfold EdgeCell; rw [abs_neg]; exact hcell,
        by rw [abs_neg]; exact hsm, hδ, hδ1, hwinv⟩⟩

theorem alpha_form_le {pm : ℕ} {A bd : ℝ} (hA : |A| ≤ 2 ^ pm) (hbd : |bd| ≤ 2 ^ (4 * pm + 5)) :
    |A + bd| ≤ 2 ^ (6 * pm + 8) ∧ |A + -bd| ≤ 2 ^ (6 * pm + 8) := by
  have h1 : (2 : ℝ) ^ pm ≤ 2 ^ (4 * pm + 5) := pow_le_pow_right₀ (by norm_num) (by omega)
  have e : (2 : ℝ) ^ (6 * pm + 8) ≥ 2 * 2 ^ (4 * pm + 5) := by
    have : (2 : ℝ) ^ (6 * pm + 8) = 2 ^ (4 * pm + 5) * 2 ^ (2 * pm + 3) := by rw [← pow_add]; congr 1; omega
    rw [this]
    have : (2 : ℝ) ≤ 2 ^ (2 * pm + 3) := by
      calc (2 : ℝ) = 2 ^ 1 := by norm_num
        _ ≤ 2 ^ (2 * pm + 3) := pow_le_pow_right₀ (by norm_num) (by omega)
    nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2) (4 * pm + 5)]
  constructor
  · exact (abs_add_le _ _).trans (by linarith)
  · exact (abs_add_le _ _).trans (by rw [abs_neg]; linarith)

/-- Window start for `D`/`Z`-type forms: `|u0 + β xa| ≤ 2^(pm+1)`. -/
theorem start_plus_le {pm : ℕ} {u0 β x : ℝ} {b : ℕ} (hst : |(u0 + β * x) - b| ≤ 1 / 2) (hb : b ≤ 2 ^ pm) :
    |u0 + β * x| ≤ 2 ^ (pm + 1) := by
  have hb' : (b : ℝ) ≤ 2 ^ pm := by exact_mod_cast hb
  have h1 : (1 : ℝ) ≤ 2 ^ pm := one_le_pow₀ (by norm_num)
  have := abs_le.1 hst
  rw [abs_le, pow_succ]; constructor <;> nlinarith [(Nat.cast_nonneg b : (0 : ℝ) ≤ b)]

/-- **Window data (plain variant).** All hypotheses of `kwinErrAll_full` follow from size and height
data on the window. Exponents: `p = 6 pm + 8`, `bb = pm`, `cl = cg + 4 + ⌈lgu 2τ⌉`,
`pw = pm + 7 + ⌈lgu 2τ⌉`. -/
theorem kwinErrAll_data (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (pm cg Nb : ℕ)
    (hτ0 : 0 < τ) (hτ1 : 2 * τ ≤ 1) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hη0 : 0 < η) (hη1 : η ≤ 1)
    (hτinv : 1 / τ ≤ 2 ^ pm) (hηinv : 1 / η ≤ 2 ^ pm) (hβ : |β| ≤ 2 ^ pm) (hb : b ≤ 2 ^ pm)
    (hstA : |(u0 + β * xa) - b| ≤ 1 / 2) (hstB : |(u0 + β * xb) - b| ≤ 1 / 2)
    (hxa : |xa| ≤ 2 ^ pm) (hxb : |xb| ≤ 2 ^ pm) (hg : ‖γ‖ ≤ 2 ^ cg)
    (hq2 : RatH pm q2) (hb2 : RatH pm b2) (hβr : RatH pm β) (hτr : RatH pm τ)
    (hq1b1 : |q1 + b1| ≤ 2 ^ pm)
    (hNb : 200000 * (lgu δ + lgu (2 * τ) + 1) ≤ (Nb : ℝ)) (hNp : Nb ≤ 2 ^ (3 * (6 * pm + 8) + 3)) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  have hσ : 0 < 2 * τ := by linarith
  obtain ⟨wn, hw⟩ := coefWin_nom2 (2 * τ) β δ pm hσ hτ1 hβ hδ0 hδ1
  have hNN : ∀ u : ℝ, mordellAllN (2 * τ) u δ ≤ Nb := by
    intro u
    have h1 : (mordellAllN (2 * τ) u δ : ℝ) ≤ mordellNmax (2 * τ) δ :=
      by exact_mod_cast mordellAllN_le_max (2 * τ) u δ hσ hδ0
    have h2 := mordellNmax_le_w (2 * τ) δ hσ hτ1 hδ0
    have : (mordellAllN (2 * τ) u δ : ℝ) ≤ Nb := by linarith
    exact_mod_cast this
  have hτne : τ ≠ 0 := hτ0.ne'
  have hpm : pm ≤ 6 * pm + 8 := by omega
  have hxa' : |xa| ≤ 2 ^ (6 * pm + 8) := hxa.trans (pow_le_pow_right₀ (by norm_num) hpm)
  have hxb' : |xb| ≤ 2 ^ (6 * pm + 8) := hxb.trans (pow_le_pow_right₀ (by norm_num) hpm)
  have hQ0 : RatH (6 * pm + 8) (q2 + b2) := (hq2.add hb2).mono (by omega)
  have hQd : RatH (6 * pm + 8) (q2 + (b2 + bdA2 τ β)) := by
    have := quadBd_total_ratH hq2 hb2 hβr hτr hτne false
    simp only [Bool.false_eq_true, if_false] at this
    exact this.mono (by omega)
  have hQdn : RatH (6 * pm + 8) (q2 + (b2 + -(bdA2 τ β))) := by
    have := quadBd_total_ratH hq2 hb2 hβr hτr hτne true
    simp only [if_true] at this
    exact this.mono (by omega)
  have hQr : RatH (6 * pm + 8) (q2 + (b2 + bdR2 τ β)) := hQd
  have hQrn : RatH (6 * pm + 8) (q2 + (b2 + -(bdR2 τ β))) := hQdn
  have hA0 : |q1 + b1| ≤ 2 ^ (6 * pm + 8) := hq1b1.trans (pow_le_pow_right₀ (by norm_num) hpm)
  have hβ' : |-β| ≤ 2 ^ pm := by rwa [abs_neg]
  have hstA' := start_plus_le hstA hb
  have hstB' := start_plus_le hstB hb
  have hbX : (b : ℝ) ≤ 2 ^ (pm + 1) := by
    have : (b : ℝ) ≤ 2 ^ pm := by exact_mod_cast hb
    exact this.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hxaX : |xa| ≤ 2 ^ (pm + 1) := hxa.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hxbX : |xb| ≤ 2 ^ (pm + 1) := hxb.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hbdA : ∀ i, i < b → |bdA1 τ β (u0 + β * xa) xa b i| ≤ 2 ^ (4 * pm + 5) := by
    intro i hi
    have := bdA1_abs_le τ β (u0 + β * xa) xa b i hτ0 hi pm pm (pm + 1) hτinv hβ hstA' hbX hxaX
    exact this.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hbdR : ∀ i, i < b → |bdR1 τ (-β) (u0 + β * xb) xb b i| ≤ 2 ^ (4 * pm + 5) := by
    intro i hi
    have := bdR1_abs_le τ (-β) (u0 + β * xb) xb b i hτ0 hi pm pm (pm + 1) hτinv hβ' hstB' hbX hxbX
    exact this.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have tripA : ∀ i, i < b → ∀ (a : ℝ) (y : ℝ), RatH (6 * pm + 8) y → |a| ≤ 2 ^ (6 * pm + 8) →
      (y < 0 → MomSize (6 * pm + 8) a (-y) xa xb) ∧ (0 < y → MomSize (6 * pm + 8) (-a) y xa xb) ∧
      (¬ y < 0 → ¬ 0 < y → MomSize (6 * pm + 8) a (-(-η)) xa xb) :=
    fun i _ a y hy ha => momSize_triple hy le_rfl ha hxa' hxb' hη0 hη1 hηinv hpm
  have hlam : ∀ i : ℕ, ‖γ * bdLam τ b i‖ ≤ 2 ^ (cg + 4 + ⌈lgu (2 * τ)⌉₊) :=
    fun i => bdLam_bits τ γ b i cg hτ0 hτ1 hg
  refine kwinErrAll_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b wn (6 * pm + 8)
    (pm + 7 + ⌈lgu (2 * τ)⌉₊) Nb cg (cg + 4 + ⌈lgu (2 * τ)⌉₊) pm
    (fun _ => (hw _ hstA).1) (fun _ => hNN _) (fun _ => hNp) (fun _ => hg) (fun _ => hb)
    (fun hq => momSize_neg hQ0 hq le_rfl hA0 hxa' hxb') (fun _ i _ => hlam i)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQd (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i) = (q1 + b1) + bdA1 τ β (u0 + β * xa) xa b i by ring]
      exact this.1)).1 h)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQd (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i) = (q1 + b1) + bdA1 τ β (u0 + β * xa) xa b i by ring]
      exact this.1)).2.1 h)
    (fun _ i hi h1 h2 => (tripA i (Finset.mem_range.1 hi) _ _ hQd (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i) = (q1 + b1) + bdA1 τ β (u0 + β * xa) xa b i by ring]
      exact this.1)).2.2 h1 h2)
    (fun _ => (hw _ hstB).2) (fun _ => hNN _) (fun _ => hNp) (fun _ => hg) (fun _ => hb)
    (fun hp => momSize_pos hQ0 hp le_rfl (by rwa [abs_neg]) hxa' hxb') (fun _ i _ => hlam i)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQr (by
      have := alpha_form_le (A := q1 + b1) (bd := bdR1 τ (-β) (u0 + β * xb) xb b i) hq1b1 (hbdR i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) = (q1 + b1) + bdR1 τ (-β) (u0 + β * xb) xb b i by ring]
      exact this.1)).1 h)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQr (by
      have := alpha_form_le (A := q1 + b1) (bd := bdR1 τ (-β) (u0 + β * xb) xb b i) hq1b1 (hbdR i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) = (q1 + b1) + bdR1 τ (-β) (u0 + β * xb) xb b i by ring]
      exact this.1)).2.1 h)
    (fun _ i hi h1 h2 => (tripA i (Finset.mem_range.1 hi) _ _ hQr (by
      have := alpha_form_le (A := q1 + b1) (bd := bdR1 τ (-β) (u0 + β * xb) xb b i) hq1b1 (hbdR i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) = (q1 + b1) + bdR1 τ (-β) (u0 + β * xb) xb b i by ring]
      exact this.1)).2.2 h1 h2)
    (fun _ => (hw _ hstA).1) (fun _ => hNN _) (fun _ => hNp) (fun _ => hg) (fun _ => hb)
    (fun _ => momSize_eta hη0 hη1 hηinv hpm hA0 hxa' hxb') (fun _ i _ => hlam i)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQd (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i) = (q1 + b1) + bdA1 τ β (u0 + β * xa) xa b i by ring]
      exact this.1)).1 h)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQd (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i) = (q1 + b1) + bdA1 τ β (u0 + β * xa) xa b i by ring]
      exact this.1)).2.1 h)
    (fun _ i hi h1 h2 => (tripA i (Finset.mem_range.1 hi) _ _ hQd (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i) = (q1 + b1) + bdA1 τ β (u0 + β * xa) xa b i by ring]
      exact this.1)).2.2 h1 h2)

/-- **Window data (conjugate variant).** All hypotheses of `kwinErrAllc_full` follow from size and height
data on the window. Exponents: `p = 6 pm + 8`, `bb = pm`, `cl = cg + 4 + ⌈lgu 2τ⌉`,
`pw = pm + 7 + ⌈lgu 2τ⌉`. -/
theorem kwinErrAllc_data (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (pm cg Nb : ℕ)
    (hτ0 : 0 < τ) (hτ1 : 2 * τ ≤ 1) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hη0 : 0 < η) (hη1 : η ≤ 1)
    (hτinv : 1 / τ ≤ 2 ^ pm) (hηinv : 1 / η ≤ 2 ^ pm) (hβ : |β| ≤ 2 ^ pm) (hb : b ≤ 2 ^ pm)
    (hstA : |(u0 + β * xa) - b| ≤ 1 / 2) (hstB : |(u0 + β * xb) - b| ≤ 1 / 2)
    (hxa : |xa| ≤ 2 ^ pm) (hxb : |xb| ≤ 2 ^ pm) (hg : ‖γ‖ ≤ 2 ^ cg)
    (hq2 : RatH pm q2) (hb2 : RatH pm b2) (hβr : RatH pm β) (hτr : RatH pm τ)
    (hq1b1 : |q1 + b1| ≤ 2 ^ pm)
    (hNb : 200000 * (lgu δ + lgu (2 * τ) + 1) ≤ (Nb : ℝ)) (hNp : Nb ≤ 2 ^ (3 * (6 * pm + 8) + 3)) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  have hσ : 0 < 2 * τ := by linarith
  obtain ⟨wn, hw⟩ := coefWin_nom2 (2 * τ) β δ pm hσ hτ1 hβ hδ0 hδ1
  have hNN : ∀ u : ℝ, mordellAllN (2 * τ) u δ ≤ Nb := by
    intro u
    have h1 : (mordellAllN (2 * τ) u δ : ℝ) ≤ mordellNmax (2 * τ) δ :=
      by exact_mod_cast mordellAllN_le_max (2 * τ) u δ hσ hδ0
    have h2 := mordellNmax_le_w (2 * τ) δ hσ hτ1 hδ0
    have : (mordellAllN (2 * τ) u δ : ℝ) ≤ Nb := by linarith
    exact_mod_cast this
  have hτne : τ ≠ 0 := hτ0.ne'
  have hpm : pm ≤ 6 * pm + 8 := by omega
  have hxa' : |xa| ≤ 2 ^ (6 * pm + 8) := hxa.trans (pow_le_pow_right₀ (by norm_num) hpm)
  have hxb' : |xb| ≤ 2 ^ (6 * pm + 8) := hxb.trans (pow_le_pow_right₀ (by norm_num) hpm)
  have hQ0 : RatH (6 * pm + 8) (q2 + b2) := (hq2.add hb2).mono (by omega)
  have hQd : RatH (6 * pm + 8) (q2 + (b2 + bdA2 τ β)) := by
    have := quadBd_total_ratH hq2 hb2 hβr hτr hτne false
    simp only [Bool.false_eq_true, if_false] at this
    exact this.mono (by omega)
  have hQdn : RatH (6 * pm + 8) (q2 + (b2 + -(bdA2 τ β))) := by
    have := quadBd_total_ratH hq2 hb2 hβr hτr hτne true
    simp only [if_true] at this
    exact this.mono (by omega)
  have hQr : RatH (6 * pm + 8) (q2 + (b2 + bdR2 τ β)) := hQd
  have hQrn : RatH (6 * pm + 8) (q2 + (b2 + -(bdR2 τ β))) := hQdn
  have hA0 : |q1 + b1| ≤ 2 ^ (6 * pm + 8) := hq1b1.trans (pow_le_pow_right₀ (by norm_num) hpm)
  have hβ' : |-β| ≤ 2 ^ pm := by rwa [abs_neg]
  have hstA' := start_plus_le hstA hb
  have hstB' := start_plus_le hstB hb
  have hbX : (b : ℝ) ≤ 2 ^ (pm + 1) := by
    have : (b : ℝ) ≤ 2 ^ pm := by exact_mod_cast hb
    exact this.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hxaX : |xa| ≤ 2 ^ (pm + 1) := hxa.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hxbX : |xb| ≤ 2 ^ (pm + 1) := hxb.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hbdA : ∀ i, i < b → |bdA1 τ β (u0 + β * xa) xa b i| ≤ 2 ^ (4 * pm + 5) := by
    intro i hi
    have := bdA1_abs_le τ β (u0 + β * xa) xa b i hτ0 hi pm pm (pm + 1) hτinv hβ hstA' hbX hxaX
    exact this.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hbdR : ∀ i, i < b → |bdR1 τ (-β) (u0 + β * xb) xb b i| ≤ 2 ^ (4 * pm + 5) := by
    intro i hi
    have := bdR1_abs_le τ (-β) (u0 + β * xb) xb b i hτ0 hi pm pm (pm + 1) hτinv hβ' hstB' hbX hxbX
    exact this.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have tripA : ∀ i, i < b → ∀ (a : ℝ) (y : ℝ), RatH (6 * pm + 8) y → |a| ≤ 2 ^ (6 * pm + 8) →
      (y < 0 → MomSize (6 * pm + 8) a (-y) xa xb) ∧ (0 < y → MomSize (6 * pm + 8) (-a) y xa xb) ∧
      (¬ y < 0 → ¬ 0 < y → MomSize (6 * pm + 8) a (-(-η)) xa xb) :=
    fun i _ a y hy ha => momSize_triple hy le_rfl ha hxa' hxb' hη0 hη1 hηinv hpm
  have hlam : ∀ i : ℕ, ‖γ * bdLam τ b i‖ ≤ 2 ^ (cg + 4 + ⌈lgu (2 * τ)⌉₊) :=
    fun i => bdLam_bits τ γ b i cg hτ0 hτ1 hg
  refine kwinErrAllc_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b wn (6 * pm + 8)
    (pm + 7 + ⌈lgu (2 * τ)⌉₊) Nb cg (cg + 4 + ⌈lgu (2 * τ)⌉₊) pm
    (fun _ => (hw _ hstA).1) (fun _ => hNN _) (fun _ => hNp) (fun _ => hg) (fun _ => hb)
    (fun hq => momSize_neg hQ0 hq le_rfl hA0 hxa' hxb') (fun _ i _ => hlam i)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQdn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) = (q1 + b1) + -(bdA1 τ β (u0 + β * xa) xa b i) by ring]
      exact this.2)).1 h)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQdn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) = (q1 + b1) + -(bdA1 τ β (u0 + β * xa) xa b i) by ring]
      exact this.2)).2.1 h)
    (fun _ i hi h1 h2 => (tripA i (Finset.mem_range.1 hi) _ _ hQdn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) = (q1 + b1) + -(bdA1 τ β (u0 + β * xa) xa b i) by ring]
      exact this.2)).2.2 h1 h2)
    (fun _ => (hw _ hstB).2) (fun _ => hNN _) (fun _ => hNp) (fun _ => hg) (fun _ => hb)
    (fun hp => momSize_pos hQ0 hp le_rfl (by rwa [abs_neg]) hxa' hxb') (fun _ i _ => hlam i)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQrn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdR1 τ (-β) (u0 + β * xb) xb b i) hq1b1 (hbdR i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) = (q1 + b1) + -(bdR1 τ (-β) (u0 + β * xb) xb b i) by ring]
      exact this.2)).1 h)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQrn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdR1 τ (-β) (u0 + β * xb) xb b i) hq1b1 (hbdR i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) = (q1 + b1) + -(bdR1 τ (-β) (u0 + β * xb) xb b i) by ring]
      exact this.2)).2.1 h)
    (fun _ i hi h1 h2 => (tripA i (Finset.mem_range.1 hi) _ _ hQrn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdR1 τ (-β) (u0 + β * xb) xb b i) hq1b1 (hbdR i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) = (q1 + b1) + -(bdR1 τ (-β) (u0 + β * xb) xb b i) by ring]
      exact this.2)).2.2 h1 h2)
    (fun _ => (hw _ hstA).1) (fun _ => hNN _) (fun _ => hNp) (fun _ => hg) (fun _ => hb)
    (fun _ => momSize_eta hη0 hη1 hηinv hpm hA0 hxa' hxb') (fun _ i _ => hlam i)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQdn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) = (q1 + b1) + -(bdA1 τ β (u0 + β * xa) xa b i) by ring]
      exact this.2)).1 h)
    (fun _ i hi h => (tripA i (Finset.mem_range.1 hi) _ _ hQdn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) = (q1 + b1) + -(bdA1 τ β (u0 + β * xa) xa b i) by ring]
      exact this.2)).2.1 h)
    (fun _ i hi h1 h2 => (tripA i (Finset.mem_range.1 hi) _ _ hQdn (by
      have := alpha_form_le (A := q1 + b1) (bd := bdA1 τ β (u0 + β * xa) xa b i) hq1b1 (hbdA i (Finset.mem_range.1 hi))
      rw [show q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) = (q1 + b1) + -(bdA1 τ β (u0 + β * xa) xa b i) by ring]
      exact this.2)).2.2 h1 h2)

theorem intB_zero (n : ℤ) : intB n 0 = 0 := by unfold intB; split_ifs <;> simp

theorem intU_start (n : ℤ) (u : ℝ) (h : |u - n| ≤ 1 / 2) : |(intU n u + 0 * 0) - (n.natAbs : ℝ)| ≤ 1 / 2 := by
  unfold intU
  split_ifs with hn
  · have : (n.natAbs : ℝ) = (n : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs]; exact abs_of_nonneg (by exact_mod_cast hn)
    rw [this]; simpa using h
  · have : (n.natAbs : ℝ) = -(n : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs]; exact abs_of_nonpos (by exact_mod_cast (not_le.1 hn).le)
    rw [this]
    have e : -u + 0 * 0 - -(n : ℝ) = (n : ℝ) - u := by ring
    rw [e]; simpa [abs_sub_comm] using h

/-- The `β = 0` leaf: `zeroErr` is monotone affine with coefficients `≤ 2^T`. -/
theorem zeroErr_data (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (pm cg Nb : ℕ)
    (hτ0 : 0 < τ) (hτ1 : 2 * τ ≤ 1) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hη0 : 0 < η) (hη1 : η ≤ 1)
    (hτinv : 1 / τ ≤ 2 ^ pm) (hηinv : 1 / η ≤ 2 ^ pm) (hb : (⌊u + 1 / 2⌋).natAbs ≤ 2 ^ pm)
    (hxa : |xa| ≤ 2 ^ pm) (hxb : |xb| ≤ 2 ^ pm) (hg : ‖γ‖ ≤ 2 ^ cg)
    (hq2 : RatH pm q2) (hb2 : RatH pm b2) (hτr : RatH pm τ)
    (hq1b1 : |q1 + b1| ≤ 2 ^ pm)
    (hNb : 200000 * (lgu δ + lgu (2 * τ) + 1) ≤ (Nb : ℝ)) (hNp : Nb ≤ 2 ^ (3 * (6 * pm + 8) + 3)) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ∧
      CMono (fun e eA => zeroErr cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb e eA δ η j R m) E EA := by
  have hfl : |u - (⌊u + 1 / 2⌋ : ℤ)| ≤ 1 / 2 := by
    have h1 := Int.floor_le (u + 1 / 2); have h2 := Int.lt_floor_add_one (u + 1 / 2)
    rw [abs_le]; constructor <;> linarith
  have hst := intU_start ⌊u + 1 / 2⌋ u hfl
  have hβr : RatH pm (intB ⌊u + 1 / 2⌋ 0) := by rw [intB_zero]; exact RatH.zero _
  have hβ : |intB ⌊u + 1 / 2⌋ 0| ≤ 2 ^ pm := by rw [intB_zero]; simp
  have hst' : |(intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * xa) - ((⌊u + 1 / 2⌋).natAbs : ℕ)| ≤ 1 / 2 := by
    rw [intB_zero]; simpa using hst
  have hst'' : |(intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * xb) - ((⌊u + 1 / 2⌋).natAbs : ℕ)| ≤ 1 / 2 := by
    rw [intB_zero]; simpa using hst
  cases cj
  · obtain ⟨E, EA, h1, h2, h3⟩ := kwinErrAll_data τ γ b0 b1 b2 (intU ⌊u + 1 / 2⌋ u) (intB ⌊u + 1 / 2⌋ 0) q0 q1 q2 c K xa xb δ η
      (zeroBnd τ u δ xa xb) j R m (⌊u + 1 / 2⌋).natAbs pm cg Nb hτ0 hτ1 hδ0 hδ1 hη0 hη1 hτinv hηinv hβ hb hst' hst'' hxa hxb hg hq2 hb2 hβr hτr hq1b1 hNb hNp
    exact ⟨E, EA, h1, h2, by simpa [zeroErr] using h3⟩
  · obtain ⟨E, EA, h1, h2, h3⟩ := kwinErrAllc_data τ γ b0 b1 b2 (intU ⌊u + 1 / 2⌋ u) (intB ⌊u + 1 / 2⌋ 0) q0 q1 q2 c K xa xb δ η
      (zeroBnd τ u δ xa xb) j R m (⌊u + 1 / 2⌋).natAbs pm cg Nb hτ0 hτ1 hδ0 hδ1 hη0 hη1 hτinv hηinv hβ hb hst' hst'' hxa hxb hg hq2 hb2 hβr hτr hq1b1 hNb hNp
    exact ⟨E, EA, h1, h2, by simpa [zeroErr] using h3⟩

/-- **Level leaf (data form).** Every window of a level is monotone affine with coefficients
`≤ 2^T` once the sizes/heights of the level data are polylog. -/
theorem lvLeafOK_data (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N pm cg Nb : ℕ)
    (hτ0 : 0 < τ) (hτ1 : 2 * τ ≤ 1) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hη0 : 0 < η) (hη1 : η ≤ 1)
    (hβ0 : 0 < β) (hxab : xa ≤ xb)
    (hℓ0 : ellK u β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u β n0 1) (hℓN1 : ellK u β n0 (N - 1) ≤ xb)
    (hτinv : 1 / τ ≤ 2 ^ pm) (hηinv : 1 / η ≤ 2 ^ pm) (hβ : β ≤ 2 ^ pm)
    (hbn : ∀ i ∈ Finset.range ((csOf τ).W * N), (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ 2 ^ pm)
    (hxa : |xa| ≤ 2 ^ pm) (hxb : |xb| ≤ 2 ^ pm) (hg : ‖γ‖ ≤ 2 ^ cg)
    (hq2 : RatH pm q2) (hb2 : RatH pm b2) (hβr : RatH pm β) (hτr : RatH pm τ)
    (hq1b1 : |q1 + b1| ≤ 2 ^ pm)
    (hNb : 200000 * (lgu δ + lgu (2 * τ) + 1) ≤ (Nb : ℝ)) (hNp : Nb ≤ 2 ^ (3 * (6 * pm + 8) + 3)) :
    LvLeafOK (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 N := by
  intro i hi
  have hσ : 0 < 2 * τ := by linarith
  have hW := rSub_level_hyps (csOf τ) hσ u β xa xb n0 N hβ0 hxab hℓ0 hℓ1 hℓN1
  have hm1 := rSub_mem (csOf τ) u β xa xb n0 i hxab
  have hm2 := rSub_mem (csOf τ) u β xa xb n0 (i + 1) hxab
  have hsa : |rSub (csOf τ) u β xa xb n0 i| ≤ 2 ^ pm := by
    rw [abs_le] at hxa hxb ⊢; constructor <;> linarith [hm1.1, hm1.2]
  have hsb : |rSub (csOf τ) u β xa xb n0 (i + 1)| ≤ 2 ^ pm := by
    rw [abs_le] at hxa hxb ⊢; constructor <;> linarith [hm2.1, hm2.2]
  have hbr := hW.2.2.1 i hi
  have hxle := (hW.1 i hi)
  have hstA := intU_branch _ u β _ (hbr _ le_rfl hxle)
  have hstB := intU_branch _ u β _ (hbr _ hxle le_rfl)
  have hβb : |intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β| ≤ 2 ^ pm := by
    unfold intB; split_ifs <;> simp [abs_of_pos hβ0, hβ]
  have hβi : RatH pm (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) := by
    unfold intB; split_ifs
    · exact hβr
    · exact hβr.neg
  unfold winTerm
  cases cj
  · obtain ⟨E, EA, h1, h2, h3⟩ := kwinErrAll_data τ γ b0 b1 b2 _ _ q0 q1 q2 c K _ _ δ η _ j R m _ pm cg Nb
      hτ0 hτ1 hδ0 hδ1 hη0 hη1 hτinv hηinv hβb (hbn i hi) hstA hstB hsa hsb hg hq2 hb2 hβi hτr hq1b1 hNb hNp
    exact ⟨E, EA, h1, h2, by simpa using h3⟩
  · obtain ⟨E, EA, h1, h2, h3⟩ := kwinErrAllc_data τ γ b0 b1 b2 _ _ q0 q1 q2 c K _ _ δ η _ j R m _ pm cg Nb
      hτ0 hτ1 hδ0 hδ1 hη0 hη1 hτinv hηinv hβb (hbn i hi) hstA hstB hsa hsb hg hq2 hb2 hβi hτr hq1b1 hNb hNp
    exact ⟨E, EA, h1, h2, by simpa using h3⟩

theorem nat_count_le {pm cw : ℕ} {W N : ℕ} (hW : W ≤ 2 ^ cw) (hN : (N : ℝ) ≤ 2 ^ pm) :
    W * N ≤ 2 ^ (cw + pm) := by
  have : (N : ℕ) ≤ 2 ^ pm := by exact_mod_cast hN
  rw [pow_add]; exact Nat.mul_le_mul hW this

/-- **Kernel-term leaf (data form).** -/
theorem ktLeafOK_data (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (pm cg Nb cw : ℕ)
    (hτ0 : 0 < τ) (hτ1 : 2 * τ ≤ 1) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hη0 : 0 < η) (hη1 : η ≤ 1)
    (hxab : xa ≤ xb) (hτinv : 1 / τ ≤ 2 ^ pm) (hηinv : 1 / η ≤ 2 ^ pm)
    (hW : (csOf τ).W ≤ 2 ^ cw)
    (hβ : |t.β| ≤ 2 ^ pm)
    (hsz : |t.u0| + 3 * |t.β| * (|xa| + |xb|) + 4 ≤ 2 ^ pm)
    (hxa : |xa| ≤ 2 ^ pm) (hxb : |xb| ≤ 2 ^ pm) (hg : ‖t.γ‖ ≤ 2 ^ cg)
    (hq2 : RatH pm q2) (hb2 : RatH pm t.b2) (hβr : RatH pm t.β) (hτr : RatH pm τ)
    (hq1b1 : |q1 + t.b1| ≤ 2 ^ pm)
    (hNb : 200000 * (lgu δ + lgu (2 * τ) + 1) ≤ (Nb : ℝ)) (hNp : Nb ≤ 2 ^ (3 * (6 * pm + 8) + 3)) :
    KtLeafOK (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) (cw + pm) τ t q0 q1 q2 c K xa xb δ η j R m := by
  have hc : ∀ (u β : ℝ), 0 < β → |u| + 3 * |β| * (|xa| + |xb|) + 4 ≤ 2 ^ pm →
      (csOf τ).W * NOf u β xa xb ≤ 2 ^ (cw + pm) ∧
      (∀ i ∈ Finset.range ((csOf τ).W * NOf u β xa xb),
        ((nOf u β xa) + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ 2 ^ pm) := by
    intro u β hβ0 hs
    have h1 := nOf_size u β xa xb hxab
    have hN : (NOf u β xa xb : ℝ) ≤ 2 ^ pm := by
      have := (Nat.cast_nonneg ((nOf u β xa).natAbs) : (0:ℝ) ≤ _); linarith
    refine ⟨nat_count_le hW hN, fun i hi => ?_⟩
    have hi' : i / (csOf τ).W < NOf u β xa xb := by
      have hWpos : 0 < (csOf τ).W := by
        by_contra h0; have : (csOf τ).W = 0 := by omega
        rw [this] at hi; simp at hi
      exact Nat.div_lt_of_lt_mul (Finset.mem_range.1 hi)
    have h2 : ((nOf u β xa) + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ (nOf u β xa).natAbs + NOf u β xa xb := by
      have := Int.natAbs_add_le (nOf u β xa) ((i / (csOf τ).W : ℕ) : ℤ)
      rw [Int.natAbs_natCast] at this; omega
    have h3 : (((nOf u β xa).natAbs + NOf u β xa xb : ℕ) : ℝ) ≤ 2 ^ pm := by push_cast; linarith
    have : (nOf u β xa).natAbs + NOf u β xa xb ≤ 2 ^ pm := by exact_mod_cast h3
    omega
  refine ⟨fun hb0 => ?_, fun hb0 => ?_, fun hb0 => ?_⟩
  · obtain ⟨hcn, hbn⟩ := hc t.u0 t.β hb0 hsz
    exact ⟨hcn, lvLeafOK_data t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb δ η j R m _ _ pm cg Nb
      hτ0 hτ1 hδ0 hδ1 hη0 hη1 hb0 hxab (nOf_ell0 _ _ xa xb hb0) (nOf_ell1 _ _ xa hb0) (NOf_ellN1 _ _ xa xb hb0 hxab)
      hτinv hηinv ((le_abs_self _).trans hβ) hbn hxa hxb hg hq2 hb2 hβr hτr hq1b1 hNb hNp⟩
  · have hb0' : 0 < -t.β := by linarith
    have hsz' : |-t.u0| + 3 * |-t.β| * (|xa| + |xb|) + 4 ≤ 2 ^ pm := by simpa [abs_neg] using hsz
    obtain ⟨hcn, hbn⟩ := hc (-t.u0) (-t.β) hb0' hsz'
    exact ⟨hcn, lvLeafOK_data t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K xa xb δ η j R m _ _ pm cg Nb
      hτ0 hτ1 hδ0 hδ1 hη0 hη1 hb0' hxab (nOf_ell0 _ _ xa xb hb0') (nOf_ell1 _ _ xa hb0') (NOf_ellN1 _ _ xa xb hb0' hxab)
      hτinv hηinv ((neg_le_abs _).trans hβ) hbn hxa hxb hg hq2 hb2 hβr.neg hτr hq1b1 hNb hNp⟩
  · have hfl : (⌊t.u0 + 1 / 2⌋).natAbs ≤ 2 ^ pm := by
      have h1 : (((⌊t.u0 + 1 / 2⌋).natAbs : ℕ) : ℝ) ≤ |t.u0| + 1 := by
        have := Int.floor_le (t.u0 + 1 / 2); have h2 := Int.lt_floor_add_one (t.u0 + 1 / 2)
        rw [Nat.cast_natAbs, Int.cast_abs]
        cases abs_cases t.u0 <;> cases abs_cases (⌊t.u0 + 1 / 2⌋ : ℝ) <;> linarith
      have h3 : (((⌊t.u0 + 1 / 2⌋).natAbs : ℕ) : ℝ) ≤ 2 ^ pm := by
        have : 0 ≤ 3 * |t.β| * (|xa| + |xb|) := by positivity
        linarith
      exact_mod_cast h3
    obtain ⟨E, EA, h1, h2, h3⟩ := zeroErr_data t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb δ η j R m pm cg Nb
      hτ0 hτ1 hδ0 hδ1 hη0 hη1 hτinv hηinv hfl hxa hxb hg hq2 hb2 hτr hq1b1 hNb hNp
    have hle : (2 : ℝ) ^ (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1) ≤ 2 ^ (cw + pm + (cg + (3 * (6 * pm + 8) + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + (pm + 7 + ⌈lgu (2 * τ)⌉₊) * Nb)
        + ((3 * (3 * (6 * pm + 8) + 3) + 2) * Nb + 1) + pm + ((cg + 4 + ⌈lgu (2 * τ)⌉₊) + (2 * (3 * (6 * pm + 8) + 3) + 3)) + 1)) :=
      pow_le_pow_right₀ (by norm_num) (by omega)
    exact ⟨E, EA, h1.trans hle, h2.trans hle, h3⟩

/-- Bit bound on the number of cuts. -/
theorem csW_le_bits (τ : ℝ) (hτ : 0 < τ) (hτ1 : 2 * τ ≤ 1) :
    (csOf τ).W ≤ 2 ^ (⌈lgu (2 * τ)⌉₊ + 6) := by
  have hσ : 0 < 2 * τ := by linarith
  have hW := cutsAt_W_le (2 * τ) hσ
  have hs := T4 (2 * τ) hσ hτ1
  have hq := Real.sqrt_pos.2 hσ
  set c0 := ⌈lgu (2 * τ)⌉₊
  have hmin : 0 < min (edgeA (2 * τ)) (1 / 20) := lt_min (by unfold edgeA; positivity) (by norm_num)
  have hx : 1 / (5 * min (edgeA (2 * τ)) (1 / 20)) ≤ 2 ^ (4 + c0) := by
    have h4 : (4 : ℝ) ≤ 2 ^ (4 + c0) := by
      calc (4 : ℝ) = 2 ^ 2 := by norm_num
        _ ≤ 2 ^ (4 + c0) := pow_le_pow_right₀ (by norm_num) (by omega)
    have h5 : 16 / (5 * Real.sqrt (2 * τ)) ≤ 2 ^ (4 + c0) := by
      refine le_trans ?_ hs
      rw [div_le_div_iff₀ (by positivity) hq]; nlinarith
    rcases min_choice (edgeA (2 * τ)) (1 / 20) with h | h
    · rw [h]; unfold edgeA
      have : 1 / (5 * (Real.sqrt (2 * τ) / 16)) = 16 / (5 * Real.sqrt (2 * τ)) := by field_simp
      rw [this]; exact h5
    · rw [h]; norm_num; linarith
  have hl : Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20))) ≤ ((4 * (4 + c0) : ℕ) : ℝ) := by
    rw [Real.logb_le_iff_le_rpow (by norm_num) (by positivity), Real.rpow_natCast]
    refine hx.trans ?_
    calc (2 : ℝ) ^ (4 + c0) ≤ (625 / 256) ^ (4 + c0) := pow_le_pow_left₀ (by norm_num) (by norm_num) _
      _ = (5 / 4) ^ (4 * (4 + c0)) := by rw [pow_mul]; norm_num
  have hc : ⌈Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))⌉₊ ≤ 4 * (4 + c0) :=
    Nat.ceil_le.2 hl
  have h2 : (csOf τ).W ≤ 8 * c0 + 46 := by unfold csOf; omega
  have h3 : 8 * c0 + 46 ≤ 2 ^ (c0 + 6) := by
    have : c0 + 1 ≤ 2 ^ c0 := Nat.lt_two_pow_self
    rw [pow_add]; omega
  exact h2.trans h3

theorem lvLeafOK_mono {T T' : ℕ} (hT : T ≤ T') {cj : Bool} {τ : ℝ} {γ : ℂ} {b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ}
    {j R m : ℕ} {n0 : ℤ} {N : ℕ} (h : LvLeafOK T cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 N) :
    LvLeafOK T' cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 N := by
  intro i hi
  obtain ⟨E, EA, h1, h2, h3⟩ := h i hi
  have hle : (2 : ℝ) ^ T ≤ 2 ^ T' := pow_le_pow_right₀ (by norm_num) hT
  exact ⟨E, EA, h1.trans hle, h2.trans hle, h3⟩

theorem ktLeafOK_mono {T T' cnt cnt' : ℕ} (hT : T ≤ T') (hc : cnt ≤ cnt') {τ : ℝ} {t : KTd}
    {q0 q1 q2 c K xa xb δ η : ℝ} {j R m : ℕ} (h : KtLeafOK T cnt τ t q0 q1 q2 c K xa xb δ η j R m) :
    KtLeafOK T' cnt' τ t q0 q1 q2 c K xa xb δ η j R m := by
  have hle : (2 : ℝ) ^ (cnt + T) ≤ 2 ^ (cnt' + T') := pow_le_pow_right₀ (by norm_num) (by omega)
  refine ⟨fun hb => ?_, fun hb => ?_, fun hb => ?_⟩
  · obtain ⟨a, b⟩ := h.1 hb
    exact ⟨a.trans (by exact_mod_cast pow_le_pow_right₀ (by norm_num : 1 ≤ 2) hc), lvLeafOK_mono hT b⟩
  · obtain ⟨a, b⟩ := h.2.1 hb
    exact ⟨a.trans (by exact_mod_cast pow_le_pow_right₀ (by norm_num : 1 ≤ 2) hc), lvLeafOK_mono hT b⟩
  · obtain ⟨E, EA, h1, h2, h3⟩ := h.2.2 hb
    exact ⟨E, EA, h1.trans hle, h2.trans hle, h3⟩

end ThreeTen
end DirichletDivisor

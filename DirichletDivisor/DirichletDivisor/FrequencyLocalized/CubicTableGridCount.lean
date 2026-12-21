module

public import DirichletDivisor.FrequencyLocalized.CubicTableGrid

@[expose] public section

set_option linter.style.whitespace false

/-!
# Existence of a nearby grid point and the grid count for the cubic table (WP C8)

For real cubic coefficients `β₁, β₂, β₃` with `|β_i| ≤ B_i` there are integers `m_i` with
`|m_i| ≤ ⌈B_i/w_i + 1/2⌉` (grid spacings `w₁ = s/N`, `w₂ = s/N²`, `w₃ = s/N³`) such that the
offsets `δ_i = β_i - m_i w_i` satisfy `|δ_i| ≤ w_i/2`.  Hence the table interpolation of
`polyExpSum` from the grid polynomial has error `≤ 2 N^{l+1} (1/2)^D`.  The number of grid
indices per coordinate is `2⌈B/w + 1/2⌉ + 1 ≤ 2B/w + 4`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem exists_grid_round (w B x : ℝ) (hw : 0 < w) (hx : |x| ≤ B) :
    ∃ m : ℤ, |m| ≤ ((⌈B / w + 1 / 2⌉₊ : ℕ) : ℤ) ∧ |x - (m : ℝ) * w| ≤ w / 2 := by
  refine ⟨round (x / w), ?_, ?_⟩
  · have h1 : |x / w - (round (x / w) : ℝ)| ≤ 1 / 2 := abs_sub_round (x / w)
    have h2 : |(round (x / w) : ℝ)| - |x / w| ≤ |(round (x / w) : ℝ) - x / w| :=
      abs_sub_abs_le_abs_sub _ _
    rw [abs_sub_comm] at h1
    have h3 : |x / w| ≤ B / w := by
      rw [abs_div, abs_of_pos hw]
      exact div_le_div_of_nonneg_right hx hw.le
    have h4 : B / w + 1 / 2 ≤ ((⌈B / w + 1 / 2⌉₊ : ℕ) : ℝ) := Nat.le_ceil _
    have h5 : |(round (x / w) : ℝ)| ≤ ((⌈B / w + 1 / 2⌉₊ : ℕ) : ℝ) := by linarith
    exact_mod_cast h5
  · have h1 : |x / w - (round (x / w) : ℝ)| ≤ 1 / 2 := abs_sub_round (x / w)
    have e : x - (round (x / w) : ℝ) * w = w * (x / w - (round (x / w) : ℝ)) := by
      field_simp
    rw [e, abs_mul, abs_of_pos hw]
    calc w * |x / w - (round (x / w) : ℝ)| ≤ w * (1 / 2) :=
          mul_le_mul_of_nonneg_left h1 hw.le
      _ = w / 2 := by ring

theorem grid_index_card_le (B w : ℝ) (hw : 0 < w) (hB : 0 ≤ B) :
    (2 * ((⌈B / w + 1 / 2⌉₊ : ℕ) : ℝ) + 1) ≤ 2 * (B / w) + 4 := by
  have h0 : 0 ≤ B / w + 1 / 2 := by positivity
  have h := Nat.ceil_lt_add_one h0
  linarith

theorem grid_index_finset_card (M : ℕ) :
    (Finset.Icc (-(M : ℤ)) (M : ℤ)).card = 2 * M + 1 := by
  rw [Int.card_Icc]
  omega

theorem mem_grid_index_of_abs_le (M : ℕ) (m : ℤ) (h : |m| ≤ (M : ℤ)) :
    m ∈ Finset.Icc (-(M : ℤ)) (M : ℤ) := by
  rw [Finset.mem_Icc]
  exact abs_le.mp h

theorem offset_scaled (s Np δ : ℝ) (hNp : 0 < Np) (h : |δ| ≤ s / Np / 2) :
    |δ| * Np ≤ s / 2 := by
  have h1 := mul_le_mul_of_nonneg_right h hNp.le
  calc |δ| * Np ≤ s / Np / 2 * Np := h1
    _ = s / 2 := by field_simp

theorem cubicOffsetPoly_add_sub (a b c β₁ β₂ β₃ : ℝ) :
    cubicOffsetPoly a b c + cubicOffsetPoly (β₁ - a) (β₂ - b) (β₃ - c) =
      cubicOffsetPoly β₁ β₂ β₃ := by
  unfold cubicOffsetPoly
  simp only [map_sub]
  ring

/-- **Table interpolation, existence form.**  Every cubic phase `β₁k+β₂k²+β₃k³` with
`|β_i| ≤ B_i` is within the grid-interpolation error of a grid polynomial whose indices lie in
the box `|m_i| ≤ ⌈B_i/w_i + 1/2⌉`. -/
theorem cubic_table_interp_exists (N l D : ℕ) (hN : 0 < N) (s B₁ B₂ B₃ β₁ β₂ β₃ : ℝ)
    (hs0 : 0 < s) (hs : 3 * Real.pi * s ≤ 1 / 2)
    (hβ₁ : |β₁| ≤ B₁) (hβ₂ : |β₂| ≤ B₂) (hβ₃ : |β₃| ≤ B₃) :
    ∃ m₁ m₂ m₃ : ℤ,
      |m₁| ≤ ((⌈B₁ / (s / (N : ℝ)) + 1 / 2⌉₊ : ℕ) : ℤ) ∧
      |m₂| ≤ ((⌈B₂ / (s / (N : ℝ) ^ 2) + 1 / 2⌉₊ : ℕ) : ℤ) ∧
      |m₃| ≤ ((⌈B₃ / (s / (N : ℝ) ^ 3) + 1 / 2⌉₊ : ℕ) : ℤ) ∧
      ‖polyExpSum N l (cubicOffsetPoly β₁ β₂ β₃) -
          polyInterpApprox N l D
            (cubicOffsetPoly ((m₁ : ℝ) * (s / (N : ℝ))) ((m₂ : ℝ) * (s / (N : ℝ) ^ 2))
              ((m₃ : ℝ) * (s / (N : ℝ) ^ 3)))
            (cubicOffsetPoly (β₁ - (m₁ : ℝ) * (s / (N : ℝ)))
              (β₂ - (m₂ : ℝ) * (s / (N : ℝ) ^ 2))
              (β₃ - (m₃ : ℝ) * (s / (N : ℝ) ^ 3)))‖ ≤
        2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
  have hNp : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hw1 : 0 < s / (N : ℝ) := div_pos hs0 hNp
  have hw2 : 0 < s / (N : ℝ) ^ 2 := div_pos hs0 (pow_pos hNp 2)
  have hw3 : 0 < s / (N : ℝ) ^ 3 := div_pos hs0 (pow_pos hNp 3)
  obtain ⟨m₁, hm₁, hd₁⟩ := exists_grid_round _ _ _ hw1 hβ₁
  obtain ⟨m₂, hm₂, hd₂⟩ := exists_grid_round _ _ _ hw2 hβ₂
  obtain ⟨m₃, hm₃, hd₃⟩ := exists_grid_round _ _ _ hw3 hβ₃
  refine ⟨m₁, m₂, m₃, hm₁, hm₂, hm₃, ?_⟩
  have h1 := offset_scaled s (N : ℝ) _ hNp hd₁
  have h2 := offset_scaled s ((N : ℝ) ^ 2) _ (pow_pos hNp 2) hd₂
  have h3 := offset_scaled s ((N : ℝ) ^ 3) _ (pow_pos hNp 3) hd₃
  have hg := polyExpSum_grid_interp_error N l D
    (cubicOffsetPoly ((m₁ : ℝ) * (s / (N : ℝ))) ((m₂ : ℝ) * (s / (N : ℝ) ^ 2))
      ((m₃ : ℝ) * (s / (N : ℝ) ^ 3)))
    s _ _ _ hs h1 h2 h3
  rw [cubicOffsetPoly_add_sub] at hg
  exact hg

end ThreeTen
end DirichletDivisor

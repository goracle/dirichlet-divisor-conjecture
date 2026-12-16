module
public import DirichletDivisor.QuadFull

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # The uniform panel partition (§4: `J = ⌈8 T log N⌉` equal panels of length `≤ ε/2`)

`unifPart ε J j = -1 + ε + j (2 - 2ε)/J` splits `[-1+ε, 1-ε]` into `J` equal panels.
With `ε = 1/(2 T L)` (`M = T L`) and `J ≥ 8 T L`, each panel has length `(2-2ε)/J ≤ ε/2`.
`quad_full_uniform` is `quad_full` for this partition with `J = ⌈8 (A+6) log N⌉`.
-/

noncomputable def unifPart (ε : ℝ) (J : ℕ) (j : ℕ) : ℝ :=
  -1 + ε + (j : ℝ) * ((2 - 2 * ε) / (J : ℝ))

theorem unifPart_zero (ε : ℝ) (J : ℕ) : unifPart ε J 0 = -1 + ε := by
  unfold unifPart
  simp

theorem unifPart_succ_sub (ε : ℝ) (J j : ℕ) :
    unifPart ε J (j + 1) - unifPart ε J j = (2 - 2 * ε) / (J : ℝ) := by
  unfold unifPart
  push_cast
  ring

theorem unifPart_J (ε : ℝ) (J : ℕ) (hJ : (J : ℝ) ≠ 0) : unifPart ε J J = 1 - ε := by
  unfold unifPart
  have h : (J : ℝ) * ((2 - 2 * ε) / (J : ℝ)) = 2 - 2 * ε := by
    first
      | (field_simp; done)
      | (field_simp; ring)
  linarith

theorem unifPart_strictMono (ε : ℝ) (J : ℕ) (hh0 : 0 < (2 - 2 * ε) / (J : ℝ)) :
    StrictMono (unifPart ε J) :=
  strictMono_nat_of_lt_succ fun j => by
    have := unifPart_succ_sub ε J j
    linarith

theorem unifPart_width (ε M : ℝ) (J : ℕ) (hε0 : 0 < ε) (hM : 0 < M)
    (hεM : ε * (2 * M) = 1) (hJ : 8 * M ≤ (J : ℝ)) (j : ℕ) :
    unifPart ε J (j + 1) - unifPart ε J j ≤ ε / 2 := by
  have hJpos : 0 < (J : ℝ) := by linarith
  rw [unifPart_succ_sub, div_le_iff₀ hJpos]
  nlinarith [mul_le_mul_of_nonneg_left hJ hε0.le, hεM]

/-- **`quad_full` on the uniform partition.** -/
theorem quad_full_uniform {D : ℕ} (R : PosRule D) (δ s : ℝ) (ξ : ℂ) (N A : ℝ)
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s)
    (hre : |ξ.re| ≤ ((A + 6) * Real.log N) ^ 2 / 2) (him : |ξ.im| ≤ 1)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hK : 8 * |1 / bumpMass| * (7 / 4 : ℝ) ^ s * Real.exp (2 * Real.pi) ≤ N)
    (hKcap : 2 * ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) / bumpMass ≤ N) :
    ‖FsC δ s ξ - ∑ j ∈ Finset.range ⌈8 * (A + 6) * Real.log N⌉₊, ∑ i,
          (((unifPart (1 / (2 * (A + 6) * Real.log N)) ⌈8 * (A + 6) * Real.log N⌉₊ (j + 1)
              - unifPart (1 / (2 * (A + 6) * Real.log N)) ⌈8 * (A + 6) * Real.log N⌉₊ j)
            * R.w i : ℝ) : ℂ)
          * fsInt (1 / bumpMass) δ s ξ
            (((unifPart (1 / (2 * (A + 6) * Real.log N)) ⌈8 * (A + 6) * Real.log N⌉₊ j
              + (unifPart (1 / (2 * (A + 6) * Real.log N)) ⌈8 * (A + 6) * Real.log N⌉₊ (j + 1)
                - unifPart (1 / (2 * (A + 6) * Real.log N)) ⌈8 * (A + 6) * Real.log N⌉₊ j)
              * R.x i : ℝ)) : ℂ)‖
      ≤ N ^ (-(A + 1)) := by
  have hL : 0 < Real.log N := by linarith
  have hT : 0 < A + 6 := by linarith
  have hM : 0 < (A + 6) * Real.log N := mul_pos hT hL
  have h2TL : 0 < 2 * (A + 6) * Real.log N := mul_pos (mul_pos two_pos hT) hL
  have hε0 : 0 < 1 / (2 * (A + 6) * Real.log N) := one_div_pos.2 h2TL
  have h2TL' : 1 < 2 * (A + 6) * Real.log N := by
    nlinarith [mul_nonneg hA hL.le]
  have hε1 : 1 / (2 * (A + 6) * Real.log N) < 1 := by
    rw [div_lt_one h2TL]
    exact h2TL'
  have hεM : 1 / (2 * (A + 6) * Real.log N) * (2 * ((A + 6) * Real.log N)) = 1 := by
    have hne : (A + 6) * Real.log N ≠ 0 := hM.ne'
    field_simp
  have hJ : 8 * ((A + 6) * Real.log N) ≤ ((⌈8 * (A + 6) * Real.log N⌉₊ : ℕ) : ℝ) := by
    have := Nat.le_ceil (8 * (A + 6) * Real.log N)
    linarith
  have hJpos : 0 < ((⌈8 * (A + 6) * Real.log N⌉₊ : ℕ) : ℝ) := by linarith
  have hh0 : 0 < (2 - 2 * (1 / (2 * (A + 6) * Real.log N)))
      / ((⌈8 * (A + 6) * Real.log N⌉₊ : ℕ) : ℝ) :=
    div_pos (by linarith) hJpos
  exact quad_full R δ s ξ N A hN hA hL1 hδ0 hδ1 hs hre him hD hK hKcap
    ⌈8 * (A + 6) * Real.log N⌉₊ (unifPart (1 / (2 * (A + 6) * Real.log N))
      ⌈8 * (A + 6) * Real.log N⌉₊)
    (unifPart_strictMono _ _ hh0)
    (unifPart_zero _ _)
    (unifPart_J _ _ hJpos.ne')
    (fun j _ => unifPart_width _ _ _ hε0 hM hεM hJ j)

end DirichletDivisor

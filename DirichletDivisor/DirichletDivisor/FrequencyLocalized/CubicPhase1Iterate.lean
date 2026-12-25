module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Recursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.7) iterated `r` times

Level `i` data: `G_i y = G₀ (y / 2^i)`, length `2^(R-i)·s`, cubic coefficient `8^i c`.
`phase1Main i = S₂` at level `i`; `phase1Edge i` is the `S₁ + S₃` pieces at level `i` and
`phase1Four i` is `S₄` at level `i-1`... precisely the recursion
`main i = 2^j (main (i+1) + edge (i+1)) - four i`, unrolled:
`main 0 = 2^(rj) main r + ∑_{i<r} 2^(ij) (2^j edge (i+1) - four i)`.
-/

namespace DirichletDivisor
namespace ThreeTen

variable (G₀ : ℝ → ℂ) (R s j : ℕ) (c : ℝ)

noncomputable def phase1G (i : ℕ) : ℝ → ℂ := fun y => G₀ (y / 2 ^ i)

noncomputable def phase1Main (i : ℕ) : ℂ :=
  cubicS (phase1G G₀ i) (2 ^ (R - i) * s) j (8 ^ i * c) (-1 / 4) (1 / 4)

noncomputable def phase1Edge (i : ℕ) : ℂ :=
  cubicS (phase1G G₀ i) (2 ^ (R - i) * s) j (8 ^ i * c) (-1 / 2) (-1 / 4) +
    cubicS (phase1G G₀ i) (2 ^ (R - i) * s) j (8 ^ i * c) (1 / 4) (1 / 2)

noncomputable def phase1Four (i : ℕ) : ℂ :=
  cubicS (fun y => phase1G G₀ i (y - 1 / 2)) (2 ^ (R - i) * s) j (8 ^ i * c) (1 / 4) (3 / 4)

theorem phase1_step (hG : Continuous G₀) (i : ℕ) (hi : i < R) :
    phase1Main G₀ R s j c i =
      2 ^ j * (phase1Main G₀ R s j c (i + 1) + phase1Edge G₀ R s j c (i + 1)) -
        phase1Four G₀ R s j c i := by
  have hcont : Continuous (phase1G G₀ i) :=
    hG.comp (continuous_id.div_const _)
  have h := cubic_phase1_recursion (2 ^ (R - i - 1) * s) j (8 ^ i * c) (phase1G G₀ i) hcont
  have e1 : 2 * (2 ^ (R - i - 1) * s) = 2 ^ (R - i) * s := by
    rw [← mul_assoc, ← pow_succ']; congr 2; omega
  have e2 : R - (i + 1) = R - i - 1 := by omega
  have eG : (fun y => phase1G G₀ i (y / 2)) = phase1G G₀ (i + 1) := by
    funext y; simp only [phase1G, pow_succ]; congr 1; field_simp
  have ec : 8 * (8 ^ i * c) = 8 ^ (i + 1) * c := by ring
  rw [e1, eG, ec] at h
  unfold phase1Main phase1Edge phase1Four
  rw [e2]
  rw [h]
  ring

theorem phase1_unroll (hG : Continuous G₀) (r : ℕ) (hr : r ≤ R) :
    phase1Main G₀ R s j c 0 =
      2 ^ (r * j) * phase1Main G₀ R s j c r +
        ∑ i ∈ Finset.range r, 2 ^ (i * j) *
          (2 ^ j * phase1Edge G₀ R s j c (i + 1) - phase1Four G₀ R s j c i) := by
  induction r with
  | zero => simp
  | succ r ih =>
    rw [ih (by omega), Finset.sum_range_succ, phase1_step G₀ R s j c hG r (by omega)]
    have : (2 : ℂ) ^ ((r + 1) * j) = 2 ^ (r * j) * 2 ^ j := by rw [← pow_add]; congr 1; ring
    rw [this]
    ring

end ThreeTen
end DirichletDivisor

module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Bridge
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Boundary

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1, boundary stop `N_m < Λ`

At the stop `main m = ∫_{-1/4}^{1/4} G_m(x) Q(n, j; x, c_m) dx` with `n = 2^(R-m)·s` terms, and `Q`
is a sum, so exactly
`main m = ∑_{k<n} k^j e(c_m k³) · ∫_{-1/4}^{1/4} G_m(x) e(k x) dx`.
Each integral is a boundary integral (`boundary_near_accuracy`); an `η`-accurate value for each gives
`main m` to within `n^{j+1} η`.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_main_expand (G₀ : ℝ → ℂ) (hG : Continuous G₀) (R s j : ℕ) (c : ℝ) (i : ℕ) :
    phase1Main G₀ R s j c i =
      ∑ k ∈ Finset.range (2 ^ (R - i) * s), ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) *
        ∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ i x * unitPhase ((k : ℝ) * x) := by
  have hc := phase1G_continuous G₀ hG i
  unfold phase1Main cubicS cubicQ
  have h : ∀ x : ℝ, phase1G G₀ i x * ∑ k ∈ Finset.range (2 ^ (R - i) * s),
        ((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + 8 ^ i * c * (k : ℝ) ^ 3) =
      ∑ k ∈ Finset.range (2 ^ (R - i) * s), (((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3)) *
        (phase1G G₀ i x * unitPhase ((k : ℝ) * x)) := by
    intro x
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [unitPhase_add, mul_comm x]
    ring
  simp_rw [h]
  rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl fun k _ => ?_
    rw [intervalIntegral.integral_const_mul]
  · intro k _
    exact (continuous_const.mul (hc.mul
      (unitPhase_continuous.comp (continuous_const.mul continuous_id)))).intervalIntegrable _ _

theorem phase1_main_boundary_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (R s j : ℕ) (c : ℝ) (i : ℕ)
    (η : ℝ) (V : ℕ → ℂ)
    (hV : ∀ k < 2 ^ (R - i) * s,
      ‖V k - ∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ i x * unitPhase ((k : ℝ) * x)‖ ≤ η) :
    ‖phase1Main G₀ R s j c i -
        ∑ k ∈ Finset.range (2 ^ (R - i) * s),
          ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) * V k‖ ≤
      ((2 ^ (R - i) * s : ℕ) : ℝ) ^ (j + 1) * η := by
  rw [phase1_main_expand G₀ hG R s j c i, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have hb : ∀ k ∈ Finset.range (2 ^ (R - i) * s),
      ‖((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) *
          (∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ i x * unitPhase ((k : ℝ) * x)) -
        ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) * V k‖ ≤
        ((2 ^ (R - i) * s : ℕ) : ℝ) ^ j * η := by
    intro k hk
    have hk' := Finset.mem_range.mp hk
    rw [← mul_sub, norm_mul, norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_natCast,
      norm_sub_rev]
    have hkn : (k : ℝ) ≤ ((2 ^ (R - i) * s : ℕ) : ℝ) := by exact_mod_cast hk'.le
    exact mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg _) hkn j) (hV k hk') (norm_nonneg _)
      (by positivity)
  calc _ ≤ ∑ k ∈ Finset.range (2 ^ (R - i) * s), ((2 ^ (R - i) * s : ℕ) : ℝ) ^ j * η :=
        Finset.sum_le_sum hb
    _ = _ := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

/-- The level factor of `G₀ y = F(s'+1; a, b; α₀ y)` is `F(…; (α₀/2^i) x)`. -/
theorem phase1G_quadSumF (n' : ℕ) (a b α₀ : ℝ) (i : ℕ) (x : ℝ) :
    phase1G (fun y => quadSumF n' a b (α₀ * y)) i x = quadSumF n' a b ((α₀ / 2 ^ i) * x) := by
  unfold phase1G
  congr 1
  ring

/-- **Boundary stop with the real evaluator.**  For `G₀ y = F(s'+1; a, b; α₀ y)` and every `η > 0`
there are Lemma 5.3 near-evaluator parameters for each frequency `k`, such that `main i` is within
`n^{j+1} η` of `∑_k k^j e(8^i c k³) · (1/α_i) ∑ nearEval …`. -/
theorem phase1_main_boundary_nearEval (s' : ℕ) (hs1 : 1 ≤ s') (a b α₀ : ℝ) (hα : 0 < α₀)
    (R s j : ℕ) (c : ℝ) (i : ℕ) (η : ℝ) (hη : 0 < η) :
    ∃ P : ℕ → ℕ × ℕ × ℕ × ℕ,
      ‖phase1Main (fun y => quadSumF (s' + 1) a b (α₀ * y)) R s j c i -
        ∑ k ∈ Finset.range (2 ^ (R - i) * s),
          ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) *
            ((1 / ((α₀ / 2 ^ i : ℝ) : ℂ)) * ∑ q ∈ Finset.range (P k).1,
              nearEval (P k).2.1 s' (P k).2.2.1 (P k).2.2.2 0 1 a b ((k : ℝ) / (α₀ / 2 ^ i))
                ((α₀ / 2 ^ i) * (-1 / 4) + ((q : ℝ) + 1 / 2) *
                  (((α₀ / 2 ^ i) * (1 / 4) - (α₀ / 2 ^ i) * (-1 / 4)) / (P k).1))
                ((α₀ / 2 ^ i) * (-1 / 4) + (q : ℝ) *
                  (((α₀ / 2 ^ i) * (1 / 4) - (α₀ / 2 ^ i) * (-1 / 4)) / (P k).1))
                ((α₀ / 2 ^ i) * (-1 / 4) + ((q : ℝ) + 1) *
                  (((α₀ / 2 ^ i) * (1 / 4) - (α₀ / 2 ^ i) * (-1 / 4)) / (P k).1))
                ((((s' : ℝ) - 1) / 2 : ℝ) : ℂ)
                ⌊(a + 2 * b - ((α₀ / 2 ^ i) * (-1 / 4) + ((q : ℝ) + 1) *
                  (((α₀ / 2 ^ i) * (1 / 4) - (α₀ / 2 ^ i) * (-1 / 4)) / (P k).1))) *
                    ((P k).2.1 : ℝ)⌋ ⌊b * ((P k).2.1 : ℝ) ^ 2⌋
                ⌊(a + 2 * b - ((α₀ / 2 ^ i) * (-1 / 4) + (q : ℝ) *
                  (((α₀ / 2 ^ i) * (1 / 4) - (α₀ / 2 ^ i) * (-1 / 4)) / (P k).1))) *
                    ((P k).2.1 : ℝ)⌋ ⌊b * ((P k).2.1 : ℝ) ^ 2⌋)‖ ≤
        ((2 ^ (R - i) * s : ℕ) : ℝ) ^ (j + 1) * η := by
  classical
  set α : ℝ := α₀ / 2 ^ i with hαdef
  have hαpos : 0 < α := by positivity
  have hex : ∀ k : ℕ, ∃ N K D e : ℕ, 0 < N ∧ 0 < K ∧ s' ≤ K ∧
      ‖(∫ x in (-1 / 4 : ℝ)..(1 / 4), quadSumF (s' + 1) a b (α * x) * unitPhase ((k : ℝ) * x)) -
        (1 / α : ℂ) * ∑ q ∈ Finset.range N, nearEval K s' D e 0 1 a b ((k : ℝ) / α)
          (α * (-1 / 4) + ((q : ℝ) + 1 / 2) * ((α * (1 / 4) - α * (-1 / 4)) / N))
          (α * (-1 / 4) + (q : ℝ) * ((α * (1 / 4) - α * (-1 / 4)) / N))
          (α * (-1 / 4) + ((q : ℝ) + 1) * ((α * (1 / 4) - α * (-1 / 4)) / N))
          ((((s' : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (α * (-1 / 4) + ((q : ℝ) + 1) * ((α * (1 / 4) - α * (-1 / 4)) / N))) *
            (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (α * (-1 / 4) + (q : ℝ) * ((α * (1 / 4) - α * (-1 / 4)) / N))) *
            (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
    intro k
    exact boundary_near_accuracy s' hs1 a b α (k : ℝ) (-1 / 4) (1 / 4) (α / 4) hαpos
      (by norm_num) (fun y hy => by
        rw [abs_le]; obtain ⟨h1, h2⟩ := hy; constructor <;> nlinarith) η hη
  choose N K D e hN hK hsK hbd using hex
  refine ⟨fun k => (N k, K k, D k, e k), ?_⟩
  have hG₀ : Continuous fun y : ℝ => quadSumF (s' + 1) a b (α₀ * y) :=
    (quadSumF_continuous (s' + 1) a b).comp (continuous_const.mul continuous_id)
  refine phase1_main_boundary_error _ hG₀ R s j c i η
    (fun k => (1 / α : ℂ) * ∑ q ∈ Finset.range (N k), nearEval (K k) s' (D k) (e k) 0 1 a b
      ((k : ℝ) / α) (α * (-1 / 4) + ((q : ℝ) + 1 / 2) * ((α * (1 / 4) - α * (-1 / 4)) / (N k)))
      (α * (-1 / 4) + (q : ℝ) * ((α * (1 / 4) - α * (-1 / 4)) / (N k)))
      (α * (-1 / 4) + ((q : ℝ) + 1) * ((α * (1 / 4) - α * (-1 / 4)) / (N k)))
      ((((s' : ℝ) - 1) / 2 : ℝ) : ℂ)
      ⌊(a + 2 * b - (α * (-1 / 4) + ((q : ℝ) + 1) * ((α * (1 / 4) - α * (-1 / 4)) / (N k)))) *
        ((K k : ℕ) : ℝ)⌋ ⌊b * ((K k : ℕ) : ℝ) ^ 2⌋
      ⌊(a + 2 * b - (α * (-1 / 4) + (q : ℝ) * ((α * (1 / 4) - α * (-1 / 4)) / (N k)))) *
        ((K k : ℕ) : ℝ)⌋ ⌊b * ((K k : ℕ) : ℝ) ^ 2⌋) ?_
  intro k _
  have h := hbd k
  have e1 : ∀ x : ℝ, phase1G (fun y => quadSumF (s' + 1) a b (α₀ * y)) i x =
      quadSumF (s' + 1) a b (α * x) := fun x => phase1G_quadSumF (s' + 1) a b α₀ i x
  simp only [e1]
  rw [norm_sub_rev]
  exact h

end ThreeTen
end DirichletDivisor

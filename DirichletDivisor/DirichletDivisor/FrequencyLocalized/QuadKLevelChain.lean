module

public import DirichletDivisor.FrequencyLocalized.QuadKWindowInt

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit window partition for a Mordell-kernel term over an interval (`β > 0`)

Breakpoints at the half-integer crossings of `u₀ + βx`, clamped to `[xa, xb]`, each branch piece
subdivided into 20 equal windows (so `|β|·length ≤ 1/20`).
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Crossing point of the half-integer `n + k - 1/2` (the left edge of branch `n + k`). -/
noncomputable def ellK (u0 β : ℝ) (n0 : ℤ) (k : ℕ) : ℝ := ((n0 : ℝ) + k - 1 / 2 - u0) / β

/-- Crossing points clamped to the interval. -/
noncomputable def pClamp (u0 β xa xb : ℝ) (n0 : ℤ) (k : ℕ) : ℝ :=
  max xa (min xb (ellK u0 β n0 k))

/-- The refined breakpoints: 20 equal windows per branch piece. -/
noncomputable def rSub (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) : ℝ :=
  pClamp u0 β xa xb n0 (m / 20) +
    ((m % 20 : ℕ) : ℝ) * (pClamp u0 β xa xb n0 (m / 20 + 1) - pClamp u0 β xa xb n0 (m / 20)) / 20

theorem ellK_succ (u0 β : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    ellK u0 β n0 (k + 1) = ellK u0 β n0 k + 1 / β := by
  unfold ellK
  push_cast
  field_simp
  ring

theorem ellK_mono (u0 β : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    ellK u0 β n0 k ≤ ellK u0 β n0 (k + 1) := by
  rw [ellK_succ u0 β n0 k hβ]
  have : 0 < 1 / β := by positivity
  linarith

theorem pClamp_mono (u0 β xa xb : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    pClamp u0 β xa xb n0 k ≤ pClamp u0 β xa xb n0 (k + 1) := by
  unfold pClamp
  exact max_le_max le_rfl (min_le_min le_rfl (ellK_mono u0 β n0 k hβ))

theorem pClamp_step (u0 β xa xb : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) (hxab : xa ≤ xb) :
    pClamp u0 β xa xb n0 (k + 1) - pClamp u0 β xa xb n0 k ≤ 1 / β := by
  have hs := ellK_succ u0 β n0 k hβ
  unfold pClamp
  set a := ellK u0 β n0 k
  set b := ellK u0 β n0 (k + 1)
  have hab : b = a + 1 / β := hs
  have hpos : 0 < 1 / β := by positivity
  simp only [max_def, min_def]
  split_ifs <;> linarith


theorem rSub_succ (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) :
    rSub u0 β xa xb n0 (m + 1) = rSub u0 β xa xb n0 m +
      (pClamp u0 β xa xb n0 (m / 20 + 1) - pClamp u0 β xa xb n0 (m / 20)) / 20 := by
  unfold rSub
  by_cases h : m % 20 = 19
  · have h1 : (m + 1) / 20 = m / 20 + 1 := by omega
    have h2 : (m + 1) % 20 = 0 := by omega
    rw [h1, h2, h]
    push_cast
    ring
  · have h1 : (m + 1) / 20 = m / 20 := by omega
    have h2 : (m + 1) % 20 = m % 20 + 1 := by omega
    rw [h1, h2]
    push_cast
    ring

theorem rSub_zero (u0 β xa xb : ℝ) (n0 : ℤ) (hℓ0 : ellK u0 β n0 0 ≤ xa) (hxab : xa ≤ xb) :
    rSub u0 β xa xb n0 0 = xa := by
  unfold rSub pClamp
  simp only [Nat.zero_div, Nat.zero_mod, Nat.cast_zero, zero_mul, zero_div, add_zero]
  exact max_eq_left (le_trans (min_le_right _ _) hℓ0)

theorem rSub_last (u0 β xa xb : ℝ) (n0 : ℤ) (N : ℕ) (hN : xb ≤ ellK u0 β n0 N) (hxab : xa ≤ xb) :
    rSub u0 β xa xb n0 (20 * N) = xb := by
  unfold rSub pClamp
  have h1 : 20 * N / 20 = N := by omega
  have h2 : 20 * N % 20 = 0 := by omega
  rw [h1, h2]
  simp only [Nat.cast_zero, zero_mul, zero_div, add_zero]
  rw [min_eq_left hN]
  exact max_eq_right hxab

theorem rSub_ge (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) :
    pClamp u0 β xa xb n0 (m / 20) ≤ rSub u0 β xa xb n0 m := by
  unfold rSub
  have h := pClamp_mono u0 β xa xb n0 (m / 20) hβ
  have : 0 ≤ ((m % 20 : ℕ) : ℝ) * (pClamp u0 β xa xb n0 (m / 20 + 1) -
      pClamp u0 β xa xb n0 (m / 20)) / 20 := by
    apply div_nonneg (mul_nonneg (Nat.cast_nonneg _) (by linarith)) (by norm_num)
  linarith

theorem rSub_le (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) :
    rSub u0 β xa xb n0 (m + 1) ≤ pClamp u0 β xa xb n0 (m / 20 + 1) := by
  unfold rSub
  by_cases h : m % 20 = 19
  · have h1 : (m + 1) / 20 = m / 20 + 1 := by omega
    have h2 : (m + 1) % 20 = 0 := by omega
    rw [h1, h2]
    simp
  · have h1 : (m + 1) / 20 = m / 20 := by omega
    have h2 : (m + 1) % 20 = m % 20 + 1 := by omega
    rw [h1, h2]
    have hd := pClamp_mono u0 β xa xb n0 (m / 20) hβ
    have hk : ((m % 20 + 1 : ℕ) : ℝ) ≤ 20 := by
      have : m % 20 + 1 ≤ 20 := by omega
      exact_mod_cast this
    have : ((m % 20 + 1 : ℕ) : ℝ) * (pClamp u0 β xa xb n0 (m / 20 + 1) -
        pClamp u0 β xa xb n0 (m / 20)) / 20 ≤ pClamp u0 β xa xb n0 (m / 20 + 1) -
        pClamp u0 β xa xb n0 (m / 20) := by
      rw [div_le_iff₀ (by norm_num)]
      nlinarith
    linarith


theorem ellK_le_of_le (u0 β : ℝ) (n0 : ℤ) (hβ : 0 < β) {k k' : ℕ} (h : k ≤ k') :
    ellK u0 β n0 k ≤ ellK u0 β n0 k' := by
  induction h with
  | refl => exact le_rfl
  | step _ ih => exact ih.trans (ellK_mono u0 β n0 _ hβ)

/-- Branch condition on one refined window. -/
theorem rSub_branch (u0 β xa xb : ℝ) (n0 : ℤ) (N m : ℕ) (hβ : 0 < β) (hxab : xa ≤ xb)
    (hℓ1 : xa ≤ ellK u0 β n0 1) (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hm : m < 20 * N) (x : ℝ)
    (hx1 : rSub u0 β xa xb n0 m ≤ x) (hx2 : x ≤ rSub u0 β xa xb n0 (m + 1)) :
    |u0 + β * x - ((n0 + ((m / 20 : ℕ) : ℤ) : ℤ) : ℝ)| ≤ 1 / 2 := by
  have hk : m / 20 < N := by omega
  have hkN : ellK u0 β n0 (m / 20) ≤ xb :=
    (ellK_le_of_le u0 β n0 hβ (by omega : m / 20 ≤ N - 1)).trans hℓN1
  have hpk : ellK u0 β n0 (m / 20) ≤ pClamp u0 β xa xb n0 (m / 20) := by
    unfold pClamp
    rw [min_eq_right hkN]
    exact le_max_right _ _
  have hl : ellK u0 β n0 (m / 20) ≤ x := hpk.trans ((rSub_ge u0 β xa xb n0 m hβ).trans hx1)
  have hpk1 : pClamp u0 β xa xb n0 (m / 20 + 1) ≤ ellK u0 β n0 (m / 20 + 1) :=
    max_le (hℓ1.trans (ellK_le_of_le u0 β n0 hβ (by omega : 1 ≤ m / 20 + 1))) (min_le_right _ _)
  have hr : x ≤ ellK u0 β n0 (m / 20 + 1) := hx2.trans ((rSub_le u0 β xa xb n0 m hβ).trans hpk1)
  unfold ellK at hl hr
  rw [div_le_iff₀ hβ] at hl
  rw [le_div_iff₀ hβ] at hr
  push_cast at hl hr
  rw [Int.cast_add, Int.cast_natCast, abs_le]
  constructor <;> nlinarith


theorem kterm_level_value (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) (B : ℕ → ℝ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u0 β n0 N)
    (hB : ∀ i ∈ range (20 * N), ∀ x : ℝ, rSub u0 β xa xb n0 i ≤ x → x ≤ rSub u0 β xa xb n0 (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (n0 + ((i / 20 : ℕ) : ℤ)) u0 +
          intB (n0 + ((i / 20 : ℕ) : ℤ)) β * rSub u0 β xa xb n0 i) -
          ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs : ℕ)) δ),
        mordellKCoeff τ ((intU (n0 + ((i / 20 : ℕ) : ℤ)) u0 +
          intB (n0 + ((i / 20 : ℕ) : ℤ)) β * rSub u0 β xa xb n0 i) -
          ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) δ k *
          ((x - rSub u0 β xa xb n0 i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      ∑ i ∈ range (20 * N), kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u0 β xa xb n0 i)
        (rSub u0 β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / 20 : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (20 * N), kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u0 β xa xb n0 i)
        (rSub u0 β xa xb n0 (i + 1)) ε εA δ η (B i) j R m (n0 + ((i / 20 : ℕ) : ℤ)).natAbs := by
  have h0 := rSub_zero u0 β xa xb n0 hℓ0 hxab
  have hN := rSub_last u0 β xa xb n0 N hℓN hxab
  have := kterm_chain_value_int τ γ b0 b1 b2 u0 β q0 q1 q2 c K ε εA δ η j R m
    (rSub u0 β xa xb n0) (20 * N) (fun i => n0 + ((i / 20 : ℕ) : ℤ)) B hτ hK hε hεA hδ hη
    (fun i _ => by
      rw [rSub_succ]
      have := pClamp_mono u0 β xa xb n0 (i / 20) hβ
      linarith)
    (fun i _ => by
      rw [rSub_succ, abs_of_pos hβ]
      have h1 := pClamp_step u0 β xa xb n0 (i / 20) hβ hxab
      have : β * (pClamp u0 β xa xb n0 (i / 20 + 1) - pClamp u0 β xa xb n0 (i / 20)) ≤ 1 := by
        calc _ ≤ β * (1 / β) := mul_le_mul_of_nonneg_left h1 hβ.le
          _ = 1 := by field_simp
      nlinarith)
    (fun i hi x hx1 hx2 => rSub_branch u0 β xa xb n0 N i hβ hxab hℓ1 hℓN1 (Finset.mem_range.1 hi) x
      hx1 hx2)
    hB
  rw [h0, hN] at this
  exact this

end ThreeTen
end DirichletDivisor

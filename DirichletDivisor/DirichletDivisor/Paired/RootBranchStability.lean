import DirichletDivisor.Sladkey.FloorMono
import DirichletDivisor.Paired.SplitDisplacement

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Displacement of the branch heights `v₄, v₅` (§4 of `4-15_root_pair_stability.md`)

For `t = splitCoord F n + ε` (`ε = 0` gives the `v₄` column, `ε = 1` the `v₅`
column) the recursion computes `⌊Z(t,n)⌋ = floorLinSqrt (K t) (t² - 4pn) (2p)`,
`Z(t,n) = (K t - √(t² - 4pn)) / (2p)`.  Writing `s_i = √(t_i² - 4 p n_i)`, the
exact identity

  `(s₀+s₁) · ((K t₁ - s₁) - (K t₀ - s₀))
      = (t₁ - t₀) · (K (s₀+s₁) - (t₁+t₀)) + 4p (n₁ - n₀)`

avoids differentiation altogether: it needs only `|K sᵢ - tᵢ| ≤ B sᵢ` and a
lower bound `σ ≤ sᵢ` at the two endpoints.  Integer hypotheses (for the root
node `p = a+1, K = 2a+1, D = 4a+2`, see `root_hKle`, `root_hKD`):

* `K ≤ 4p`, `8pD + 1 ≤ (K+4p)²`            (gives `|K s - t| ≤ 4p s`),
* `4 U + 1 ≤ n / D` with `U = splitCoord F n`  (gives `n ≤ 2D (t² - 4pn)`),
* `2 D σ² ≤ n₀`                              (gives `σ ≤ sᵢ`).

Conclusion: `|z₁ - z₀| < 2 T + (n₁ - n₀)/σ + 1` where `T ≥ |t₁ - t₀|`.
-/

theorem le_of_sq_le_sq_nn (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h : a ^ 2 ≤ b ^ 2) : a ≤ b := by
  by_contra hlt
  push Not at hlt
  nlinarith [mul_pos (sub_pos.mpr hlt) (by linarith : (0 : ℝ) < b + a)]

/-- Exact algebraic identity behind the displacement bound. -/
theorem Zdiff_identity (K p t0 t1 n0 n1 s0 s1 : ℝ)
    (e0 : s0 ^ 2 = t0 ^ 2 - 4 * p * n0) (e1 : s1 ^ 2 = t1 ^ 2 - 4 * p * n1) :
    (s0 + s1) * ((K * t1 - s1) - (K * t0 - s0)) =
      (t1 - t0) * (K * (s0 + s1) - (t1 + t0)) + 4 * p * (n1 - n0) := by
  linear_combination (-1 : ℝ) * e1 + e0

theorem g_diff_bound (K p t0 t1 n0 n1 s0 s1 B σ : ℝ)
    (hp : 0 < p) (hσ : 0 < σ) (hB : 0 ≤ B) (hs0 : σ ≤ s0) (hs1 : σ ≤ s1)
    (e0 : s0 ^ 2 = t0 ^ 2 - 4 * p * n0) (e1 : s1 ^ 2 = t1 ^ 2 - 4 * p * n1)
    (hn : n0 ≤ n1)
    (b0 : |K * s0 - t0| ≤ B * s0) (b1 : |K * s1 - t1| ≤ B * s1) :
    |(K * t1 - s1) - (K * t0 - s0)| ≤
      B * |t1 - t0| + 2 * p * ((n1 - n0) / σ) := by
  have hS : 0 < s0 + s1 := by linarith
  have iden := Zdiff_identity K p t0 t1 n0 n1 s0 s1 e0 e1
  have hW : |K * (s0 + s1) - (t1 + t0)| ≤ B * (s0 + s1) := by
    have h : K * (s0 + s1) - (t1 + t0) = (K * s0 - t0) + (K * s1 - t1) := by ring
    rw [h]
    calc |(K * s0 - t0) + (K * s1 - t1)| ≤ |K * s0 - t0| + |K * s1 - t1| :=
          abs_add_le _ _
      _ ≤ B * s0 + B * s1 := add_le_add b0 b1
      _ = B * (s0 + s1) := by ring
  have hΔ0 : 0 ≤ n1 - n0 := by linarith
  have hΔ : 0 ≤ 4 * p * (n1 - n0) := mul_nonneg (by linarith) hΔ0
  have key : (s0 + s1) * |(K * t1 - s1) - (K * t0 - s0)| ≤
      B * |t1 - t0| * (s0 + s1) + 4 * p * (n1 - n0) := by
    have h1 : |(s0 + s1) * ((K * t1 - s1) - (K * t0 - s0))| =
        (s0 + s1) * |(K * t1 - s1) - (K * t0 - s0)| := by
      rw [abs_mul, abs_of_pos hS]
    rw [← h1, iden]
    calc |(t1 - t0) * (K * (s0 + s1) - (t1 + t0)) + 4 * p * (n1 - n0)|
        ≤ |(t1 - t0) * (K * (s0 + s1) - (t1 + t0))| + |4 * p * (n1 - n0)| :=
          abs_add_le _ _
      _ = |t1 - t0| * |K * (s0 + s1) - (t1 + t0)| + 4 * p * (n1 - n0) := by
          rw [abs_mul, abs_of_nonneg hΔ]
      _ ≤ |t1 - t0| * (B * (s0 + s1)) + 4 * p * (n1 - n0) :=
          add_le_add (mul_le_mul_of_nonneg_left hW (abs_nonneg _)) le_rfl
      _ = B * |t1 - t0| * (s0 + s1) + 4 * p * (n1 - n0) := by ring
  by_contra hlt
  push Not at hlt
  have hσ0 : σ ≠ 0 := hσ.ne'
  have hY : σ * ((n1 - n0) / σ) = n1 - n0 := by field_simp
  have hX : 0 ≤ 2 * p * ((n1 - n0) / σ) :=
    mul_nonneg (by linarith) (div_nonneg hΔ0 hσ.le)
  have hm := mul_lt_mul_of_pos_left hlt hS
  have h2 : 2 * σ * (2 * p * ((n1 - n0) / σ)) = 4 * p * (n1 - n0) := by
    calc 2 * σ * (2 * p * ((n1 - n0) / σ)) = 4 * p * (σ * ((n1 - n0) / σ)) := by ring
      _ = 4 * p * (n1 - n0) := by rw [hY]
  have h3 : 2 * σ * (2 * p * ((n1 - n0) / σ)) ≤
      (s0 + s1) * (2 * p * ((n1 - n0) / σ)) :=
    mul_le_mul_of_nonneg_right (by linarith) hX
  have h4 : (s0 + s1) * (B * |t1 - t0| + 2 * p * ((n1 - n0) / σ)) =
      B * |t1 - t0| * (s0 + s1) + (s0 + s1) * (2 * p * ((n1 - n0) / σ)) := by ring
  linarith

theorem floor_diff_of_g (z0 z1 : ℤ) (g0 g1 d G : ℝ) (hd : 0 < d)
    (a0 : (z0 : ℝ) * d ≤ g0) (a1 : (z1 : ℝ) * d ≤ g1)
    (c0 : g0 < ((z0 : ℝ) + 1) * d) (c1 : g1 < ((z1 : ℝ) + 1) * d)
    (hG : |g1 - g0| ≤ G) :
    |(z1 : ℝ) - z0| < G / d + 1 := by
  obtain ⟨hg1, hg2⟩ := abs_le.mp hG
  have h1 : d * ((z1 : ℝ) - z0) < G + d := by nlinarith
  have h2 : d * ((z0 : ℝ) - z1) < G + d := by nlinarith
  have hGd : G / d + 1 = (G + d) / d := by rw [add_div, div_self hd.ne']
  have l1 : (z1 : ℝ) - z0 < (G + d) / d := (lt_div_iff₀ hd).mpr (by linarith)
  have l2 : (z0 : ℝ) - z1 < (G + d) / d := (lt_div_iff₀ hd).mpr (by linarith)
  rw [abs_lt, hGd]
  constructor <;> linarith

theorem endpoint_facts (K p D n : ℕ) (t : ℤ) (hp : 1 ≤ p) (hD : 1 ≤ D)
    (hKle : K ≤ 4 * p) (hKD : 8 * p * D + 1 ≤ (K + 4 * p) ^ 2)
    (hn : 1 ≤ n) (ht : 0 ≤ t)
    (hδ : (n : ℤ) ≤ 2 * D * (t ^ 2 - 4 * (p : ℤ) * n)) :
    0 < t ^ 2 - 4 * (p : ℤ) * n ∧
    0 < Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) ∧
    Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) ^ 2 =
      (t : ℝ) ^ 2 - 4 * (p : ℝ) * n ∧
    |(K : ℝ) * Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) - t| ≤
      4 * (p : ℝ) * Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) ∧
    (n : ℝ) ≤ 2 * (D : ℝ) * Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) ^ 2 := by
  have hpos : 0 < t ^ 2 - 4 * (p : ℤ) * n := by
    by_contra hcon
    push Not at hcon
    have h1 := mul_nonneg (by positivity : (0 : ℤ) ≤ 2 * D) (neg_nonneg.mpr hcon)
    have h2 : (1 : ℤ) ≤ n := by exact_mod_cast hn
    nlinarith
  have hposR : (0 : ℝ) < (t : ℝ) ^ 2 - 4 * (p : ℝ) * n := by exact_mod_cast hpos
  have hδR : (n : ℝ) ≤ 2 * (D : ℝ) * ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) := by
    exact_mod_cast hδ
  set s := Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * n) with hsdef
  have hs : 0 < s := Real.sqrt_pos.mpr hposR
  have hsq : s ^ 2 = (t : ℝ) ^ 2 - 4 * (p : ℝ) * n := Real.sq_sqrt hposR.le
  have hnD : (n : ℝ) ≤ 2 * (D : ℝ) * s ^ 2 := by rw [hsq]; exact hδR
  refine ⟨hpos, hs, hsq, ?_, hnD⟩
  have hKR : (K : ℝ) ≤ 4 * p := by exact_mod_cast hKle
  have hKD' : 8 * (p : ℝ) * D + 1 ≤ ((K : ℝ) + 4 * p) ^ 2 := by exact_mod_cast hKD
  have htR : (0 : ℝ) ≤ t := by exact_mod_cast ht
  have ht2 : (t : ℝ) ^ 2 ≤ (((K : ℝ) + 4 * p) * s) ^ 2 := by
    have e : (t : ℝ) ^ 2 = 4 * p * n + s ^ 2 := by linarith [hsq]
    have h4p : (0 : ℝ) ≤ 4 * p := by positivity
    have h1 : 4 * (p : ℝ) * n ≤ 4 * p * (2 * D * s ^ 2) :=
      mul_le_mul_of_nonneg_left hnD h4p
    have h2 : (8 * (p : ℝ) * D + 1) * s ^ 2 ≤ ((K : ℝ) + 4 * p) ^ 2 * s ^ 2 :=
      mul_le_mul_of_nonneg_right hKD' (by positivity)
    nlinarith [e, h1, h2]
  have hM : 0 ≤ ((K : ℝ) + 4 * p) * s := mul_nonneg (by positivity) hs.le
  have hup : (t : ℝ) ≤ ((K : ℝ) + 4 * p) * s := le_of_sq_le_sq_nn _ _ htR hM ht2
  have hlow : (K : ℝ) * s ≤ 4 * p * s := mul_le_mul_of_nonneg_right hKR hs.le
  rw [abs_le]
  constructor <;> nlinarith [hup, hlow, htR]

theorem split_delta (p D n U ε : ℕ) (hD : 1 ≤ D)
    (hU : U = Nat.sqrt (4 * p * n + n / D)) (hq : 4 * U + 1 ≤ n / D)
    (_hε : ε ≤ 1) :
    (n : ℤ) ≤ 2 * D * (((U + ε : ℕ) : ℤ) ^ 2 - 4 * (p : ℤ) * n) := by
  have hlt : 4 * p * n + n / D < (U + 1) ^ 2 := by
    rw [hU]
    exact Nat.lt_succ_sqrt' _
  have hmod : n < D * (n / D + 1) := Nat.lt_mul_div_succ n hD
  generalize n / D = q at hlt hmod hq
  have hlt' : 4 * (p : ℤ) * n + q < ((U : ℤ) + 1) ^ 2 := by exact_mod_cast hlt
  have hmod' : (n : ℤ) < D * ((q : ℤ) + 1) := by exact_mod_cast hmod
  have hq' : 4 * (U : ℤ) + 1 ≤ q := by exact_mod_cast hq
  have hε0 : (0 : ℤ) ≤ ε := by positivity
  have hU0 : (0 : ℤ) ≤ U := by positivity
  have hsq : (U : ℤ) ^ 2 ≤ ((U + ε : ℕ) : ℤ) ^ 2 := by
    push_cast
    nlinarith [mul_nonneg hU0 hε0, sq_nonneg (ε : ℤ)]
  have hδ : (q : ℤ) - 2 * U ≤ ((U + ε : ℕ) : ℤ) ^ 2 - 4 * (p : ℤ) * n := by
    nlinarith [hlt', hsq]
  have h2δ : (q : ℤ) + 1 ≤ 2 * (((U + ε : ℕ) : ℤ) ^ 2 - 4 * (p : ℤ) * n) := by
    linarith
  calc (n : ℤ) ≤ D * ((q : ℤ) + 1) := hmod'.le
    _ ≤ D * (2 * (((U + ε : ℕ) : ℤ) ^ 2 - 4 * (p : ℤ) * n)) :=
        mul_le_mul_of_nonneg_left h2δ (by positivity)
    _ = 2 * D * (((U + ε : ℕ) : ℤ) ^ 2 - 4 * (p : ℤ) * n) := by ring

/-- **Displacement of `⌊Z(t,n)⌋`.**  Integer-hypothesis form of (4.8). -/
theorem floorLinSqrt_displacement (K p D : ℕ) (hp : 1 ≤ p) (hD : 1 ≤ D)
    (hKle : K ≤ 4 * p) (hKD : 8 * p * D + 1 ≤ (K + 4 * p) ^ 2)
    (n0 n1 : ℕ) (hn01 : n0 ≤ n1) (hn0 : 1 ≤ n0) (t0 t1 : ℤ)
    (ht0 : 0 ≤ t0) (ht1 : 0 ≤ t1)
    (hδ0 : (n0 : ℤ) ≤ 2 * D * (t0 ^ 2 - 4 * (p : ℤ) * n0))
    (hδ1 : (n1 : ℤ) ≤ 2 * D * (t1 ^ 2 - 4 * (p : ℤ) * n1))
    (σ T : ℝ) (hσ : 0 < σ) (hσn : 2 * (D : ℝ) * σ ^ 2 ≤ n0)
    (hτ : |(t1 : ℝ) - t0| ≤ T) :
    |((floorLinSqrt ((K : ℤ) * t1) (t1 ^ 2 - 4 * (p : ℤ) * (n1 : ℤ))
        (2 * (p : ℤ)) : ℤ) : ℝ) -
      ((floorLinSqrt ((K : ℤ) * t0) (t0 ^ 2 - 4 * (p : ℤ) * (n0 : ℤ))
        (2 * (p : ℤ)) : ℤ) : ℝ)| <
      2 * T + ((n1 : ℝ) - n0) / σ + 1 := by
  obtain ⟨hpos0, hs0, hsq0, hb0, hn0'⟩ :=
    endpoint_facts K p D n0 t0 hp hD hKle hKD hn0 ht0 hδ0
  obtain ⟨hpos1, hs1, hsq1, hb1, hn1'⟩ :=
    endpoint_facts K p D n1 t1 hp hD hKle hKD (by omega) ht1 hδ1
  have sp1 := floorLinSqrt_spec ((K : ℤ) * t1) (t1 ^ 2 - 4 * (p : ℤ) * (n1 : ℤ))
    (2 * (p : ℤ)) hpos1.le (by omega)
  have sp0 := floorLinSqrt_spec ((K : ℤ) * t0) (t0 ^ 2 - 4 * (p : ℤ) * (n0 : ℤ))
    (2 * (p : ℤ)) hpos0.le (by omega)
  generalize floorLinSqrt ((K : ℤ) * t1) (t1 ^ 2 - 4 * (p : ℤ) * (n1 : ℤ))
    (2 * (p : ℤ)) = z1 at sp1 ⊢
  generalize floorLinSqrt ((K : ℤ) * t0) (t0 ^ 2 - 4 * (p : ℤ) * (n0 : ℤ))
    (2 * (p : ℤ)) = z0 at sp0 ⊢
  obtain ⟨a1, c1⟩ := sp1
  obtain ⟨a0, c0⟩ := sp0
  push_cast at a1 c1 a0 c0
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hn01R : (n0 : ℝ) ≤ n1 := by exact_mod_cast hn01
  set s0 := Real.sqrt ((t0 : ℝ) ^ 2 - 4 * (p : ℝ) * n0) with hs0def
  set s1 := Real.sqrt ((t1 : ℝ) ^ 2 - 4 * (p : ℝ) * n1) with hs1def
  have hσ0 : σ ≤ s0 := by
    apply le_of_sq_le_sq_nn _ _ hσ.le hs0.le
    have h1 : (2 * (D : ℝ)) * σ ^ 2 ≤ (2 * (D : ℝ)) * s0 ^ 2 := by
      linarith [hσn, hn0']
    have hDR : (0 : ℝ) < 2 * (D : ℝ) := by
      have : (1 : ℝ) ≤ D := by exact_mod_cast hD
      linarith
    exact le_of_mul_le_mul_left h1 hDR
  have hσ1 : σ ≤ s1 := by
    apply le_of_sq_le_sq_nn _ _ hσ.le hs1.le
    have h1 : (2 * (D : ℝ)) * σ ^ 2 ≤ (2 * (D : ℝ)) * s1 ^ 2 := by
      linarith [hσn, hn1', hn01R]
    have hDR : (0 : ℝ) < 2 * (D : ℝ) := by
      have : (1 : ℝ) ≤ D := by exact_mod_cast hD
      linarith
    exact le_of_mul_le_mul_left h1 hDR
  have hg := g_diff_bound (K : ℝ) (p : ℝ) (t0 : ℝ) (t1 : ℝ) (n0 : ℝ) (n1 : ℝ)
    s0 s1 (4 * (p : ℝ)) σ hpR hσ (by positivity) hσ0 hσ1 hsq0 hsq1 hn01R hb0 hb1
  have hd : (0 : ℝ) < 2 * (p : ℝ) := by linarith
  have hfl := floor_diff_of_g z0 z1 ((K : ℝ) * t0 - s0) ((K : ℝ) * t1 - s1)
    (2 * (p : ℝ))
    (4 * (p : ℝ) * |(t1 : ℝ) - t0| + 2 * (p : ℝ) * (((n1 : ℝ) - n0) / σ)) hd
    (by linarith) (by linarith) (by linarith) (by linarith) hg
  refine lt_of_lt_of_le hfl ?_
  have h4 : 4 * (p : ℝ) * |(t1 : ℝ) - t0| ≤ 4 * (p : ℝ) * T :=
    mul_le_mul_of_nonneg_left hτ (by positivity)
  have hdiv : (4 * (p : ℝ) * |(t1 : ℝ) - t0| + 2 * (p : ℝ) * (((n1 : ℝ) - n0) / σ)) /
      (2 * (p : ℝ)) ≤ 2 * T + ((n1 : ℝ) - n0) / σ := by
    rw [div_le_iff₀ hd]
    nlinarith [h4]
  linarith

/-- Integer form: if `2T + (n₁-n₀)/σ ≤ c` then the two floors differ by `≤ c`. -/
theorem int_abs_sub_le_of_real_lt (z0 z1 : ℤ) (c : ℕ)
    (h : |(z1 : ℝ) - z0| < (c : ℝ) + 1) : |z1 - z0| ≤ (c : ℤ) := by
  have h1 : ((|z1 - z0| : ℤ) : ℝ) < (c : ℝ) + 1 := by
    rw [Int.cast_abs]
    push_cast
    exact h
  have h2 : |z1 - z0| < (c : ℤ) + 1 := by exact_mod_cast h1
  exact Int.lt_add_one_iff.mp h2

theorem splitCoord_mono (F : Farey) {n0 n1 : ℕ} (h : n0 ≤ n1) :
    splitCoord F n0 ≤ splitCoord F n1 := by
  rw [splitCoord_eq, splitCoord_eq]
  exact Nat.sqrt_le_sqrt
    (Nat.add_le_add (Nat.mul_le_mul_left _ h) (Nat.div_le_div_right h))

/-- **(4.8) for a Farey node.**  `ε = 0` is the `v₄` column
(`t = u₄ + c₁ = splitCoord`), `ε = 1` the `v₅` column. -/
theorem splitCoord_floor_displacement (F : Farey) (n0 n1 ε : ℕ) (hε : ε ≤ 1)
    (hp : 1 ≤ F.p) (hKle : F.K ≤ 4 * F.p)
    (hKD : 8 * F.p * F.D + 1 ≤ (F.K + 4 * F.p) ^ 2)
    (hn0 : 1 ≤ n0) (hn01 : n0 ≤ n1)
    (hq0 : 4 * splitCoord F n0 + 1 ≤ n0 / F.D)
    (hq1 : 4 * splitCoord F n1 + 1 ≤ n1 / F.D)
    (σ T : ℝ) (hσ : 0 < σ) (hσn : 2 * (F.D : ℝ) * σ ^ 2 ≤ n0)
    (hT : ((splitCoord F n1 : ℕ) : ℝ) - ((splitCoord F n0 : ℕ) : ℝ) ≤ T) :
    |((floorLinSqrt ((F.K : ℤ) * ((splitCoord F n1 + ε : ℕ) : ℤ))
        (((splitCoord F n1 + ε : ℕ) : ℤ) ^ 2 - 4 * (F.p : ℤ) * (n1 : ℤ))
        (2 * (F.p : ℤ)) : ℤ) : ℝ) -
      ((floorLinSqrt ((F.K : ℤ) * ((splitCoord F n0 + ε : ℕ) : ℤ))
        (((splitCoord F n0 + ε : ℕ) : ℤ) ^ 2 - 4 * (F.p : ℤ) * (n0 : ℤ))
        (2 * (F.p : ℤ)) : ℤ) : ℝ)| <
      2 * T + ((n1 : ℝ) - n0) / σ + 1 := by
  have hD : 1 ≤ F.D := by
    rw [F.D_eq]
    have := F.K_pos
    omega
  have hmono : ((splitCoord F n0 : ℕ) : ℝ) ≤ ((splitCoord F n1 : ℕ) : ℝ) := by
    exact_mod_cast splitCoord_mono F hn01
  refine floorLinSqrt_displacement F.K F.p F.D hp hD hKle hKD n0 n1 hn01 hn0
    ((splitCoord F n0 + ε : ℕ) : ℤ) ((splitCoord F n1 + ε : ℕ) : ℤ)
    (by positivity) (by positivity)
    (split_delta F.p F.D n0 _ ε hD (splitCoord_eq F n0) hq0 hε)
    (split_delta F.p F.D n1 _ ε hD (splitCoord_eq F n1) hq1 hε)
    σ T hσ hσn ?_
  push_cast
  rw [abs_le]
  constructor <;> linarith

/-- Root node `p = a+1`, `K = 2a+1`, `D = 4a+2`: `K ≤ 4p`. -/
theorem root_hKle (a : ℕ) : 2 * a + 1 ≤ 4 * (a + 1) := by omega

/-- Root node: `8pD + 1 ≤ (K+4p)²`. -/
theorem root_hKD (a : ℕ) :
    8 * (a + 1) * (4 * a + 2) + 1 ≤ ((2 * a + 1) + 4 * (a + 1)) ^ 2 := by
  nlinarith [Nat.zero_le (a ^ 2)]

end Paired
end DirichletDivisor

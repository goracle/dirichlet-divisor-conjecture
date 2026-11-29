import DirichletDivisor.Sladkey.RootSpan

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: `MonoAt` reduced to two integer inequalities

`MonoAt n N2` says `Vfloor(u₄+1) ≤ Vfloor(u₄)`, where `Vfloor = ⌊(K t − √(t² − 4pn))/(2p)⌋ − c₂`
and `t = u + c₁`.  We prove it from two integer conditions at `t = u₄ + c₁`:

* `4 p n ≤ t²`            (the radical is real — the Python "radicals real" convention),
* `q (t+1)² ≤ n K²`        (`t + 1 ≤ K √(n/q)`: the branch is still decreasing at `t+1`).

Pieces:
* `floorLinSqrt_spec`  : `z = floorLinSqrt A disc den` satisfies `z·den + √disc ≤ A < (z+1)·den + √disc`.
* `kx_le_t`, `sqrt_diff_ge` : `K√D_t ≤ t` and hence `√D_{t+1} − √D_t ≥ K`.
* `floor_mono_core`    : the floors at `t+1` and `t` are ordered.
* `MonoAt_of_arith`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem floorLinSqrt_spec (A disc den : ℤ) (hd : 0 ≤ disc) (hden : 0 < den) :
    ((floorLinSqrt A disc den : ℤ) : ℝ) * (den : ℝ) + Real.sqrt (disc : ℝ) ≤ (A : ℝ) ∧
    (A : ℝ) < (((floorLinSqrt A disc den : ℤ) : ℝ) + 1) * (den : ℝ) + Real.sqrt (disc : ℝ) := by
  obtain ⟨r, hr⟩ : ∃ r : ℕ, r = Nat.sqrt disc.toNat := ⟨_, rfl⟩
  have hdt : ((disc.toNat : ℕ) : ℤ) = disc := Int.toNat_of_nonneg hd
  have h1n : r * r ≤ disc.toNat := hr ▸ Nat.sqrt_le _
  have h2n : disc.toNat < (r + 1) * (r + 1) := hr ▸ Nat.lt_succ_sqrt _
  have h1 : (r : ℤ) * r ≤ disc := by
    have : (r : ℤ) * r ≤ (disc.toNat : ℤ) := by exact_mod_cast h1n
    rwa [hdt] at this
  have h2 : disc < ((r : ℤ) + 1) * ((r : ℤ) + 1) := by
    have : (disc.toNat : ℤ) < ((r : ℤ) + 1) * ((r : ℤ) + 1) := by exact_mod_cast h2n
    rwa [hdt] at this
  have hdR : (0 : ℝ) ≤ (disc : ℝ) := by exact_mod_cast hd
  have h1r : (r : ℝ) * r ≤ (disc : ℝ) := by exact_mod_cast h1
  have h2r : (disc : ℝ) < ((r : ℝ) + 1) * ((r : ℝ) + 1) := by exact_mod_cast h2
  have hs1 : (r : ℝ) ≤ Real.sqrt (disc : ℝ) := by
    have := Real.sqrt_le_sqrt h1r
    rwa [Real.sqrt_mul_self (Nat.cast_nonneg _)] at this
  have hs2 : Real.sqrt (disc : ℝ) < (r : ℝ) + 1 := by
    have := Real.sqrt_lt_sqrt hdR h2r
    rwa [Real.sqrt_mul_self (by positivity)] at this
  have hdenR : (1 : ℝ) ≤ (den : ℝ) := by exact_mod_cast hden
  obtain ⟨q, hq⟩ : ∃ q : ℤ, q = (A - (r : ℤ)) / den := ⟨_, rfl⟩
  obtain ⟨m, hm⟩ : ∃ m : ℤ, m = (A - (r : ℤ)) % den := ⟨_, rfl⟩
  have hqr : den * q + m = A - r := by
    rw [hq, hm]
    first
      | (rw [Int.emod_def]; ring)
      | exact Int.mul_ediv_add_emod _ _
      | (have := Int.emod_add_mul_ediv (A - (r : ℤ)) den; linarith)
      | omega
  have hm0 : 0 ≤ m := by rw [hm]; exact Int.emod_nonneg _ hden.ne'
  have hmlt : m < den := by rw [hm]; exact Int.emod_lt_of_pos _ hden
  have hqrR : (den : ℝ) * (q : ℝ) + (m : ℝ) = (A : ℝ) - (r : ℝ) := by exact_mod_cast hqr
  have hm0R : (0 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm0
  have hmltR : (m : ℝ) < (den : ℝ) := by exact_mod_cast hmlt
  unfold floorLinSqrt
  simp only [← hr, ← hq, ← hm]
  split_ifs with hc
  · -- `r*r ≠ disc` and `m = 0`: value `q - 1`
    obtain ⟨hne, hm00⟩ := hc
    have hlt : (r : ℤ) * r < disc := lt_of_le_of_ne h1 hne
    have hltR : (r : ℝ) * r < (disc : ℝ) := by exact_mod_cast hlt
    have hsr : (r : ℝ) < Real.sqrt (disc : ℝ) := by
      have := Real.sqrt_lt_sqrt (by positivity) hltR
      rwa [Real.sqrt_mul_self (Nat.cast_nonneg _)] at this
    have hm00R : (m : ℝ) = 0 := by exact_mod_cast hm00
    push_cast
    constructor <;> nlinarith
  · by_cases he : (r : ℤ) * r = disc
    · have heR : (disc : ℝ) = (r : ℝ) * r := by exact_mod_cast he.symm
      have hsq : Real.sqrt (disc : ℝ) = (r : ℝ) := by
        rw [heR, Real.sqrt_mul_self (Nat.cast_nonneg _)]
      rw [hsq]
      constructor <;> nlinarith
    · have hlt : (r : ℤ) * r < disc := lt_of_le_of_ne h1 he
      have hltR : (r : ℝ) * r < (disc : ℝ) := by exact_mod_cast hlt
      have hsr : (r : ℝ) < Real.sqrt (disc : ℝ) := by
        have := Real.sqrt_lt_sqrt (by positivity) hltR
        rwa [Real.sqrt_mul_self (Nat.cast_nonneg _)] at this
      have hmne : m ≠ 0 := fun h => hc ⟨he, h⟩
      have hm1 : (1 : ℤ) ≤ m := by omega
      have hm1R : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm1
      constructor <;> nlinarith

theorem kx_le_t (K p q n t D : ℝ) (hK2 : K ^ 2 = 4 * p * q + 1) (hp : 0 ≤ p) (ht : 0 ≤ t)
    (hD : D = t ^ 2 - 4 * p * n) (hD0 : 0 ≤ D) (hqt : q * t ^ 2 ≤ n * K ^ 2) :
    K * Real.sqrt D ≤ t := by
  have hx2 : (Real.sqrt D) ^ 2 = D := Real.sq_sqrt hD0
  by_contra h
  push_neg at h
  have h3 : t ^ 2 < (K * Real.sqrt D) ^ 2 := pow_lt_pow_left₀ h ht (by norm_num)
  have e : (K * Real.sqrt D) ^ 2 = K ^ 2 * D := by rw [mul_pow, hx2]
  have e2 : K ^ 2 * D = K ^ 2 * t ^ 2 - 4 * p * n * K ^ 2 := by rw [hD]; ring
  have e3 : K ^ 2 * t ^ 2 = (4 * p * q + 1) * t ^ 2 := by rw [hK2]
  nlinarith [mul_le_mul_of_nonneg_left hqt hp]

theorem sqrt_diff_ge (x y K t : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) (hK : 0 < K) (ht : 0 ≤ t)
    (hxy : y * y - x * x = 2 * t + 1) (h0 : K * x ≤ t) (h1 : K * y ≤ t + 1) :
    K ≤ y - x := by
  have hlt : x < y := by
    by_contra hc
    push_neg at hc
    nlinarith [mul_le_mul hc hc hy hx]
  have hpos : 0 < x + y := by linarith
  by_contra h
  push_neg at h
  nlinarith [mul_pos hpos (by linarith : 0 < K - (y - x))]

theorem floor_mono_core (K p q n t : ℤ) (hK2 : K ^ 2 = 4 * p * q + 1) (hK : 0 < K) (hp : 0 < p)
    (hq0 : 0 ≤ q) (ht : 0 ≤ t) (hD : 4 * p * n ≤ t ^ 2) (hq : q * (t + 1) ^ 2 ≤ n * K ^ 2) :
    floorLinSqrt (K * (t + 1)) ((t + 1) ^ 2 - 4 * p * n) (2 * p) ≤
      floorLinSqrt (K * t) (t ^ 2 - 4 * p * n) (2 * p) := by
  have hden : (0 : ℤ) < 2 * p := by linarith
  have hD0 : 0 ≤ t ^ 2 - 4 * p * n := by linarith
  have hD1 : 0 ≤ (t + 1) ^ 2 - 4 * p * n := by nlinarith
  have s0 := floorLinSqrt_spec (K * t) (t ^ 2 - 4 * p * n) (2 * p) hD0 hden
  have s1 := floorLinSqrt_spec (K * (t + 1)) ((t + 1) ^ 2 - 4 * p * n) (2 * p) hD1 hden
  by_contra hc
  push_neg at hc
  have hz : ((floorLinSqrt (K * t) (t ^ 2 - 4 * p * n) (2 * p) : ℤ) : ℝ) + 1 ≤
      ((floorLinSqrt (K * (t + 1)) ((t + 1) ^ 2 - 4 * p * n) (2 * p) : ℤ) : ℝ) := by
    exact_mod_cast Int.add_one_le_iff.mpr hc
  have hKR : (K : ℝ) ^ 2 = 4 * (p : ℝ) * (q : ℝ) + 1 := by exact_mod_cast hK2
  have hpR : (0 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp.le
  have htR : (0 : ℝ) ≤ (t : ℝ) := by exact_mod_cast ht
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hqR : (q : ℝ) * ((t : ℝ) + 1) ^ 2 ≤ (n : ℝ) * (K : ℝ) ^ 2 := by exact_mod_cast hq
  have hq0R : (0 : ℝ) ≤ (q : ℝ) := by exact_mod_cast hq0
  have hqR0 : (q : ℝ) * (t : ℝ) ^ 2 ≤ (n : ℝ) * (K : ℝ) ^ 2 := by
    nlinarith [mul_nonneg hq0R (by positivity : (0 : ℝ) ≤ 2 * (t : ℝ) + 1)]
  have hD0R : (0 : ℝ) ≤ (t : ℝ) ^ 2 - 4 * (p : ℝ) * (n : ℝ) := by exact_mod_cast hD0
  have hD1R : (0 : ℝ) ≤ ((t : ℝ) + 1) ^ 2 - 4 * (p : ℝ) * (n : ℝ) := by exact_mod_cast hD1
  have hx := kx_le_t (K : ℝ) p q n t _ hKR hpR htR rfl hD0R hqR0
  have hy := kx_le_t (K : ℝ) p q n ((t : ℝ) + 1) _ hKR hpR (by linarith) rfl hD1R hqR
  have hgap := sqrt_diff_ge (Real.sqrt ((t : ℝ) ^ 2 - 4 * (p : ℝ) * (n : ℝ)))
    (Real.sqrt (((t : ℝ) + 1) ^ 2 - 4 * (p : ℝ) * (n : ℝ))) (K : ℝ) (t : ℝ)
    (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) hKpos htR
    (by rw [Real.mul_self_sqrt hD1R, Real.mul_self_sqrt hD0R]; ring) hx hy
  push_cast at s0 s1 hz
  have hmul := mul_le_mul_of_nonneg_right hz (by positivity : (0 : ℝ) ≤ 2 * (p : ℝ))
  nlinarith [s0.2, s1.1, hmul, hgap]

theorem MonoAt_of_arith (n : ℕ) (N2 : Node) (hK : 0 < N2.F.K) (hp : 0 < N2.F.p)
    (hD : 4 * (N2.F.p : ℤ) * (n : ℤ) ≤ ((u4of n N2 : ℤ) + (N2.c1 : ℤ)) ^ 2)
    (hq : (N2.F.q : ℤ) * (((u4of n N2 : ℤ) + (N2.c1 : ℤ)) + 1) ^ 2 ≤
      (n : ℤ) * (N2.F.K : ℤ) ^ 2) :
    MonoAt n N2 := by
  have hK2 : (N2.F.K : ℤ) ^ 2 = 4 * (N2.F.p : ℤ) * (N2.F.q : ℤ) + 1 := by
    exact_mod_cast N2.F.K_sq
  have hcast : ((u4of n N2 + 1 : ℕ) : ℤ) + (N2.c1 : ℤ) = ((u4of n N2 : ℤ) + (N2.c1 : ℤ)) + 1 := by
    push_cast; ring
  unfold MonoAt Node.Vfloor Node.tt
  dsimp only
  rw [hcast]
  exact sub_le_sub_right
    (floor_mono_core (N2.F.K : ℤ) (N2.F.p : ℤ) (N2.F.q : ℤ) (n : ℤ)
      ((u4of n N2 : ℤ) + (N2.c1 : ℤ)) hK2 (by exact_mod_cast hK) (by exact_mod_cast hp)
      (by positivity) (by positivity) hD hq) _

end Sladkey
end DirichletDivisor

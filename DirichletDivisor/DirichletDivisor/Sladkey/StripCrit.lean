import DirichletDivisor.Sladkey.EntryBounds

set_option linter.style.whitespace false

/-!
# Sladkey: the strip criterion  (`h1_removed` Lemma 4)

`H(u,v) = K t s − q t² − p s²`.  If the column strip fires (`H(1,h) ≤ n`, `t = c₁+1`,
`s = h + c₂`) and `s` is below the upper root `s₊ = (Kt + √(t²−4pn))/(2p)`
(the note's caveat 2, kept as hypothesis `hup`), then `s ≤ s₋`, i.e.

`g ≤ −Φ_p(e)`,   `Φ_p(e) = (√(4√(pn)·e + e²) − K e)/(2p)`,   `e = ε₁`.

The row strip is the mirror (`p ↔ q`, `ε₁ ↔ ε₂`, `g ↔ g_w`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- `Φ_P(e) = (√(4√(Pn) e + e²) − K e)/(2P)`. -/
noncomputable def Phi (n P K : ℕ) (e : ℝ) : ℝ :=
  (Real.sqrt (4 * Real.sqrt ((P : ℝ) * n) * e + e ^ 2) - (K : ℝ) * e) / (2 * (P : ℝ))

/-- Algebraic core: `b` below the upper root and `K a b − Q a² − P b² ≤ n` give `b ≤ s₋`. -/
theorem strip_core (P Q K n a b σ e : ℝ) (hP : 0 < P) (hK2 : K ^ 2 = 4 * P * Q + 1)
    (hd : 4 * P * n ≤ a ^ 2) (hH : K * a * b - Q * a ^ 2 - P * b ^ 2 ≤ n)
    (hup : b < (K * a + Real.sqrt (a ^ 2 - 4 * P * n)) / (2 * P))
    (hσ : P * σ = Real.sqrt (P * n)) (hn : 0 ≤ n)
    (he : a = 2 * Real.sqrt (P * n) + e) :
    b - K * σ ≤ -((Real.sqrt (4 * Real.sqrt (P * n) * e + e ^ 2) - K * e) / (2 * P)) := by
  set r := Real.sqrt (a ^ 2 - 4 * P * n) with hr
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = a ^ 2 - 4 * P * n := Real.sq_sqrt (by linarith)
  have hPn : Real.sqrt (P * n) ^ 2 = P * n := by
    refine Real.sq_sqrt ?_
    exact mul_nonneg hP.le hn
  have hreq : r = Real.sqrt (4 * Real.sqrt (P * n) * e + e ^ 2) := by
    rw [hr]
    congr 1
    rw [he]
    linear_combination (4 : ℝ) * hPn
  have hin : 0 ≤ P * b ^ 2 - K * a * b + Q * a ^ 2 + n := by linarith
  have hid : (2 * P * b - K * a) ^ 2 - r ^ 2 = 4 * P * (P * b ^ 2 - K * a * b + Q * a ^ 2 + n) := by
    rw [hr2]
    linear_combination a ^ 2 * hK2
  have hsq : r ^ 2 ≤ (2 * P * b - K * a) ^ 2 := by
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ 4 * P) hin
    linarith
  have hup' : 2 * P * b < K * a + r := by
    rw [lt_div_iff₀ (by linarith)] at hup
    linarith
  have h2 : 2 * P * b ≤ K * a - r := by
    by_contra hcon
    push_neg at hcon
    nlinarith [hsq, mul_pos (by linarith : 0 < K * a + r - 2 * P * b)
      (by linarith : 0 < 2 * P * b - K * a + r)]
  have hg : b - K * σ ≤ (K * e - r) / (2 * P) := by
    rw [le_div_iff₀ (by linarith)]
    have h3 : K * (P * σ) = K * Real.sqrt (P * n) := by rw [hσ]
    have h4 : K * a = 2 * K * Real.sqrt (P * n) + K * e := by rw [he]; ring
    nlinarith [h2, h3, h4]
  rw [hreq] at hg
  have : -((Real.sqrt (4 * Real.sqrt (P * n) * e + e ^ 2) - K * e) / (2 * P)) =
      (K * e - Real.sqrt (4 * Real.sqrt (P * n) * e + e ^ 2)) / (2 * P) := by ring
  rw [this]
  exact hg

/-- **Column strip (left spine)**: if it fires, `g ≤ −Φ_p(ε₁)`. -/
theorem strip2_g_le (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hI1 : 4 * N.F.p * n < (N.c1 + 1) ^ 2)
    (hH : N.H 1 N.h ≤ (n : ℤ))
    (hup : ((N.h : ℝ) + N.c2) <
      ((N.F.K : ℝ) * ((N.c1 : ℝ) + 1) +
        Real.sqrt (((N.c1 : ℝ) + 1) ^ 2 - 4 * (N.F.p : ℝ) * n)) / (2 * (N.F.p : ℝ))) :
    gOf n N ≤ -Phi n N.F.p N.F.K (eps1 n N) := by
  have hpR : (0 : ℝ) < N.F.p := by exact_mod_cast hp
  have hK2 : (N.F.K : ℝ) ^ 2 = 4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by exact_mod_cast N.F.K_sq
  have hd : 4 * (N.F.p : ℝ) * (n : ℝ) ≤ ((N.c1 : ℝ) + 1) ^ 2 := by
    have : (4 * (N.F.p : ℝ) * (n : ℝ)) < (((N.c1 + 1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast hI1
    push_cast at this; linarith
  have hHR : (((N.F.b2 : ℝ)) * ((N.c1 : ℝ) + 1) - (N.F.b1 : ℝ) * ((N.h : ℝ) + N.c2)) *
      ((N.F.a1 : ℝ) * ((N.h : ℝ) + N.c2) - (N.F.a2 : ℝ) * ((N.c1 : ℝ) + 1)) ≤ (n : ℝ) := by
    have := hH
    unfold Node.H Node.tt Node.ss at this
    have h' : ((((N.F.b2 : ℤ)) * (((1 : ℕ) : ℤ) + N.c1) - (N.F.b1 : ℤ) * ((N.h : ℤ) + N.c2)) *
      ((N.F.a1 : ℤ) * ((N.h : ℤ) + N.c2) - (N.F.a2 : ℤ) * (((1 : ℕ) : ℤ) + N.c1)) : ℤ) ≤ (n : ℤ) := this
    have h'' : (((((N.F.b2 : ℤ)) * (((1 : ℕ) : ℤ) + N.c1) - (N.F.b1 : ℤ) * ((N.h : ℤ) + N.c2)) *
      ((N.F.a1 : ℤ) * ((N.h : ℤ) + N.c2) - (N.F.a2 : ℤ) * (((1 : ℕ) : ℤ) + N.c1)) : ℤ) : ℝ) ≤
        ((n : ℤ) : ℝ) := by exact_mod_cast h'
    push_cast at h''
    linarith
  have key : (((N.F.b2 : ℝ)) * ((N.c1 : ℝ) + 1) - (N.F.b1 : ℝ) * ((N.h : ℝ) + N.c2)) *
      ((N.F.a1 : ℝ) * ((N.h : ℝ) + N.c2) - (N.F.a2 : ℝ) * ((N.c1 : ℝ) + 1)) =
      (N.F.K : ℝ) * ((N.c1 : ℝ) + 1) * ((N.h : ℝ) + N.c2) -
        (N.F.q : ℝ) * ((N.c1 : ℝ) + 1) ^ 2 - (N.F.p : ℝ) * ((N.h : ℝ) + N.c2) ^ 2 := by
    simp only [Farey.K, Farey.p, Farey.q]
    push_cast
    ring
  rw [key] at hHR
  have hσ := mul_sqrt_div (N.F.p : ℝ) n hpR
  have := strip_core (N.F.p : ℝ) (N.F.q : ℝ) (N.F.K : ℝ) (n : ℝ) ((N.c1 : ℝ) + 1)
    ((N.h : ℝ) + N.c2) (Real.sqrt ((n : ℝ) / (N.F.p : ℝ))) (eps1 n N) hpR hK2 hd hHR hup hσ
    (Nat.cast_nonneg _) (by unfold eps1; ring)
  unfold gOf Phi
  linarith

/-- **Row strip (right spine)**: if it fires, `g_w ≤ −Φ_q(ε₂)`. -/
theorem strip1_gw_le (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hI2 : 4 * N.F.q * n < (N.c2 + 1) ^ 2)
    (hH : N.H N.w 1 ≤ (n : ℤ))
    (hup : ((N.w : ℝ) + N.c1) <
      ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) +
        Real.sqrt (((N.c2 : ℝ) + 1) ^ 2 - 4 * (N.F.q : ℝ) * n)) / (2 * (N.F.q : ℝ))) :
    gwOf n N ≤ -Phi n N.F.q N.F.K (eps2 n N) := by
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hK2 : (N.F.K : ℝ) ^ 2 = 4 * (N.F.q : ℝ) * (N.F.p : ℝ) + 1 := by
    have := N.F.K_sq
    have h : (N.F.K : ℝ) ^ 2 = 4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by exact_mod_cast this
    linarith
  have hd : 4 * (N.F.q : ℝ) * (n : ℝ) ≤ ((N.c2 : ℝ) + 1) ^ 2 := by
    have : (4 * (N.F.q : ℝ) * (n : ℝ)) < (((N.c2 + 1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast hI2
    push_cast at this; linarith
  have hHR : (((N.F.b2 : ℝ)) * ((N.w : ℝ) + N.c1) - (N.F.b1 : ℝ) * ((1 : ℝ) + N.c2)) *
      ((N.F.a1 : ℝ) * ((1 : ℝ) + N.c2) - (N.F.a2 : ℝ) * ((N.w : ℝ) + N.c1)) ≤ (n : ℝ) := by
    have := hH
    unfold Node.H Node.tt Node.ss at this
    have h'' : ((((((N.F.b2 : ℤ)) * ((N.w : ℤ) + N.c1) - (N.F.b1 : ℤ) * (((1 : ℕ) : ℤ) + N.c2)) *
      ((N.F.a1 : ℤ) * (((1 : ℕ) : ℤ) + N.c2) - (N.F.a2 : ℤ) * ((N.w : ℤ) + N.c1))) : ℤ) : ℝ) ≤
        ((n : ℤ) : ℝ) := by exact_mod_cast this
    push_cast at h''
    linarith
  have key : (((N.F.b2 : ℝ)) * ((N.w : ℝ) + N.c1) - (N.F.b1 : ℝ) * ((1 : ℝ) + N.c2)) *
      ((N.F.a1 : ℝ) * ((1 : ℝ) + N.c2) - (N.F.a2 : ℝ) * ((N.w : ℝ) + N.c1)) =
      (N.F.K : ℝ) * ((N.c2 : ℝ) + 1) * ((N.w : ℝ) + N.c1) -
        (N.F.p : ℝ) * ((N.c2 : ℝ) + 1) ^ 2 - (N.F.q : ℝ) * ((N.w : ℝ) + N.c1) ^ 2 := by
    simp only [Farey.K, Farey.p, Farey.q]
    push_cast
    ring
  rw [key] at hHR
  have hσ := mul_sqrt_div (N.F.q : ℝ) n hqR
  have := strip_core (N.F.q : ℝ) (N.F.p : ℝ) (N.F.K : ℝ) (n : ℝ) ((N.c2 : ℝ) + 1)
    ((N.w : ℝ) + N.c1) (Real.sqrt ((n : ℝ) / (N.F.q : ℝ))) (eps2 n N) hqR hK2 hd hHR hup hσ
    (Nat.cast_nonneg _) (by unfold eps2; ring)
  unfold gwOf Phi
  linarith

end Sladkey
end DirichletDivisor

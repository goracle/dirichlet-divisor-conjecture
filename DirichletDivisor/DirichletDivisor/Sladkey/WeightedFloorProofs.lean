import DirichletDivisor.Sladkey.WeightedTerminalProofs
import DirichletDivisor.Sladkey.SpanLaw

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

private theorem nat_le_int_toNat_iff (m : ℕ) (z : ℤ) (hm : 0 < m) :
    m ≤ z.toNat ↔ (m : ℤ) ≤ z := by
  cases z <;> simp_all

/-- The integer floor is characterized by the lower-side inequality. -/
private theorem floorLinSqrt_le_iff
    (A disc den : ℤ) (x : ℤ)
    (hd : 0 ≤ disc) (hden : 0 < den) :
    (x : ℝ) * (den : ℝ) ≤ (A : ℝ) - Real.sqrt (disc : ℝ) ↔
      x ≤ floorLinSqrt A disc den := by
  have hs := floorLinSqrt_spec A disc den hd hden
  have hdenR : (0 : ℝ) < (den : ℝ) := by exact_mod_cast hden
  constructor
  · intro hx
    by_contra h
    have hx' : floorLinSqrt A disc den + 1 ≤ x := by omega
    have hm :
        (((floorLinSqrt A disc den : ℤ) + 1 : ℤ) : ℝ) * (den : ℝ) ≤
          (x : ℝ) * (den : ℝ) :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hx') hdenR.le
    nlinarith [hs.2]
  · intro hx
    have hxR : (x : ℝ) ≤ (floorLinSqrt A disc den : ℝ) := by
      exact_mod_cast hx
    have hm :
        (x : ℝ) * (den : ℝ) ≤
          (floorLinSqrt A disc den : ℝ) * (den : ℝ) :=
      mul_le_mul_of_nonneg_right hxR hdenR.le
    nlinarith [hs.1]

/--
The span box keeps every point of the node rectangle below the upper
quadratic root.  The offset inequality puts the left root past the
discriminant, so the high-coordinate branch of H ≤ n is impossible.
-/
private theorem weighted_upper_root_excluded
    (p K n t0 t s0 s : ℝ)
    (hp : 0 < p) (hK : 0 < K) (hn : 0 ≤ n)
    (ht0 : 0 < t0) (ht0t : t0 ≤ t)
    (hs : 0 ≤ s) (hss : s ≤ s0)
    (hoff : 4 * p * n < t0 ^ 2)
    (hbox : p * s0 ^ 2 ≤ n * K ^ 2) :
    0 ≤ t ^ 2 - 4 * p * n ∧
      2 * p * s < K * t + Real.sqrt (t ^ 2 - 4 * p * n) := by
  have htpos : 0 < t := lt_of_lt_of_le ht0 ht0t
  have htSq : t0 ^ 2 ≤ t ^ 2 := by
    nlinarith [mul_nonneg (t - t0) (t + t0)]
  have hdisc : 0 ≤ t ^ 2 - 4 * p * n := by
    linarith
  have hs0 : 0 ≤ s0 := le_trans hs hss
  have hsSq : s ^ 2 ≤ s0 ^ 2 := by
    nlinarith [mul_nonneg (s0 - s) (s0 + s)]
  have hboxS : p * s ^ 2 ≤ n * K ^ 2 :=
    le_trans (mul_le_mul_of_nonneg_left hsSq hp.le) hbox
  have hpsSq : (p * s) ^ 2 ≤ (K * Real.sqrt (p * n)) ^ 2 := by
    calc
      (p * s) ^ 2 = p * (p * s ^ 2) := by ring
      _ ≤ p * (n * K ^ 2) :=
        mul_le_mul_of_nonneg_left hboxS hp.le
      _ = (K * Real.sqrt (p * n)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (mul_nonneg hp.le hn)]
        ring
  have hroot0 : 0 ≤ K * Real.sqrt (p * n) :=
    mul_nonneg hK.le (Real.sqrt_nonneg _)
  have hps : p * s ≤ K * Real.sqrt (p * n) := by
    by_contra h
    have hlt : K * Real.sqrt (p * n) < p * s := lt_of_not_ge h
    have hsq := mul_self_lt_mul_self hroot0 hlt
    nlinarith [hpsSq]
  have hsqrtSq : (2 * Real.sqrt (p * n)) ^ 2 = 4 * p * n := by
    rw [mul_pow, Real.sq_sqrt (mul_nonneg hp.le hn)]
    ring
  have hrootLt : 2 * Real.sqrt (p * n) < t := by
    by_contra h
    have hle : t ≤ 2 * Real.sqrt (p * n) := le_of_not_gt h
    have hsq : t ^ 2 ≤ (2 * Real.sqrt (p * n)) ^ 2 := by
      nlinarith [mul_nonneg (2 * Real.sqrt (p * n) - t)
        (2 * Real.sqrt (p * n) + t)]
    nlinarith [hsq, hsqrtSq, hoff, htSq]
  have hmul : 2 * K * Real.sqrt (p * n) < K * t := by
    have h := mul_lt_mul_of_pos_left hrootLt hK
    nlinarith
  have hle : 2 * p * s ≤ 2 * K * Real.sqrt (p * n) := by
    nlinarith [hps]
  exact ⟨hdisc, by linarith [hmul, hle, Real.sqrt_nonneg (t ^ 2 - 4 * p * n)]⟩

/-- Completed-square characterization of H ≤ n, after excluding the upper root. -/
private theorem weighted_quadratic_lower_root
    (Hval n p q K t s : ℝ)
    (hp : 0 < p)
    (hKsq : K ^ 2 = 4 * p * q + 1)
    (hdisc : 0 ≤ t ^ 2 - 4 * p * n)
    (hH : Hval = K * t * s - q * t ^ 2 - p * s ^ 2)
    (hupper : 2 * p * s < K * t + Real.sqrt (t ^ 2 - 4 * p * n)) :
    Hval ≤ n ↔
      2 * p * s ≤ K * t - Real.sqrt (t ^ 2 - 4 * p * n) := by
  let x : ℝ := K * t - 2 * p * s
  let d : ℝ := t ^ 2 - 4 * p * n
  have hdSq : Real.sqrt d ^ 2 = d := Real.sq_sqrt hdisc
  have hd0 : 0 ≤ Real.sqrt d := Real.sqrt_nonneg _
  have hcomp :
      (K * t - 2 * p * s) ^ 2 - (t ^ 2 - 4 * p * n) =
        4 * p * (n - Hval) := by
    rw [hH]
    calc
      (K * t - 2 * p * s) ^ 2 - (t ^ 2 - 4 * p * n) =
          (K ^ 2 - 1) * t ^ 2 - 4 * p * K * t * s +
            4 * p ^ 2 * s ^ 2 + 4 * p * n := by ring
      _ = 4 * p * (n - (K * t * s - q * t ^ 2 - p * s ^ 2)) := by
        rw [show K ^ 2 - 1 = 4 * p * q by linarith [hKsq]]
        ring
  have hHle : Hval ≤ n ↔ 0 ≤ n - Hval := by
    constructor <;> intro h <;> linarith
  have hSquare :
      Hval ≤ n ↔ d ≤ (K * t - 2 * p * s) ^ 2 := by
    rw [hHle]
    constructor
    · intro h
      have hm : 0 ≤ 4 * p * (n - Hval) :=
        mul_nonneg (by positivity) h
      rw [← hcomp] at hm
      dsimp [d]
      nlinarith
    · intro h
      have hm : 0 ≤ 4 * p * (n - Hval) := by
        rw [← hcomp]
        dsimp [d]
        nlinarith
      by_contra hneg
      have hneg' : n - Hval < 0 := by linarith
      have hmul := mul_neg_of_pos_of_neg (by positivity : 0 < 4 * p) hneg'
      linarith
  have hBranches :
      d ≤ (K * t - 2 * p * s) ^ 2 ↔
        K * t - 2 * p * s ≤ -Real.sqrt d ∨
          Real.sqrt d ≤ K * t - 2 * p * s := by
    constructor
    · intro h
      by_cases hx : K * t - 2 * p * s < 0
      · left
        by_contra hc
        have hsmall : -(K * t - 2 * p * s) < Real.sqrt d := by
          dsimp [d] at *
          linarith
        have hsq := mul_self_lt_mul_self (by linarith : 0 ≤ -(K * t - 2 * p * s)) hsmall
        dsimp [d] at *
        nlinarith
      · right
        have hx0 : 0 ≤ K * t - 2 * p * s := le_of_not_gt hx
        by_contra hc
        have hsmall : K * t - 2 * p * s < Real.sqrt d := by
          dsimp [d] at *
          linarith
        have hsq := mul_self_lt_mul_self hx0 hsmall
        dsimp [d] at *
        nlinarith
    · rintro (h | h)
      · have hnonneg : 0 ≤ - (K * t - 2 * p * s) - Real.sqrt d := by
          dsimp [d] at *
          linarith
        have hsum : 0 ≤ - (K * t - 2 * p * s) + Real.sqrt d := by
          linarith [hd0]
        have hsq := mul_nonneg hnonneg hsum
        dsimp [d] at *
        nlinarith
      · have hnonneg : 0 ≤ K * t - 2 * p * s - Real.sqrt d := by
          linarith
        have hsum : 0 ≤ K * t - 2 * p * s + Real.sqrt d := by
          linarith [hd0]
        have hsq := mul_nonneg hnonneg hsum
        dsimp [d] at *
        nlinarith
  have hleft : ¬ K * t - 2 * p * s ≤ -Real.sqrt (t ^ 2 - 4 * p * n) := by
    linarith [hupper]
  constructor
  · intro h
    rcases (hSquare.trans hBranches).mp h with hbad | hgood
    · exact (hleft (by simpa using hbad)).elim
    · dsimp [d] at hgood
      linarith
  · intro h
    apply (hSquare.trans hBranches).mpr
    right
    dsimp [d]
    linarith

/-- The node hyperbola in real coordinates is the standard Farey quadratic. -/
private theorem node_H_cast_eq_quadratic (N : Node) (u v : ℕ) :
    (N.H u v : ℝ) =
      (N.F.K : ℝ) * ((u : ℝ) + N.c1) * ((v : ℝ) + N.c2) -
        (N.F.q : ℝ) * ((u : ℝ) + N.c1) ^ 2 -
        (N.F.p : ℝ) * ((v : ℝ) + N.c2) ^ 2 := by
  simp [Node.H, Node.tt, Node.ss, Farey.K, Farey.p, Farey.q] <;>
    push_cast <;> ring

/--
On a node satisfying OffInv and the vertical span box, Vfloor gives
the exact feasible initial segment in every column of the node rectangle.
The separate assertion that the cutoff stays below N.h is intentionally
not included here.
-/
theorem weightedVfloor_iff_of_OffInv_BoxAt'
    (n : ℕ) (N : Node) (u : ℕ)
    (hu : u ∈ Finset.Icc (1 : ℕ) N.w)
    (hp : 0 < N.F.p)
    (hI : OffInv n N)
    (hBox : BoxAt' n N) :
    ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
  intro v hv
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (u : ℝ) + N.c1
  let sR : ℝ := (v : ℝ) + N.c2
  let t0R : ℝ := (N.c1 : ℝ) + 1
  let s0R : ℝ := (N.h : ℝ) + N.c2
  have hpR : 0 < pR := by
    dsimp [pR]
    exact_mod_cast hp
  have hKNat : 0 < N.F.K := by
    have h := N.F.K_sq
    omega
  have hKR : 0 < KR := by
    dsimp [KR]
    exact_mod_cast hKNat
  have hnR : 0 ≤ nR := by positivity
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c1 + 1 ≤ u + N.c1 by omega)
  have hs0 : 0 ≤ sR := by positivity
  have hss : sR ≤ s0R := by
    dsimp [sR, s0R]
    exact_mod_cast (show v + N.c2 ≤ N.h + N.c2 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.1
  have hbox : pR * s0R ^ 2 ≤ nR * KR ^ 2 := by
    dsimp [pR, nR, KR, s0R]
    exact_mod_cast hBox
  obtain ⟨hdisc, hupper⟩ :=
    weighted_upper_root_excluded pR KR nR t0R tR s0R sR
      hpR hKR hnR ht0 ht0t hs0 hss hoff hbox
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    exact_mod_cast N.F.K_sq
  have hH :
      (N.H u v : ℝ) = KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    simpa [pR, qR, KR, tR, sR] using node_H_cast_eq_quadratic N u v
  have hCast :
      N.H u v ≤ (n : ℤ) ↔ (N.H u v : ℝ) ≤ nR := by
    constructor <;> intro h <;> exact_mod_cast h
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq hdisc hH hupper
  let A : ℤ := (N.F.K : ℤ) * ((u : ℤ) + N.c1)
  let D : ℤ := ((u : ℤ) + N.c1) ^ 2 - 4 * (N.F.p : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.p : ℤ)
  let x : ℤ := (v : ℤ) + N.c2
  have hD : 0 ≤ D := by
    dsimp [D, pR, nR, tR] at hdisc
    exact_mod_cast hdisc
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
    <;> push_cast <;> ring
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR]
    <;> push_cast <;> ring
  have hxR : (x : ℝ) = sR := by
    simp [x, sR]
    <;> push_cast <;> ring
  have hFloor :=
    floorLinSqrt_le_iff A D den x hD hden
  have hL : (x : ℝ) * (den : ℝ) = 2 * pR * sR := by
    rw [hxR, hdenR]
    ring
  have hFloor' :
      2 * pR * sR ≤ KR * tR - Real.sqrt (tR ^ 2 - 4 * pR * nR) ↔
        x ≤ floorLinSqrt A D den := by
    rw [hL, hAI, hDI] at hFloor
    exact hFloor
  have hPoint :
      N.H u v ≤ (n : ℤ) ↔ x ≤ floorLinSqrt A D den :=
    hCast.trans (hQuad.trans hFloor')
  have hShift :
      x ≤ floorLinSqrt A D den ↔
        (v : ℤ) ≤ floorLinSqrt A D den - (N.c2 : ℤ) := by
    dsimp [x]
    omega
  have hNat :
      v ≤ (floorLinSqrt A D den - (N.c2 : ℤ)).toNat ↔
        (v : ℤ) ≤ floorLinSqrt A D den - (N.c2 : ℤ) :=
    nat_le_int_toNat_iff v _ (by omega)
  have hCut :
      v ≤ (N.Vfloor n u).toNat ↔ x ≤ floorLinSqrt A D den := by
    change v ≤ (floorLinSqrt A D den - (N.c2 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  exact hPoint.trans hCut.symm

/--
Symmetric to weightedVfloor_iff_of_OffInv_BoxAt': on a node satisfying
OffInv and the horizontal span box, Ufloor gives the exact feasible
initial segment in every row. Its cutoff bound remains a separate input.
-/
theorem weightedUfloor_iff_of_OffInv_BoxAt
    (n : ℕ) (N : Node) (v : ℕ)
    (hv : v ∈ Finset.Icc (1 : ℕ) N.h)
    (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
  intro u hu
  let pR : ℝ := (N.F.q : ℝ)
  let qR : ℝ := (N.F.p : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (v : ℝ) + N.c2
  let sR : ℝ := (u : ℝ) + N.c1
  let t0R : ℝ := (N.c2 : ℝ) + 1
  let s0R : ℝ := (N.w : ℝ) + N.c1
  have hpR : 0 < pR := by
    dsimp [pR]
    exact_mod_cast hq
  have hKNat : 0 < N.F.K := by
    have h := N.F.K_sq
    omega
  have hKR : 0 < KR := by
    dsimp [KR]
    exact_mod_cast hKNat
  have hnR : 0 ≤ nR := by positivity
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c2 + 1 ≤ v + N.c2 by omega)
  have hs0 : 0 ≤ sR := by positivity
  have hss : sR ≤ s0R := by
    dsimp [sR, s0R]
    exact_mod_cast (show u + N.c1 ≤ N.w + N.c1 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.2
  have hbox : pR * s0R ^ 2 ≤ nR * KR ^ 2 := by
    dsimp [pR, nR, KR, s0R]
    exact_mod_cast hBox
  obtain ⟨hdisc, hupper⟩ :=
    weighted_upper_root_excluded pR KR nR t0R tR s0R sR
      hpR hKR hnR ht0 ht0t hs0 hss hoff hbox
  have hKsq0 : (N.F.K : ℝ) ^ 2 =
      4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by
    exact_mod_cast N.F.K_sq
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    nlinarith [hKsq0]
  have hH :
      (N.H u v : ℝ) = KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    have h0 := node_H_cast_eq_quadratic N u v
    dsimp [KR, pR, qR, tR, sR]
    nlinarith [h0]
  have hCast :
      N.H u v ≤ (n : ℤ) ↔ (N.H u v : ℝ) ≤ nR := by
    constructor <;> intro h <;> exact_mod_cast h
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq hdisc hH hupper
  let A : ℤ := (N.F.K : ℤ) * ((v : ℤ) + N.c2)
  let D : ℤ := ((v : ℤ) + N.c2) ^ 2 - 4 * (N.F.q : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.q : ℤ)
  let x : ℤ := (u : ℤ) + N.c1
  have hD : 0 ≤ D := by
    dsimp [D, pR, nR, tR] at hdisc
    exact_mod_cast hdisc
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR] <;> push_cast <;> ring
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR] <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR] <;> push_cast <;> ring
  have hxR : (x : ℝ) = sR := by
    simp [x, sR] <;> push_cast <;> ring
  have hFloor :=
    floorLinSqrt_le_iff A D den x hD hden
  have hL : (x : ℝ) * (den : ℝ) = 2 * pR * sR := by
    rw [hxR, hdenR]
    ring
  have hFloor' :
      2 * pR * sR ≤ KR * tR - Real.sqrt (tR ^ 2 - 4 * pR * nR) ↔
        x ≤ floorLinSqrt A D den := by
    rw [hL, hAI, hDI] at hFloor
    exact hFloor
  have hPoint :
      N.H u v ≤ (n : ℤ) ↔ x ≤ floorLinSqrt A D den :=
    hCast.trans (hQuad.trans hFloor')
  have hShift :
      x ≤ floorLinSqrt A D den ↔
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) := by
    dsimp [x]
    omega
  have hNat :
      u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) :=
    nat_le_int_toNat_iff u _ (by omega)
  have hCut :
      u ≤ (N.Ufloor n v).toNat ↔ x ≤ floorLinSqrt A D den := by
    change u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  exact hPoint.trans hCut.symm



/-- A point on the lower-root side is feasible, without any upper-root hypothesis. -/
private theorem weighted_quadratic_lower_root_implies_under
    (Hval n p q K t s : ℝ)
    (hp : 0 < p)
    (hKsq : K ^ 2 = 4 * p * q + 1)
    (hdisc : 0 ≤ t ^ 2 - 4 * p * n)
    (hH : Hval = K * t * s - q * t ^ 2 - p * s ^ 2)
    (hlower : 2 * p * s ≤ K * t - Real.sqrt (t ^ 2 - 4 * p * n)) :
    Hval ≤ n := by
  have hcomp :
      (K * t - 2 * p * s) ^ 2 - (t ^ 2 - 4 * p * n) =
        4 * p * (n - Hval) := by
    rw [hH]
    calc
      (K * t - 2 * p * s) ^ 2 - (t ^ 2 - 4 * p * n) =
          (K ^ 2 - 1) * t ^ 2 - 4 * p * K * t * s +
            4 * p ^ 2 * s ^ 2 + 4 * p * n := by ring
      _ = 4 * p * (n - (K * t * s - q * t ^ 2 - p * s ^ 2)) := by
        rw [show K ^ 2 - 1 = 4 * p * q by linarith [hKsq]]
        ring
  have hroot0 : 0 ≤ Real.sqrt (t ^ 2 - 4 * p * n) :=
    Real.sqrt_nonneg _
  have hleft : 0 ≤ K * t - 2 * p * s - Real.sqrt (t ^ 2 - 4 * p * n) := by
    linarith
  have hright : 0 ≤ K * t - 2 * p * s + Real.sqrt (t ^ 2 - 4 * p * n) := by
    linarith
  have hdiff :
      0 ≤ (K * t - 2 * p * s) ^ 2 - (t ^ 2 - 4 * p * n) := by
    have hmul := mul_nonneg hleft hright
    nlinarith [Real.sq_sqrt hdisc]
  have hprod : 0 ≤ 4 * p * (n - Hval) := by
    rw [← hcomp]
    exact hdiff
  have hnH : 0 ≤ n - Hval := by
    by_contra h
    have hneg : n - Hval < 0 := by linarith
    have hmul := mul_neg_of_pos_of_neg (by positivity : 0 < 4 * p) hneg
    linarith
  linarith

/--
If the row immediately above the node rectangle is outside the region,
then every Vfloor cutoff lies inside the rectangle.  This is the exact
extra boundary statement needed by the terminal-column sum theorem.
-/
theorem weightedVfloor_le_of_topOutside
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h := by
  intro u hu
  by_contra hbound
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have hcut : N.h + 1 ≤ (N.Vfloor n u).toNat := by omega
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (u : ℝ) + N.c1
  let sR : ℝ := ((N.h + 1 : ℕ) : ℝ) + N.c2
  let t0R : ℝ := (N.c1 : ℝ) + 1
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hKNat : 0 < N.F.K := by
    have h := N.F.K_sq
    omega
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast hKNat
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c1 + 1 ≤ u + N.c1 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.1
  have hdisc : 0 ≤ tR ^ 2 - 4 * pR * nR := by
    have htSq : t0R ^ 2 ≤ tR ^ 2 := by
      nlinarith [mul_nonneg (tR - t0R) (tR + t0R)]
    nlinarith [hoff, htSq]
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    exact_mod_cast N.F.K_sq
  have hH :
      (N.H u (N.h + 1) : ℝ) =
        KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    simpa [pR, qR, KR, tR, sR] using
      node_H_cast_eq_quadratic N u (N.h + 1)
  let A : ℤ := (N.F.K : ℤ) * ((u : ℤ) + N.c1)
  let D : ℤ := ((u : ℤ) + N.c1) ^ 2 - 4 * (N.F.p : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.p : ℤ)
  let x : ℤ := ((N.h + 1 : ℕ) : ℤ) + N.c2
  have hD : 0 ≤ D := by
    dsimp [D, pR, nR, tR] at hdisc
    exact_mod_cast hdisc
  have hden : 0 < den := by dsimp [den]; omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR] <;> push_cast <;> ring
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR] <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR] <;> push_cast <;> ring
  have hxR : (x : ℝ) = sR := by
    simp [x, sR] <;> push_cast <;> ring
  have hcut' :
      N.h + 1 ≤ (floorLinSqrt A D den - (N.c2 : ℤ)).toNat := by
    simpa [Node.Vfloor, Node.tt, A, D, den] using hcut
  have hIntCut :
      x ≤ floorLinSqrt A D den :=
    by
      have hz := (nat_le_int_toNat_iff (N.h + 1)
        (floorLinSqrt A D den - (N.c2 : ℤ)) (by omega)).mp hcut'
      dsimp [x]
      omega
  have hFloor := floorLinSqrt_spec A D den hD hden
  have hFloorLower := hFloor.1
  rw [hAI, hDI] at hFloorLower
  have hIntCutR : (x : ℝ) ≤ (floorLinSqrt A D den : ℝ) := by
    exact_mod_cast hIntCut
  have hmul :
      2 * pR * sR ≤
        (floorLinSqrt A D den : ℝ) * (den : ℝ) := by
    calc
      2 * pR * sR = (x : ℝ) * (den : ℝ) := by
        rw [hxR, hdenR]
        ring
      _ ≤ (floorLinSqrt A D den : ℝ) * (den : ℝ) :=
        mul_le_mul_of_nonneg_right hIntCutR (by exact_mod_cast (le_of_lt hden))
  have hlower :
      2 * pR * sR ≤ KR * tR - Real.sqrt (tR ^ 2 - 4 * pR * nR) := by
    nlinarith [hFloorLower, hmul]
  have hUnderR :=
    weighted_quadratic_lower_root_implies_under (N.H u (N.h + 1) : ℝ)
      nR pR qR KR tR sR hpR hKsq hdisc hH hlower
  have hUnder : N.H u (N.h + 1) ≤ (n : ℤ) := by
    exact_mod_cast hUnderR
  exact (not_lt_of_ge hUnder) (hTop u hu)

/--
Symmetric to weightedVfloor_le_of_topOutside: if the column immediately
to the right of the node rectangle is outside the region, every Ufloor
cutoff lies inside the rectangle.
-/
theorem weightedUfloor_le_of_rightOutside
    (n : ℕ) (N : Node)
    (hq : 0 < N.F.q) (hI : OffInv n N)
    (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w := by
  intro v hv
  by_contra hbound
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hcut : N.w + 1 ≤ (N.Ufloor n v).toNat := by omega
  let pR : ℝ := (N.F.q : ℝ)
  let qR : ℝ := (N.F.p : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (v : ℝ) + N.c2
  let sR : ℝ := ((N.w + 1 : ℕ) : ℝ) + N.c1
  let t0R : ℝ := (N.c2 : ℝ) + 1
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hq
  have hKNat : 0 < N.F.K := by
    have h := N.F.K_sq
    omega
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast hKNat
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c2 + 1 ≤ v + N.c2 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.2
  have hdisc : 0 ≤ tR ^ 2 - 4 * pR * nR := by
    have htSq : t0R ^ 2 ≤ tR ^ 2 := by
      nlinarith [mul_nonneg (tR - t0R) (tR + t0R)]
    nlinarith [hoff, htSq]
  have hKsq0 : (N.F.K : ℝ) ^ 2 =
      4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by
    exact_mod_cast N.F.K_sq
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    nlinarith [hKsq0]
  have hH :
      (N.H (N.w + 1) v : ℝ) =
        KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    have h0 := node_H_cast_eq_quadratic N (N.w + 1) v
    dsimp [KR, pR, qR, tR, sR]
    nlinarith [h0]
  let A : ℤ := (N.F.K : ℤ) * ((v : ℤ) + N.c2)
  let D : ℤ := ((v : ℤ) + N.c2) ^ 2 - 4 * (N.F.q : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.q : ℤ)
  let x : ℤ := ((N.w + 1 : ℕ) : ℤ) + N.c1
  have hD : 0 ≤ D := by
    dsimp [D, pR, nR, tR] at hdisc
    exact_mod_cast hdisc
  have hden : 0 < den := by dsimp [den]; omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR] <;> push_cast <;> ring
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR] <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR] <;> push_cast <;> ring
  have hxR : (x : ℝ) = sR := by
    simp [x, sR] <;> push_cast <;> ring
  have hcut' :
      N.w + 1 ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat := by
    simpa [Node.Ufloor, Node.ss, A, D, den] using hcut
  have hIntCut :
      x ≤ floorLinSqrt A D den := by
    have hz := (nat_le_int_toNat_iff (N.w + 1)
      (floorLinSqrt A D den - (N.c1 : ℤ)) (by omega)).mp hcut'
    dsimp [x]
    omega
  have hFloor := floorLinSqrt_spec A D den hD hden
  have hFloorLower := hFloor.1
  rw [hAI, hDI] at hFloorLower
  have hIntCutR : (x : ℝ) ≤ (floorLinSqrt A D den : ℝ) := by
    exact_mod_cast hIntCut
  have hmul :
      2 * pR * sR ≤
        (floorLinSqrt A D den : ℝ) * (den : ℝ) := by
    calc
      2 * pR * sR = (x : ℝ) * (den : ℝ) := by
        rw [hxR, hdenR]
        ring
      _ ≤ (floorLinSqrt A D den : ℝ) * (den : ℝ) :=
        mul_le_mul_of_nonneg_right hIntCutR (by exact_mod_cast (le_of_lt hden))
  have hlower :
      2 * pR * sR ≤ KR * tR - Real.sqrt (tR ^ 2 - 4 * pR * nR) := by
    nlinarith [hFloorLower, hmul]
  have hUnderR :=
    weighted_quadratic_lower_root_implies_under (N.H (N.w + 1) v : ℝ)
      nR pR qR KR tR sR hpR hKsq hdisc hH hlower
  have hUnder : N.H (N.w + 1) v ≤ (n : ℤ) := by
    exact_mod_cast hUnderR
  exact (not_lt_of_ge hUnder) (hRight v hv)



/--
The existing closed terminal-column expression is the whole node-region
sum once the span box and the outside-top boundary are known.
-/
theorem weightedTerminalColumns_eq_regionSpec_of_OffInv_BoxAt'_topOutside
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hBox : BoxAt' n N)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    weightedTerminalColumns n N = Node.weightedRegionSpec n N := by
  apply weightedTerminalColumns_eq_regionSpec_of_Vfloor n N
  · intro u hu v hv
    exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox v hv
  · exact weightedVfloor_le_of_topOutside n N hp hI hTop

/--
The existing closed terminal-row expression is the whole node-region
sum once the span box and the outside-right boundary are known.
-/
theorem weightedTerminalRows_eq_regionSpec_of_OffInv_BoxAt_rightOutside
    (n : ℕ) (N : Node)
    (hq : 0 < N.F.q) (hI : OffInv n N)
    (hBox : BoxAt n N)
    (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    weightedTerminalRows n N = Node.weightedRegionSpec n N := by
  apply weightedTerminalRows_eq_regionSpec_of_Ufloor n N
  · intro v hv u hu
    exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
  · exact weightedUfloor_le_of_rightOutside n N hq hI hRight

end Sladkey
end DirichletDivisor

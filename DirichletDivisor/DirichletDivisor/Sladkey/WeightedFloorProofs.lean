import DirichletDivisor.Sladkey.WeightedTerminalProofs
import DirichletDivisor.Sladkey.SpanLaw

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

private theorem nat_le_int_toNat_iff (m : ℕ) (hm : 1 ≤ m) (z : ℤ) :
    m ≤ z.toNat ↔ (m : ℤ) ≤ z := by
  omega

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
    have hx'R : (floorLinSqrt A disc den : ℝ) + 1 ≤ (x : ℝ) := by
      exact_mod_cast hx'
    have hm :
        ((floorLinSqrt A disc den : ℝ) + 1) * (den : ℝ) ≤
          (x : ℝ) * (den : ℝ) :=
      mul_le_mul_of_nonneg_right hx'R hdenR.le
    linarith [hs.2]
  · intro hx
    have hxR : (x : ℝ) ≤ (floorLinSqrt A disc den : ℝ) := by
      exact_mod_cast hx
    have hm :
        (x : ℝ) * (den : ℝ) ≤
          (floorLinSqrt A disc den : ℝ) * (den : ℝ) :=
      mul_le_mul_of_nonneg_right hxR hdenR.le
    linarith [hs.1]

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
    nlinarith [mul_nonneg (sub_nonneg.mpr ht0t) (by linarith : 0 ≤ t + t0)]
  have hdisc : 0 ≤ t ^ 2 - 4 * p * n := by
    linarith
  have hs0 : 0 ≤ s0 := le_trans hs hss
  have hsSq : s ^ 2 ≤ s0 ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hss) (by linarith : 0 ≤ s0 + s)]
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
      nlinarith [mul_nonneg (sub_nonneg.mpr hle)
        (by linarith [Real.sqrt_nonneg (p * n)] :
          0 ≤ 2 * Real.sqrt (p * n) + t)]
    nlinarith [hsq, hsqrtSq, hoff, htSq]
  have hmul : 2 * K * Real.sqrt (p * n) < K * t := by
    have h := mul_lt_mul_of_pos_left hrootLt hK
    nlinarith
  have hle : 2 * p * s ≤ 2 * K * Real.sqrt (p * n) := by
    nlinarith [hps]
  exact ⟨hdisc, by linarith [hmul, hle, Real.sqrt_nonneg (t ^ 2 - 4 * p * n)]⟩

/-- Square-versus-branch characterization (no `let` variables). -/
private theorem sq_ge_iff_branches (x d : ℝ) (hd : 0 ≤ d) :
    d ≤ x ^ 2 ↔ x ≤ -Real.sqrt d ∨ Real.sqrt d ≤ x := by
  have hs := Real.sq_sqrt hd
  have hs0 := Real.sqrt_nonneg d
  constructor
  · intro h
    by_contra hc
    rw [not_or, not_le, not_le] at hc
    obtain ⟨h1, h2⟩ := hc
    nlinarith [mul_pos (sub_pos.mpr h2)
      (show 0 < x + Real.sqrt d by linarith)]
  · rintro (h | h)
    · nlinarith [mul_nonneg (show 0 ≤ -x - Real.sqrt d by linarith)
        (show 0 ≤ -x + Real.sqrt d by linarith)]
    · nlinarith [mul_nonneg (show 0 ≤ x - Real.sqrt d by linarith)
        (show 0 ≤ x + Real.sqrt d by linarith)]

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
  have hSquare :
      Hval ≤ n ↔ t ^ 2 - 4 * p * n ≤ (K * t - 2 * p * s) ^ 2 := by
    constructor
    · intro h
      have hm : 0 ≤ 4 * p * (n - Hval) :=
        mul_nonneg (by positivity) (by linarith)
      linarith [hcomp]
    · intro h
      by_contra hneg
      have hneg' : n - Hval < 0 := by linarith
      have hmul := mul_neg_of_pos_of_neg (by positivity : 0 < 4 * p) hneg'
      linarith [hcomp]
  have hB := sq_ge_iff_branches (K * t - 2 * p * s) (t ^ 2 - 4 * p * n) hdisc
  have hleft : ¬ K * t - 2 * p * s ≤ -Real.sqrt (t ^ 2 - 4 * p * n) := by
    intro h
    linarith [hupper]
  constructor
  · intro h
    rcases hB.mp (hSquare.mp h) with hbad | hgood
    · exact (hleft hbad).elim
    · linarith
  · intro h
    apply hSquare.mpr
    apply hB.mpr
    right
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
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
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
  have hKNat : 0 < N.F.K := N.F.K_pos
  have hKR : 0 < KR := by
    dsimp [KR]
    exact_mod_cast hKNat
  have hnR : 0 ≤ nR := by positivity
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
  have hBoxZ : (N.F.p : ℤ) * ((N.h : ℤ) + (N.c2 : ℤ)) ^ 2 ≤
      (n : ℤ) * (N.F.K : ℤ) ^ 2 := hBox
  have hbox : pR * s0R ^ 2 ≤ nR * KR ^ 2 := by
    dsimp [pR, nR, KR, s0R]
    exact_mod_cast hBoxZ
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
    show _ ↔ (N.H u v : ℝ) ≤ (n : ℝ)
    constructor <;> intro h <;> exact_mod_cast h
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq hdisc hH hupper
  let A : ℤ := (N.F.K : ℤ) * ((u : ℤ) + N.c1)
  let D : ℤ := ((u : ℤ) + N.c1) ^ 2 - 4 * (N.F.p : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.p : ℤ)
  let x : ℤ := (v : ℤ) + N.c2
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hDR : (0 : ℝ) ≤ (D : ℝ) := by
    rw [hDI]
    exact hdisc
  have hD : 0 ≤ D := by exact_mod_cast hDR
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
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
    nat_le_int_toNat_iff v hv1 _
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
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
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
  have hKNat : 0 < N.F.K := N.F.K_pos
  have hKR : 0 < KR := by
    dsimp [KR]
    exact_mod_cast hKNat
  have hnR : 0 ≤ nR := by positivity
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
  have hBoxZ : (N.F.q : ℤ) * ((N.w : ℤ) + (N.c1 : ℤ)) ^ 2 ≤
      (n : ℤ) * (N.F.K : ℤ) ^ 2 := hBox
  have hbox : pR * s0R ^ 2 ≤ nR * KR ^ 2 := by
    dsimp [pR, nR, KR, s0R]
    exact_mod_cast hBoxZ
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
    show _ ↔ (N.H u v : ℝ) ≤ (n : ℝ)
    constructor <;> intro h <;> exact_mod_cast h
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq hdisc hH hupper
  let A : ℤ := (N.F.K : ℤ) * ((v : ℤ) + N.c2)
  let D : ℤ := ((v : ℤ) + N.c2) ^ 2 - 4 * (N.F.q : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.q : ℤ)
  let x : ℤ := (u : ℤ) + N.c1
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hDR : (0 : ℝ) ≤ (D : ℝ) := by
    rw [hDI]
    exact hdisc
  have hD : 0 ≤ D := by exact_mod_cast hDR
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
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
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) := by
    dsimp [x]
    omega
  have hNat :
      u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) :=
    nat_le_int_toNat_iff u hu1 _
  have hCut :
      u ≤ (N.Ufloor n v).toNat ↔ x ≤ floorLinSqrt A D den := by
    change u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  exact hPoint.trans hCut.symm



/--
The offset invariant and vertical span box put the node's top coordinate
strictly below the upper quadratic root in the first column.
-/
theorem weightedV_upperRoot_of_OffInv_BoxAt'
    (n : ℕ) (N : Node) (hp : 0 < N.F.p)
    (hI : OffInv n N) (hBox : BoxAt' n N) :
    ((N.h : ℝ) + N.c2) <
      ((N.F.K : ℝ) * ((N.c1 : ℝ) + 1) +
        Real.sqrt (((N.c1 : ℝ) + 1) ^ 2 -
          4 * (N.F.p : ℝ) * n)) / (2 * (N.F.p : ℝ)) := by
  let pR : ℝ := (N.F.p : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (N.c1 : ℝ) + 1
  let sR : ℝ := (N.h : ℝ) + N.c2
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hnR : 0 ≤ nR := by positivity
  have ht0 : 0 < tR := by dsimp [tR]; positivity
  have hoff : 4 * pR * nR < tR ^ 2 := by
    dsimp [pR, nR, tR]
    exact_mod_cast hI.1
  have hbox : pR * sR ^ 2 ≤ nR * KR ^ 2 := by
    have hB : (N.F.p : ℤ) * ((N.h : ℤ) + (N.c2 : ℤ)) ^ 2 ≤ (n : ℤ) * (N.F.K : ℤ) ^ 2 := hBox
    dsimp [pR, nR, KR, sR]
    exact_mod_cast hB
  obtain ⟨_, hupper⟩ :=
    weighted_upper_root_excluded pR KR nR tR tR sR sR
      hpR hKR hnR ht0 le_rfl (by positivity) le_rfl hoff hbox
  have hden : 0 < 2 * pR := by positivity
  have hupper' :
      sR < (KR * tR + Real.sqrt (tR ^ 2 - 4 * pR * nR)) / (2 * pR) :=
    (lt_div_iff₀ hden).2 (by linarith [hupper])
  simpa [pR, KR, nR, tR, sR] using hupper'

/--
The symmetric upper-root exclusion for the right edge, from the horizontal
span box and the second offset inequality.
-/
theorem weightedU_upperRoot_of_OffInv_BoxAt
    (n : ℕ) (N : Node) (hq : 0 < N.F.q)
    (hI : OffInv n N) (hBox : BoxAt n N) :
    ((N.w : ℝ) + N.c1) <
      ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) +
        Real.sqrt (((N.c2 : ℝ) + 1) ^ 2 -
          4 * (N.F.q : ℝ) * n)) / (2 * (N.F.q : ℝ)) := by
  let pR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (N.c2 : ℝ) + 1
  let sR : ℝ := (N.w : ℝ) + N.c1
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hq
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hnR : 0 ≤ nR := by positivity
  have ht0 : 0 < tR := by dsimp [tR]; positivity
  have hoff : 4 * pR * nR < tR ^ 2 := by
    dsimp [pR, nR, tR]
    exact_mod_cast hI.2
  have hbox : pR * sR ^ 2 ≤ nR * KR ^ 2 := by
    have hB : (N.F.q : ℤ) * ((N.w : ℤ) + (N.c1 : ℤ)) ^ 2 ≤ (n : ℤ) * (N.F.K : ℤ) ^ 2 := hBox
    dsimp [pR, nR, KR, sR]
    exact_mod_cast hB
  obtain ⟨_, hupper⟩ :=
    weighted_upper_root_excluded pR KR nR tR tR sR sR
      hpR hKR hnR ht0 le_rfl (by positivity) le_rfl hoff hbox
  have hden : 0 < 2 * pR := by positivity
  have hupper' :
      sR < (KR * tR + Real.sqrt (tR ^ 2 - 4 * pR * nR)) / (2 * pR) :=
    (lt_div_iff₀ hden).2 (by linarith [hupper])
  simpa [pR, KR, nR, tR, sR] using hupper'


/--
The lower-root floor is one-sided exact even beyond the node rectangle:
reaching a positive height with Vfloor guarantees that its hyperbola value
is at most n. No span box is needed for this direction.
-/
theorem weightedVfloor_cutoff_implies_under
    (n : ℕ) (N : Node) (u v : ℕ)
    (hu : 1 ≤ u) (hv : 1 ≤ v)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hcut : v ≤ (N.Vfloor n u).toNat) :
    N.H u v ≤ (n : ℤ) := by
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (u : ℝ) + N.c1
  let sR : ℝ := (v : ℝ) + N.c2
  let t0R : ℝ := (N.c1 : ℝ) + 1
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hnR : 0 ≤ nR := by positivity
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c1 + 1 ≤ u + N.c1 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.1
  have htSq : t0R ^ 2 ≤ tR ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr ht0t)
      (by positivity : 0 ≤ tR + t0R)]
  have hdisc : 0 < tR ^ 2 - 4 * pR * nR := by
    linarith
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    exact_mod_cast N.F.K_sq
  have hH :
      (N.H u v : ℝ) = KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    have h0 := node_H_cast_eq_quadratic N u v
    dsimp [KR, pR, qR, tR, sR]
    nlinarith [h0]
  have hCast :
      N.H u v ≤ (n : ℤ) ↔ (N.H u v : ℝ) ≤ nR := by
    show _ ↔ (N.H u v : ℝ) ≤ (n : ℝ)
    constructor <;> intro h <;> exact_mod_cast h
  let A : ℤ := (N.F.K : ℤ) * ((u : ℤ) + N.c1)
  let D : ℤ := ((u : ℤ) + N.c1) ^ 2 -
    4 * (N.F.p : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.p : ℤ)
  let x : ℤ := (v : ℤ) + N.c2
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hDR : (0 : ℝ) ≤ (D : ℝ) := by
    rw [hDI]
    exact le_of_lt hdisc
  have hD : 0 ≤ D := by exact_mod_cast hDR
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
    <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR]
    <;> push_cast <;> ring
  have hxR : (x : ℝ) = sR := by
    simp [x, sR]
    <;> push_cast <;> ring
  have hFloor := floorLinSqrt_le_iff A D den x hD hden
  have hL : (x : ℝ) * (den : ℝ) = 2 * pR * sR := by
    rw [hxR, hdenR]
    ring
  have hFloor' :
      2 * pR * sR ≤ KR * tR - Real.sqrt (tR ^ 2 - 4 * pR * nR) ↔
        x ≤ floorLinSqrt A D den := by
    rw [hL, hAI, hDI] at hFloor
    exact hFloor
  have hShift :
      x ≤ floorLinSqrt A D den ↔
        (v : ℤ) ≤ floorLinSqrt A D den - (N.c2 : ℤ) := by
    dsimp [x]
    omega
  have hNat :
      v ≤ (floorLinSqrt A D den - (N.c2 : ℤ)).toNat ↔
        (v : ℤ) ≤ floorLinSqrt A D den - (N.c2 : ℤ) :=
    nat_le_int_toNat_iff v hv _
  have hCut :
      v ≤ (N.Vfloor n u).toNat ↔ x ≤ floorLinSqrt A D den := by
    change v ≤ (floorLinSqrt A D den - (N.c2 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  have hLower :=
    hFloor'.2 (hCut.mp hcut)
  have hupper :
      2 * pR * sR < KR * tR + Real.sqrt (tR ^ 2 - 4 * pR * nR) := by
    have hsqrt : 0 < Real.sqrt (tR ^ 2 - 4 * pR * nR) :=
      Real.sqrt_pos.2 hdisc
    nlinarith [hLower, hsqrt]
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq (le_of_lt hdisc) hH hupper
  exact hCast.mpr (hQuad.mpr hLower)

/--
The symmetric one-sided cutoff implication for Ufloor, valid beyond the
right edge of the node rectangle.
-/
theorem weightedUfloor_cutoff_implies_under
    (n : ℕ) (N : Node) (u v : ℕ)
    (hu : 1 ≤ u) (hv : 1 ≤ v)
    (hq : 0 < N.F.q) (hI : OffInv n N)
    (hcut : u ≤ (N.Ufloor n v).toNat) :
    N.H u v ≤ (n : ℤ) := by
  let pR : ℝ := (N.F.q : ℝ)
  let qR : ℝ := (N.F.p : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (v : ℝ) + N.c2
  let sR : ℝ := (u : ℝ) + N.c1
  let t0R : ℝ := (N.c2 : ℝ) + 1
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hq
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hnR : 0 ≤ nR := by positivity
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c2 + 1 ≤ v + N.c2 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.2
  have htSq : t0R ^ 2 ≤ tR ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr ht0t)
      (by positivity : 0 ≤ tR + t0R)]
  have hdisc : 0 < tR ^ 2 - 4 * pR * nR := by
    linarith
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    have hNat : N.F.K ^ 2 = 4 * N.F.q * N.F.p + 1 := by
      calc
        N.F.K ^ 2 = 4 * N.F.p * N.F.q + 1 := N.F.K_sq
        _ = 4 * N.F.q * N.F.p + 1 := by ring
    dsimp [KR, pR, qR]
    exact_mod_cast hNat
  have hH :
      (N.H u v : ℝ) = KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    have h0 := node_H_cast_eq_quadratic N u v
    dsimp [KR, pR, qR, tR, sR]
    nlinarith [h0]
  have hCast :
      N.H u v ≤ (n : ℤ) ↔ (N.H u v : ℝ) ≤ nR := by
    show _ ↔ (N.H u v : ℝ) ≤ (n : ℝ)
    constructor <;> intro h <;> exact_mod_cast h
  let A : ℤ := (N.F.K : ℤ) * ((v : ℤ) + N.c2)
  let D : ℤ := ((v : ℤ) + N.c2) ^ 2 -
    4 * (N.F.q : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.q : ℤ)
  let x : ℤ := (u : ℤ) + N.c1
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hDR : (0 : ℝ) ≤ (D : ℝ) := by
    rw [hDI]
    exact le_of_lt hdisc
  have hD : 0 ≤ D := by exact_mod_cast hDR
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
    <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR]
    <;> push_cast <;> ring
  have hxR : (x : ℝ) = sR := by
    simp [x, sR]
    <;> push_cast <;> ring
  have hFloor := floorLinSqrt_le_iff A D den x hD hden
  have hL : (x : ℝ) * (den : ℝ) = 2 * pR * sR := by
    rw [hxR, hdenR]
    ring
  have hFloor' :
      2 * pR * sR ≤ KR * tR - Real.sqrt (tR ^ 2 - 4 * pR * nR) ↔
        x ≤ floorLinSqrt A D den := by
    rw [hL, hAI, hDI] at hFloor
    exact hFloor
  have hShift :
      x ≤ floorLinSqrt A D den ↔
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) := by
    dsimp [x]
    omega
  have hNat :
      u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) :=
    nat_le_int_toNat_iff u hu _
  have hCut :
      u ≤ (N.Ufloor n v).toNat ↔ x ≤ floorLinSqrt A D den := by
    change u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  have hLower :=
    hFloor'.2 (hCut.mp hcut)
  have hupper :
      2 * pR * sR < KR * tR + Real.sqrt (tR ^ 2 - 4 * pR * nR) := by
    have hsqrt : 0 < Real.sqrt (tR ^ 2 - 4 * pR * nR) :=
      Real.sqrt_pos.2 hdisc
    nlinarith [hLower, hsqrt]
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq (le_of_lt hdisc) hH hupper
  exact hCast.mpr (hQuad.mpr hLower)

/-- An excluded top edge forces every Vfloor cutoff to lie in the node. -/
theorem weightedVfloor_bound_of_topOutside
    (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hI : OffInv n N)
    (hOutside : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h := by
  intro u hu
  by_contra hbad
  have hcut : N.h + 1 ≤ (N.Vfloor n u).toNat :=
    Nat.succ_le_of_lt (Nat.lt_of_not_ge hbad)
  have hUnder :=
    weightedVfloor_cutoff_implies_under n N u (N.h + 1)
      (Finset.mem_Icc.mp hu).1 (by omega) hp hI hcut
  have hOut := hOutside u hu
  exact (not_le_of_gt hOut) hUnder

/-- An excluded right edge forces every Ufloor cutoff to lie in the node. -/
theorem weightedUfloor_bound_of_rightOutside
    (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hI : OffInv n N)
    (hOutside : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w := by
  intro v hv
  by_contra hbad
  have hcut : N.w + 1 ≤ (N.Ufloor n v).toNat :=
    Nat.succ_le_of_lt (Nat.lt_of_not_ge hbad)
  have hUnder :=
    weightedUfloor_cutoff_implies_under n N (N.w + 1) v
      (by omega) (Finset.mem_Icc.mp hv).1 hq hI hcut
  have hOut := hOutside v hv
  exact (not_le_of_gt hOut) hUnder




/--
An excluded top boundary selects the lower-root branch of the quadratic
without requiring the vertical span box. The top point itself lies strictly
between the two roots, so every smaller vertical coordinate is below the
upper root as well.
-/
private theorem weighted_upper_root_excluded_of_topOutside
    (p q K n t0 t sTop s : ℝ)
    (hp : 0 < p)
    (ht0 : 0 < t0) (ht0t : t0 ≤ t)
    (hs : 0 ≤ s) (hss : s ≤ sTop)
    (hoff : 4 * p * n < t0 ^ 2)
    (hKsq : K ^ 2 = 4 * p * q + 1)
    (hTop : n < K * t * sTop - q * t ^ 2 - p * sTop ^ 2) :
    0 ≤ t ^ 2 - 4 * p * n ∧
      2 * p * s < K * t + Real.sqrt (t ^ 2 - 4 * p * n) := by
  have ht0le : 0 ≤ t0 := le_of_lt ht0
  have htle : 0 ≤ t := le_trans ht0le ht0t
  have htSq : t0 ^ 2 ≤ t ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr ht0t) (add_nonneg ht0le htle)]
  have hdisc : 0 ≤ t ^ 2 - 4 * p * n := by
    nlinarith
  have hcomp :
      (K * t - 2 * p * sTop) ^ 2 - (t ^ 2 - 4 * p * n) =
        4 * p * (n - (K * t * sTop - q * t ^ 2 - p * sTop ^ 2)) := by
    calc
      (K * t - 2 * p * sTop) ^ 2 - (t ^ 2 - 4 * p * n) =
          (K ^ 2 - 1) * t ^ 2 - 4 * p * K * t * sTop +
            4 * p ^ 2 * sTop ^ 2 + 4 * p * n := by ring
      _ = 4 * p * (n - (K * t * sTop - q * t ^ 2 - p * sTop ^ 2)) := by
        rw [show K ^ 2 - 1 = 4 * p * q by nlinarith [hKsq]]
        ring
  have hprod :
      4 * p * (n - (K * t * sTop - q * t ^ 2 - p * sTop ^ 2)) < 0 := by
    apply mul_neg_of_pos_of_neg
    · positivity
    · linarith
  have hdiff :
      (K * t - 2 * p * sTop) ^ 2 - (t ^ 2 - 4 * p * n) < 0 := by
    rw [hcomp]
    exact hprod
  have hneg :
      (K * t - 2 * p * sTop) ^ 2 < t ^ 2 - 4 * p * n := by
    linarith
  have hsqrtSq :
      (Real.sqrt (t ^ 2 - 4 * p * n)) ^ 2 = t ^ 2 - 4 * p * n :=
    Real.sq_sqrt hdisc
  have hsqrtNonneg : 0 ≤ Real.sqrt (t ^ 2 - 4 * p * n) :=
    Real.sqrt_nonneg _
  have hleft :
      -Real.sqrt (t ^ 2 - 4 * p * n) < K * t - 2 * p * sTop := by
    by_contra hbad
    have hle : K * t - 2 * p * sTop ≤
        -Real.sqrt (t ^ 2 - 4 * p * n) := le_of_not_gt hbad
    have hmul :
        0 ≤ (-(K * t - 2 * p * sTop) -
          Real.sqrt (t ^ 2 - 4 * p * n)) *
          (-(K * t - 2 * p * sTop) +
          Real.sqrt (t ^ 2 - 4 * p * n)) := by
      apply mul_nonneg <;> linarith
    nlinarith [hmul, hneg, hsqrtSq]
  have hupperTop :
      2 * p * sTop < K * t + Real.sqrt (t ^ 2 - 4 * p * n) := by
    linarith
  have hmul : 2 * p * s ≤ 2 * p * sTop :=
    mul_le_mul_of_nonneg_left hss (by positivity)
  exact ⟨hdisc, lt_of_le_of_lt hmul hupperTop⟩

/--
The top-edge boundary gives the exact Vfloor cutoff in each column using
only OffInv. This is the boundary-based alternative to the vertical span box.
-/
theorem weightedVfloor_iff_of_OffInv_topOutside
    (n : ℕ) (N : Node) (u : ℕ)
    (hu : u ∈ Finset.Icc (1 : ℕ) N.w)
    (hp : 0 < N.F.p)
    (hI : OffInv n N)
    (hTop : (n : ℤ) < N.H u (N.h + 1)) :
    ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
  intro v hv
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (u : ℝ) + N.c1
  let sR : ℝ := (v : ℝ) + N.c2
  let t0R : ℝ := (N.c1 : ℝ) + 1
  let sTopR : ℝ := ((N.h + 1 : ℕ) : ℝ) + N.c2
  have hpR : 0 < pR := by
    dsimp [pR]
    exact_mod_cast hp
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c1 + 1 ≤ u + N.c1 by omega)
  have hs : 0 ≤ sR := by positivity
  have hss : sR ≤ sTopR := by
    dsimp [sR, sTopR]
    exact_mod_cast (show v + N.c2 ≤ N.h + 1 + N.c2 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.1
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    exact_mod_cast N.F.K_sq
  have hTopCast : nR < (N.H u (N.h + 1) : ℝ) := by
    dsimp [nR]
    exact_mod_cast hTop
  have hTopQuad :
      nR < KR * tR * sTopR - qR * tR ^ 2 - pR * sTopR ^ 2 := by
    rw [node_H_cast_eq_quadratic N u (N.h + 1)] at hTopCast
    simpa [pR, qR, KR, tR, sTopR, nR] using hTopCast
  obtain ⟨hdisc, hupper⟩ :=
    weighted_upper_root_excluded_of_topOutside pR qR KR nR t0R tR
      sTopR sR hpR ht0 ht0t hs hss hoff hKsq hTopQuad
  have hH :
      (N.H u v : ℝ) = KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    simpa [pR, qR, KR, tR, sR] using node_H_cast_eq_quadratic N u v
  have hCast :
      N.H u v ≤ (n : ℤ) ↔ (N.H u v : ℝ) ≤ nR := by
    show _ ↔ (N.H u v : ℝ) ≤ (n : ℝ)
    constructor <;> intro h <;> exact_mod_cast h
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq hdisc hH hupper
  let A : ℤ := (N.F.K : ℤ) * ((u : ℤ) + N.c1)
  let D : ℤ := ((u : ℤ) + N.c1) ^ 2 - 4 * (N.F.p : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.p : ℤ)
  let x : ℤ := (v : ℤ) + N.c2
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hDR : (0 : ℝ) ≤ (D : ℝ) := by
    rw [hDI]
    exact hdisc
  have hD : 0 ≤ D := by exact_mod_cast hDR
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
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
    nat_le_int_toNat_iff v hv1 _
  have hCut :
      v ≤ (N.Vfloor n u).toNat ↔ x ≤ floorLinSqrt A D den := by
    change v ≤ (floorLinSqrt A D den - (N.c2 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  exact hPoint.trans hCut.symm

/--
The right-edge boundary gives the exact Ufloor cutoff in each row using
only OffInv. This is the boundary-based alternative to the horizontal span box.
-/
theorem weightedUfloor_iff_of_OffInv_rightOutside
    (n : ℕ) (N : Node) (v : ℕ)
    (hv : v ∈ Finset.Icc (1 : ℕ) N.h)
    (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hRight : (n : ℤ) < N.H (N.w + 1) v) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
  intro u hu
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  let pR : ℝ := (N.F.q : ℝ)
  let qR : ℝ := (N.F.p : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let nR : ℝ := (n : ℝ)
  let tR : ℝ := (v : ℝ) + N.c2
  let sR : ℝ := (u : ℝ) + N.c1
  let t0R : ℝ := (N.c2 : ℝ) + 1
  let sTopR : ℝ := ((N.w + 1 : ℕ) : ℝ) + N.c1
  have hpR : 0 < pR := by
    dsimp [pR]
    exact_mod_cast hq
  have ht0 : 0 < t0R := by positivity
  have ht0t : t0R ≤ tR := by
    dsimp [t0R, tR]
    exact_mod_cast (show N.c2 + 1 ≤ v + N.c2 by omega)
  have hs : 0 ≤ sR := by positivity
  have hss : sR ≤ sTopR := by
    dsimp [sR, sTopR]
    exact_mod_cast (show u + N.c1 ≤ N.w + 1 + N.c1 by omega)
  have hoff : 4 * pR * nR < t0R ^ 2 := by
    dsimp [pR, nR, t0R]
    exact_mod_cast hI.2
  have hKsq0 : (N.F.K : ℝ) ^ 2 =
      4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by
    exact_mod_cast N.F.K_sq
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    nlinarith [hKsq0]
  have hRightCast : nR < (N.H (N.w + 1) v : ℝ) := by
    dsimp [nR]
    exact_mod_cast hRight
  have hRightQuad :
      nR < KR * tR * sTopR - qR * tR ^ 2 - pR * sTopR ^ 2 := by
    have h0 := node_H_cast_eq_quadratic N (N.w + 1) v
    rw [h0] at hRightCast
    dsimp [pR, qR, KR, tR, sTopR, nR]
    nlinarith [hRightCast]
  obtain ⟨hdisc, hupper⟩ :=
    weighted_upper_root_excluded_of_topOutside pR qR KR nR t0R tR
      sTopR sR hpR ht0 ht0t hs hss hoff hKsq hRightQuad
  have hH :
      (N.H u v : ℝ) = KR * tR * sR - qR * tR ^ 2 - pR * sR ^ 2 := by
    have h0 := node_H_cast_eq_quadratic N u v
    dsimp [KR, pR, qR, tR, sR]
    nlinarith [h0]
  have hCast :
      N.H u v ≤ (n : ℤ) ↔ (N.H u v : ℝ) ≤ nR := by
    show _ ↔ (N.H u v : ℝ) ≤ (n : ℝ)
    constructor <;> intro h <;> exact_mod_cast h
  have hQuad :=
    weighted_quadratic_lower_root (N.H u v : ℝ) nR pR qR KR tR sR
      hpR hKsq hdisc hH hupper
  let A : ℤ := (N.F.K : ℤ) * ((v : ℤ) + N.c2)
  let D : ℤ := ((v : ℤ) + N.c2) ^ 2 - 4 * (N.F.q : ℤ) * (n : ℤ)
  let den : ℤ := 2 * (N.F.q : ℤ)
  let x : ℤ := (u : ℤ) + N.c1
  have hDI : (D : ℝ) = tR ^ 2 - 4 * pR * nR := by
    simp [D, tR, pR, nR]
    <;> push_cast <;> ring
  have hDR : (0 : ℝ) ≤ (D : ℝ) := by
    rw [hDI]
    exact hdisc
  have hD : 0 ≤ D := by exact_mod_cast hDR
  have hden : 0 < den := by
    dsimp [den]
    omega
  have hAI : (A : ℝ) = KR * tR := by
    simp [A, KR, tR]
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
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) := by
    dsimp [x]
    omega
  have hNat :
      u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔
        (u : ℤ) ≤ floorLinSqrt A D den - (N.c1 : ℤ) :=
    nat_le_int_toNat_iff u hu1 _
  have hCut :
      u ≤ (N.Ufloor n v).toNat ↔ x ≤ floorLinSqrt A D den := by
    change u ≤ (floorLinSqrt A D den - (N.c1 : ℤ)).toNat ↔ _
    exact hNat.trans hShift.symm
  exact hPoint.trans hCut.symm

/--
A full top boundary characterizes all vertical cutoffs and bounds them by
the node height, giving an exact terminal-column formula without a vertical box.
-/
theorem weightedTerminalColumns_eq_regionSpec_of_topOutside
    (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hI : OffInv n N)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1)) :
    weightedTerminalColumns n N = Node.weightedRegionSpec n N := by
  have hVbound := weightedVfloor_bound_of_topOutside n N hp hI hTop
  have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
    intro u hu v hv
    exact weightedVfloor_iff_of_OffInv_topOutside n N u hu hp hI (hTop u hu) v hv
  exact weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound

/--
A full right boundary characterizes all horizontal cutoffs and bounds them
by the node width, giving an exact terminal-row formula without a horizontal box.
-/
theorem weightedTerminalRows_eq_regionSpec_of_rightOutside
    (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hI : OffInv n N)
    (hRight : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (n : ℤ) < N.H (N.w + 1) v) :
    weightedTerminalRows n N = Node.weightedRegionSpec n N := by
  have hUbound := weightedUfloor_bound_of_rightOutside n N hq hI hRight
  have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
    intro v hv u hu
    exact weightedUfloor_iff_of_OffInv_rightOutside n N v hv hq hI (hRight v hv) u hu
  exact weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound


end Sladkey
end DirichletDivisor

import DirichletDivisor.Sladkey.Prop5Core
import DirichletDivisor.Sladkey.LeftSpine
import DirichletDivisor.Sladkey.RightSpine
import DirichletDivisor.Sladkey.SpineStripSurvivalWide
import DirichletDivisor.Sladkey.WeightedSpineEntryBounds
import DirichletDivisor.Sladkey.WeightedTop
import DirichletDivisor.Sladkey.WeightedBranchBoundary
import DirichletDivisor.Sladkey.WeightedFloorProofs
import DirichletDivisor.Sladkey.WeightedTerminalProofs
import DirichletDivisor.Sladkey.WeightedDiagonalGeometry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Algebraic identity behind every tangent comparison. -/
private theorem tangent_sq_identity
    (p D n A t r : ℝ) (hA2 : A ^ 2 = 4 * p * D + 1)
    (hr : r ^ 2 = t ^ 2 - 4 * p * n) :
    t ^ 2 - (A * r) ^ 2 = 4 * p * (A ^ 2 * n - D * t ^ 2) := by
  linear_combination (-(A ^ 2)) * hr + (-(t ^ 2)) * hA2

private theorem root_mul_le_of_tangent
    (p D n A t r : ℝ) (hp : 0 < p) (hA : 0 < A) (hr0 : 0 ≤ r)
    (hA2 : A ^ 2 = 4 * p * D + 1) (hr : r ^ 2 = t ^ 2 - 4 * p * n)
    (hT : D * t ^ 2 ≤ A ^ 2 * n) (ht : 0 < t) : A * r ≤ t := by
  have hid := tangent_sq_identity p D n A t r hA2 hr
  have hnn : 0 ≤ 4 * p * (A ^ 2 * n - D * t ^ 2) :=
    mul_nonneg (by linarith) (by linarith)
  have hsq : (A * r) ^ 2 ≤ t ^ 2 := by linarith
  by_contra h
  push_neg at h
  nlinarith [mul_self_lt_mul_self ht.le h]

private theorem le_root_mul_of_tangent
    (p D n A t r : ℝ) (hp : 0 < p) (hA : 0 < A) (hr0 : 0 ≤ r)
    (hA2 : A ^ 2 = 4 * p * D + 1) (hr : r ^ 2 = t ^ 2 - 4 * p * n)
    (hT : A ^ 2 * n ≤ D * t ^ 2) : t ≤ A * r := by
  have hid := tangent_sq_identity p D n A t r hA2 hr
  have hnn : 0 ≤ 4 * p * (D * t ^ 2 - A ^ 2 * n) :=
    mul_nonneg (by linarith) (by linarith)
  have hsq : t ^ 2 ≤ (A * r) ^ 2 := by nlinarith
  by_contra h
  push_neg at h
  nlinarith [mul_self_lt_mul_self (mul_nonneg hA.le hr0) h]

private theorem lt_root_mul_of_tangent_lt
    (p D n A t r : ℝ) (hp : 0 < p) (hA : 0 < A) (hr0 : 0 ≤ r)
    (hA2 : A ^ 2 = 4 * p * D + 1) (hr : r ^ 2 = t ^ 2 - 4 * p * n)
    (hT : A ^ 2 * n < D * t ^ 2) : t < A * r := by
  have hid := tangent_sq_identity p D n A t r hA2 hr
  have hneg : 4 * p * (A ^ 2 * n - D * t ^ 2) < 0 :=
    mul_neg_of_pos_of_neg (by linarith) (by linarith)
  have hsq : t ^ 2 < (A * r) ^ 2 := by linarith
  by_contra h
  push_neg at h
  nlinarith [mul_self_le_mul_self (mul_nonneg hA.le hr0) h]

private theorem tangent_bound_of_le (n : ℕ) (N : Node) (u u' : ℕ) (hu : u ≤ u')
    (h : (N.F.D : ℝ) * ((u' : ℝ) + N.c1) ^ 2 ≤
      ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n) :
    (N.F.D : ℝ) * ((u : ℝ) + N.c1) ^ 2 ≤
      ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n := by
  have hle : (u : ℝ) + N.c1 ≤ (u' : ℝ) + N.c1 := by
    have : (u : ℝ) ≤ u' := by exact_mod_cast hu
    linarith
  have h0 : (0 : ℝ) ≤ (u : ℝ) + N.c1 := by positivity
  have hsq : ((u : ℝ) + N.c1) ^ 2 ≤ ((u' : ℝ) + N.c1) ^ 2 := by
    nlinarith [mul_self_le_mul_self h0 hle]
  have hD : (0 : ℝ) ≤ (N.F.D : ℝ) := by positivity
  exact le_trans (mul_le_mul_of_nonneg_left hsq hD) h

private theorem floorLinSqrt_shift_ge
    (A1 d1 A2 d2 den k : ℤ)
    (hd1 : 0 ≤ d1) (hd2 : 0 ≤ d2) (hden : 0 < den)
    (hreal :
      (A1 : ℝ) - Real.sqrt (d1 : ℝ) ≥
        (A2 : ℝ) - Real.sqrt (d2 : ℝ) + (k : ℝ) * den) :
    floorLinSqrt A1 d1 den ≥ floorLinSqrt A2 d2 den + k := by
  have hs1 := floorLinSqrt_spec A1 d1 den hd1 hden
  have hs2 := floorLinSqrt_spec A2 d2 den hd2 hden
  have hdenR : (0 : ℝ) < (den : ℝ) := by exact_mod_cast hden
  by_contra hnot
  have hInt :
      floorLinSqrt A1 d1 den + 1 ≤ floorLinSqrt A2 d2 den + k := by
    omega
  have hIntR :
      (floorLinSqrt A1 d1 den : ℝ) + 1 ≤
        (floorLinSqrt A2 d2 den : ℝ) + k := by
    exact_mod_cast hInt
  have hMul :
      ((floorLinSqrt A1 d1 den : ℝ) + 1) * (den : ℝ) ≤
        ((floorLinSqrt A2 d2 den : ℝ) + k) * (den : ℝ) :=
    mul_le_mul_of_nonneg_right hIntR hdenR.le
  have hLower :
      ((floorLinSqrt A2 d2 den : ℝ) + k) * (den : ℝ) +
          Real.sqrt (d1 : ℝ) ≤ (A1 : ℝ) := by
    nlinarith [hs2.1, hreal]
  have hUpper := hs1.2
  nlinarith

/--
The lower quadratic root decreases at least with slope -1 before the
horizontal tangent. In exact form, the lower-root value at t1 is at least
the value at t2 plus (t2-t1), whenever t1≤t2 and t2 is before the tangent.
-/
private theorem lowerRoot_shift_real
    (p K D n t1 t2 : ℝ)
    (hp : 0 < p) (hK : 0 < K) (hD : 0 < D) (hn : 0 ≤ n)
    (hA2 : (K + 2 * p) ^ 2 = 4 * p * D + 1)
    (ht1 : 0 < t1) (ht12 : t1 ≤ t2)
    (hd1 : 0 < t1 ^ 2 - 4 * p * n)
    (hd2 : 0 < t2 ^ 2 - 4 * p * n)
    (hTang : D * t2 ^ 2 ≤ (K + 2 * p) ^ 2 * n) :
    K * t1 - Real.sqrt (t1 ^ 2 - 4 * p * n) ≥
      K * t2 - Real.sqrt (t2 ^ 2 - 4 * p * n) +
        2 * p * (t2 - t1) := by
  obtain ⟨A, hAd⟩ : ∃ A : ℝ, A = K + 2 * p := ⟨_, rfl⟩
  have hA : 0 < A := by rw [hAd]; positivity
  have hA2' : A ^ 2 = 4 * p * D + 1 := by rw [hAd]; exact hA2
  have hTang2 : D * t2 ^ 2 ≤ A ^ 2 * n := by rw [hAd]; exact hTang
  have ht2 : 0 < t2 := lt_of_lt_of_le ht1 ht12
  have htSq : t1 ^ 2 ≤ t2 ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr ht12) (by linarith : (0 : ℝ) ≤ t2 + t1)]
  have hTang1 : D * t1 ^ 2 ≤ A ^ 2 * n :=
    le_trans (mul_le_mul_of_nonneg_left htSq hD.le) hTang2
  obtain ⟨r1, hr1d⟩ : ∃ r : ℝ, r = Real.sqrt (t1 ^ 2 - 4 * p * n) := ⟨_, rfl⟩
  obtain ⟨r2, hr2d⟩ : ∃ r : ℝ, r = Real.sqrt (t2 ^ 2 - 4 * p * n) := ⟨_, rfl⟩
  have hr1sq : r1 ^ 2 = t1 ^ 2 - 4 * p * n := by
    rw [hr1d]; exact Real.sq_sqrt hd1.le
  have hr2sq : r2 ^ 2 = t2 ^ 2 - 4 * p * n := by
    rw [hr2d]; exact Real.sq_sqrt hd2.le
  have hr1pos : 0 < r1 := by rw [hr1d]; exact Real.sqrt_pos.2 hd1
  have hr2pos : 0 < r2 := by rw [hr2d]; exact Real.sqrt_pos.2 hd2
  have hroot1 := root_mul_le_of_tangent p D n A t1 r1 hp hA hr1pos.le hA2' hr1sq hTang1 ht1
  have hroot2 := root_mul_le_of_tangent p D n A t2 r2 hp hA hr2pos.le hA2' hr2sq hTang2 ht2
  have hsum : A * (r1 + r2) ≤ t1 + t2 := by nlinarith [hroot1, hroot2]
  have hconj : (r2 - r1) * (r2 + r1) = (t2 - t1) * (t1 + t2) := by
    have h : (r2 - r1) * (r2 + r1) = r2 ^ 2 - r1 ^ 2 := by ring
    rw [h, hr1sq, hr2sq]; ring
  have hmul := mul_le_mul_of_nonneg_left hsum (sub_nonneg.mpr ht12)
  have hgapmul : A * (t2 - t1) * (r2 + r1) ≤ (r2 - r1) * (r2 + r1) := by
    calc A * (t2 - t1) * (r2 + r1)
        = (t2 - t1) * (A * (r1 + r2)) := by ring
      _ ≤ (t2 - t1) * (t1 + t2) := hmul
      _ = (r2 - r1) * (r2 + r1) := hconj.symm
  have hgap : A * (t2 - t1) ≤ r2 - r1 :=
    le_of_mul_le_mul_right hgapmul (add_pos hr2pos hr1pos)
  rw [hAd] at hgap
  rw [← hr1d, ← hr2d]
  nlinarith [hgap]

/--
For any columns up to the tangent column, the shifted cutoff
u + Vfloor(u) is nonincreasing. This is the integer-floor form of
d/du (u + lowerRoot(u)) ≤ 0.
-/
theorem weightedVfloor_shift_antitone_of_tangent
    (n : ℕ) (N : Node) (u1 u2 : ℕ)
    (hu1 : 1 ≤ u1) (hu12 : u1 ≤ u2)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hTang :
      (N.F.D : ℝ) * ((u2 : ℝ) + N.c1) ^ 2 ≤
        ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n) :
    N.Vfloor n u1 + (u1 : ℤ) ≥
      N.Vfloor n u2 + (u2 : ℤ) := by
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let DR : ℝ := (N.F.D : ℝ)
  let nR : ℝ := (n : ℝ)
  let t1 : ℝ := (u1 : ℝ) + N.c1
  let t2 : ℝ := (u2 : ℝ) + N.c1
  let den : ℤ := 2 * (N.F.p : ℤ)
  let A1 : ℤ := (N.F.K : ℤ) * ((u1 : ℤ) + N.c1)
  let A2 : ℤ := (N.F.K : ℤ) * ((u2 : ℤ) + N.c1)
  let d1 : ℤ := ((u1 : ℤ) + N.c1) ^ 2 -
      4 * (N.F.p : ℤ) * (n : ℤ)
  let d2 : ℤ := ((u2 : ℤ) + N.c1) ^ 2 -
      4 * (N.F.p : ℤ) * (n : ℤ)
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hDR : 0 < DR := by
    have hDn : 0 < N.F.D := by
      have hDe := N.F.D_eq
      have hK := N.F.K_pos
      omega
    dsimp [DR]
    exact_mod_cast hDn
  have hnR : 0 ≤ nR := by positivity
  have ht1 : 0 < t1 := by
    dsimp [t1]
    positivity
  have ht12 : t1 ≤ t2 := by
    dsimp [t1, t2]
    exact_mod_cast (show u1 + N.c1 ≤ u2 + N.c1 by omega)
  have hd1 : 0 < t1 ^ 2 - 4 * pR * nR := by
    have hoffR : 4 * pR * nR < ((N.c1 : ℝ) + 1) ^ 2 := by
      have h := hI.1
      dsimp [pR, nR]
      exact_mod_cast h
    have h1R : (1 : ℝ) ≤ u1 := by exact_mod_cast hu1
    have hle : (N.c1 : ℝ) + 1 ≤ t1 := by dsimp [t1]; linarith
    have h0 : (0 : ℝ) ≤ (N.c1 : ℝ) + 1 := by positivity
    nlinarith [mul_self_le_mul_self h0 hle]
  have hd2 : 0 < t2 ^ 2 - 4 * pR * nR := by
    have hoffR : 4 * pR * nR < ((N.c1 : ℝ) + 1) ^ 2 := by
      have h := hI.1
      dsimp [pR, nR]
      exact_mod_cast h
    have h1R : (1 : ℝ) ≤ u2 := by exact_mod_cast (le_trans hu1 hu12)
    have hle : (N.c1 : ℝ) + 1 ≤ t2 := by dsimp [t2]; linarith
    have h0 : (0 : ℝ) ≤ (N.c1 : ℝ) + 1 := by positivity
    nlinarith [mul_self_le_mul_self h0 hle]
  have hKsq : (KR + 2 * pR) ^ 2 = 4 * pR * DR + 1 := by
    have hk : (N.F.K : ℝ) ^ 2 =
        4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by exact_mod_cast N.F.K_sq
    have hd : (N.F.D : ℝ) =
        (N.F.p : ℝ) + (N.F.q : ℝ) + (N.F.K : ℝ) := by
      exact_mod_cast N.F.D_eq
    dsimp [KR, pR, DR]
    nlinarith [hk, hd]
  have hReal :=
    lowerRoot_shift_real pR KR DR nR t1 t2 hpR hKR hDR hnR
      hKsq ht1 ht12 hd1 hd2 (by simpa [DR, KR, pR, nR, t2] using hTang)
  have hDen : 0 < den := by
    dsimp [den]
    omega
  have hd1Z : 0 ≤ d1 := by
    have h := hd1
    dsimp [d1, pR, nR, t1] at *
    exact_mod_cast (le_of_lt h)
  have hd2Z : 0 ≤ d2 := by
    have h := hd2
    dsimp [d2, pR, nR, t2] at *
    exact_mod_cast (le_of_lt h)
  have hA1R : (A1 : ℝ) = KR * t1 := by
    simp [A1, KR, t1] <;> push_cast <;> ring
  have hA2R : (A2 : ℝ) = KR * t2 := by
    simp [A2, KR, t2] <;> push_cast <;> ring
  have hd1R : (d1 : ℝ) = t1 ^ 2 - 4 * pR * nR := by
    simp [d1, t1, pR, nR] <;> push_cast <;> ring
  have hd2R : (d2 : ℝ) = t2 ^ 2 - 4 * pR * nR := by
    simp [d2, t2, pR, nR] <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR] <;> push_cast <;> ring
  let k : ℕ := u2 - u1
  have hk : u1 + k = u2 := by
    dsimp [k]
    omega
  have hkR : (k : ℝ) = t2 - t1 := by
    have hcast : (u1 : ℝ) + k = u2 := by exact_mod_cast hk
    dsimp [t1, t2]
    linarith
  have hShiftR :
      (A1 : ℝ) - Real.sqrt (d1 : ℝ) ≥
        (A2 : ℝ) - Real.sqrt (d2 : ℝ) + (k : ℝ) * (den : ℝ) := by
    rw [hA1R, hA2R, hd1R, hd2R, hdenR, hkR]
    linarith [hReal]
  have hFloor :
      floorLinSqrt A1 d1 den ≥ floorLinSqrt A2 d2 den + k :=
    floorLinSqrt_shift_ge A1 d1 A2 d2 den k hd1Z hd2Z hDen hShiftR
  have hGoal :
      floorLinSqrt A1 d1 den + (u1 : ℤ) ≥
        floorLinSqrt A2 d2 den + (u2 : ℤ) := by
    rw [← hk]
    omega
  change floorLinSqrt A1 d1 den - (N.c2 : ℤ) + (u1 : ℤ) ≥
      floorLinSqrt A2 d2 den - (N.c2 : ℤ) + (u2 : ℤ)
  omega

/--
The u4Raw square-root choice places every column up to u4 on or before
the horizontal tangent.
-/
theorem weightedU4Raw_tangent_bound
    (n : ℕ) (N : Node) (u : ℕ)
    (hu : u + N.c1 ≤ N.u4Raw n) :
    (N.F.D : ℝ) * ((u : ℝ) + N.c1) ^ 2 ≤
      ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n := by
  have hroot :
      (Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D)) ^ 2 ≤
        (N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D :=
    Nat.sqrt_le' _
  have hdiv :
      (N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D * N.F.D ≤
        (N.F.K + 2 * N.F.p) ^ 2 * n :=
    Nat.div_mul_le_self _ _
  have hraw :
      N.F.D * (N.u4Raw n) ^ 2 ≤ (N.F.K + 2 * N.F.p) ^ 2 * n := by
    unfold Node.u4Raw
    calc
      N.F.D * (Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D)) ^ 2 ≤
          N.F.D * ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) :=
        Nat.mul_le_mul_left _ hroot
      _ = ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) * N.F.D := by ring
      _ ≤ (N.F.K + 2 * N.F.p) ^ 2 * n := hdiv
  have hpow := Nat.pow_le_pow_left hu 2
  have hmul := Nat.mul_le_mul_left N.F.D hpow
  have hfinal :
      N.F.D * (u + N.c1) ^ 2 ≤ (N.F.K + 2 * N.F.p) ^ 2 * n :=
    le_trans hmul hraw
  exact_mod_cast hfinal



private theorem weighted_nat_le_toNat_iff
    (m : ℕ) (hm : 1 ≤ m) (z : ℤ) :
    m ≤ z.toNat ↔ (m : ℤ) ≤ z := by
  omega

/--
The entire left branch triangle is feasible from the tangent cutoff alone.
The key comparison is between the two lower-root values after adding their
column indices; no diagonal-vertex slack hypothesis is needed.
-/
theorem weightedPolyLeft_of_tangent
    (n : ℕ) (N : Node) (u4 v4 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4)
    (hv6h : u4 + v4 ≤ N.h) (hu4w : u4 ≤ N.w)
    (hRaw : u4 + N.c1 ≤ N.u4Raw n)
    (hV4 : (N.Vfloor n u4).toNat = v4)
    (hp : 0 < N.F.p) (hI : OffInv n N) (hBox : BoxAt' n N) :
    ∀ u ∈ Finset.Icc (1 : ℕ) u4,
      ∀ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
        N.H u v ≤ (n : ℤ) := by
  intro u hu v hv
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have hu4u : u ≤ u4 := (Finset.mem_Icc.mp hu).2
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hv2 : v ≤ u4 + v4 - u := (Finset.mem_Icc.mp hv).2
  have huMem : u ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨hu1, le_trans hu4u hu4w⟩
  have hvLe : v ≤ N.h := by omega
  have hvMem : v ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨(Finset.mem_Icc.mp hv).1, hvLe⟩
  have hViff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u huMem hp hI hBox
  have hTang := weightedU4Raw_tangent_bound n N u4 hRaw
  have hShift :=
    weightedVfloor_shift_antitone_of_tangent n N u u4 hu1 hu4u hp hI hTang
  have hFloor4 : N.Vfloor n u4 = (v4 : ℤ) := by
    change (N.Vfloor n u4).toNat = v4 at hV4
    omega
  have hcutInt : (v : ℤ) ≤ N.Vfloor n u := by
    rw [hFloor4] at hShift
    have hv' := (Finset.mem_Icc.mp hv).2
    omega
  have hcut :=
    (weighted_nat_le_toNat_iff v hv1 (N.Vfloor n u)).2 hcutInt
  exact (hViff v hvMem).mpr hcut




/-- The next integer after u4Raw lies strictly beyond the real tangent. -/
private theorem u4Raw_succ_tangent_lower
    (n : ℕ) (N : Node) :
    (N.F.K + 2 * N.F.p) ^ 2 * n <
      N.F.D * (N.u4Raw n + 1) ^ 2 := by
  have hD : 0 < N.F.D := by
    have h := N.F.D_eq
    have hK := N.F.K_pos
    omega
  have hsqrt :
      (N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D <
        (Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) + 1) ^ 2 := by
    have h : (N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D <
        (Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) + 1) *
          (Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) + 1) :=
      Nat.lt_succ_sqrt _
    exact lt_of_lt_of_eq h (by ring)
  have hdiv :
      (N.F.K + 2 * N.F.p) ^ 2 * n <
        N.F.D * ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D + 1) :=
    Nat.lt_mul_div_succ _ hD
  have hqle :
      (N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D + 1 ≤
        (N.u4Raw n + 1) ^ 2 := by
    dsimp [Node.u4Raw]
    omega
  exact lt_of_lt_of_le hdiv (Nat.mul_le_mul_left _ hqle)

/--
At the first column after u4, the lower-root cutoff lies below the right
tangent ray. This proves the right polygon's discrete diagonal-vertex bound.
-/
theorem weightedRightPolyVertex_of_u4Raw
    (n : ℕ) (N : Node) (u4 v5 : ℕ)
    (hu4raw : u4 + N.c1 = N.u4Raw n)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hv5 : 0 < v5) (hp : 0 < N.F.p)
    (hI : OffInv n N) :
    ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
        ((u4 + 1 + v5 : ℕ) : ℤ) +
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
        ((N.c1 : ℤ) + N.c2) ≤
      2 * (N.F.D : ℤ) * (((u4 + 1 : ℕ) : ℤ) + N.c1) := by
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let DR : ℝ := (N.F.D : ℝ)
  let A : ℝ := KR + 2 * pR
  let B : ℝ := KR + 2 * qR
  let nR : ℝ := (n : ℝ)
  let t : ℝ := ((u4 + 1 : ℕ) : ℝ) + N.c1
  let s : ℝ := (v5 : ℝ) + N.c2
  let den : ℤ := 2 * (N.F.p : ℤ)
  let radA : ℤ := (N.F.K : ℤ) * (((u4 + 1 : ℕ) : ℤ) + N.c1)
  let radD : ℤ :=
    (((u4 + 1 : ℕ) : ℤ) + N.c1) ^ 2 -
      4 * (N.F.p : ℤ) * (n : ℤ)
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hDR : 0 < DR := by
    have hDn : 0 < N.F.D := by
      have hDe := N.F.D_eq
      have hK := N.F.K_pos
      omega
    dsimp [DR]
    exact_mod_cast hDn
  have hA : 0 < A := by dsimp [A]; positivity
  have hKsq : KR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [KR, pR, qR]
    exact_mod_cast N.F.K_sq
  have hDeq : DR = pR + qR + KR := by
    dsimp [DR, pR, qR, KR]
    exact_mod_cast N.F.D_eq
  have hA2 : A ^ 2 = 4 * pR * DR + 1 := by
    dsimp [A]
    nlinarith [hKsq, hDeq]
  have htpos : 0 < t := by dsimp [t]; positivity
  have hnatEq : u4 + 1 + N.c1 = N.u4Raw n + 1 := by omega
  have hRawLower := u4Raw_succ_tangent_lower n N
  have hRawReal :
      A ^ 2 * nR < DR * t ^ 2 := by
    have hcast :
        ((N.F.K + 2 * N.F.p) ^ 2 * n : ℝ) <
          (N.F.D : ℝ) * ((N.u4Raw n + 1 : ℕ) : ℝ) ^ 2 := by
      exact_mod_cast hRawLower
    have htEq : ((N.u4Raw n + 1 : ℕ) : ℝ) = t := by
      dsimp [t]
      exact_mod_cast hnatEq.symm
    rw [htEq] at hcast
    dsimp [A, DR, nR, KR, pR]
    exact_mod_cast hcast
  have hdiscPos : 0 < t ^ 2 - 4 * pR * nR := by
    have hoff := hI.1
    have htLower : N.c1 + 1 ≤ u4 + 1 + N.c1 := by omega
    have hpow := Nat.pow_le_pow_left htLower 2
    have hcast :
        4 * (N.F.p : ℝ) * n <
          ((u4 + 1 + N.c1 : ℕ) : ℝ) ^ 2 := by
      exact_mod_cast (lt_of_lt_of_le hoff hpow)
    dsimp [pR, nR, t]
    nlinarith
  have hroot : t < A * Real.sqrt (t ^ 2 - 4 * pR * nR) := by
    have hsqrt : Real.sqrt (t ^ 2 - 4 * pR * nR) ^ 2 =
        t ^ 2 - 4 * pR * nR := Real.sq_sqrt hdiscPos.le
    exact lt_root_mul_of_tangent_lt pR DR nR A t _ hpR hA
      (Real.sqrt_nonneg _) hA2 hsqrt hRawReal
  have hFloorEq :
      floorLinSqrt radA radD den = (v5 : ℤ) + N.c2 := by
    have h := hV5
    change
      (floorLinSqrt radA radD den - (N.c2 : ℤ)).toNat = v5 at h
    omega
  have hdenPos : 0 < den := by dsimp [den]; omega
  have hradAReal : (radA : ℝ) = KR * t := by
    simp [radA, KR, t] <;> push_cast <;> ring
  have hradDReal : (radD : ℝ) = t ^ 2 - 4 * pR * nR := by
    simp [radD, t, pR, nR] <;> push_cast <;> ring
  have hdenReal : (den : ℝ) = 2 * pR := by
    simp [den, pR] <;> push_cast <;> ring
  have hdiscZ : 0 ≤ radD := by
    have h : (0 : ℝ) ≤ (radD : ℝ) := by
      rw [hradDReal]
      exact hdiscPos.le
    exact_mod_cast h
  have hSpec := floorLinSqrt_spec radA radD den hdiscZ hdenPos
  have hSpecReal :
      s * (den : ℝ) + Real.sqrt (radD : ℝ) ≤ (radA : ℝ) := by
    rw [hFloorEq] at hSpec
    have h0 := hSpec.1
    dsimp [s]
    exact_mod_cast h0
  have hsBound :
      2 * pR * s + Real.sqrt (t ^ 2 - 4 * pR * nR) ≤ KR * t := by
    rw [hradAReal, hradDReal, hdenReal] at hSpecReal
    linarith [hSpecReal]
  have hIdentity : A * KR - 2 * pR * B = 1 := by
    dsimp [A, B]
    nlinarith [hKsq]
  have hsLine : A * s ≤ B * t := by
    have hmul := mul_le_mul_of_nonneg_left hsBound (le_of_lt hA)
    have hIdt : t * (A * KR - 2 * pR * B) = t := by
      rw [hIdentity, mul_one]
    have hrel : (2 * pR) * (A * s) ≤ (2 * pR) * (B * t) := by
      nlinarith [hmul, hIdt, hroot]
    exact le_of_mul_le_mul_left hrel (by linarith)
  have hAB : A + B = 2 * DR := by
    dsimp [A, B]
    rw [hDeq]
    ring
  have hFinal : A * (t + s) ≤ 2 * DR * t := by
    have hABt : (A + B) * t = 2 * DR * t := by rw [hAB]
    nlinarith [hsLine, hABt]
  have hCast :
      ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) *
          (((u4 + 1 + v5 : ℕ) : ℝ)) +
        ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) *
          ((N.c1 : ℝ) + N.c2) ≤
        2 * (N.F.D : ℝ) * (((u4 + 1 : ℕ) : ℝ) + N.c1) := by
    have h1 := hFinal
    dsimp [A, DR, KR, pR, t, s] at h1
    push_cast at h1 ⊢
    linarith [h1]
  exact_mod_cast hCast




/--
The branch cover follows from the tangent-controlled left edge, the
right-edge diagonal bound, and the antitonicity of Vfloor. Only the right
outer diagonal remains as a separate geometric input.
-/
theorem weightedBranchCover_of_tangent_bound
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w) (hv5h : v5 ≤ N.h)
    (hu4raw : u4 + N.c1 = N.u4Raw n)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hTopBase : (n : ℤ) < N.H 1 N.h)
    (hRightBase : (n : ℤ) < N.H N.w 1)
    (hRightVertex :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          (((N.w + 1 : ℕ) : ℤ) + N.c1 + N.c2) ≤
        2 * (N.F.D : ℤ) * (((u4 + 1 : ℕ) : ℤ) + N.c1)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w) := by
  intro u hu v hv hUnder
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
  have hViff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox'
  by_cases huLeft : u ≤ u4
  · have hBaseMem : (1 : ℕ) ∈ Finset.Icc (1 : ℕ) N.w :=
      Finset.mem_Icc.mpr ⟨by omega, by omega⟩
    have hViff1 :=
      weightedVfloor_iff_of_OffInv_BoxAt' n N 1 hBaseMem hp hI hBox'
    have hTopMem : N.h ∈ Finset.Icc (1 : ℕ) N.h :=
      Finset.mem_Icc.mpr ⟨by omega, le_rfl⟩
    have hBaseNot : ¬ N.h ≤ (N.Vfloor n 1).toNat := by
      intro hcut
      have hFeasible := (hViff1 N.h hTopMem).mpr hcut
      omega
    have hBaseCut : N.Vfloor n 1 < (N.h : ℤ) := by
      omega
    have hTang := weightedU4Raw_tangent_bound n N u4 (le_of_eq hu4raw)
    have hShift :=
      weightedVfloor_shift_antitone_of_tangent n N 1 u
        (by omega) (by omega) hp hI
        (tangent_bound_of_le n N u u4 huLeft hTang)
    have hVcut : v ≤ (N.Vfloor n u).toNat :=
      (hViff v hv).mp hUnder
    have hVcutInt : (v : ℤ) ≤ N.Vfloor n u :=
      (weighted_nat_le_toNat_iff v (by omega) _).mp hVcut
    have hsum : u + v ≤ N.h := by
      have hShift' : N.Vfloor n u + (u : ℤ) ≤
          N.Vfloor n 1 + 1 := by omega
      have hsumInt : (u : ℤ) + v ≤ (N.h : ℤ) := by omega
      exact_mod_cast hsumInt
    exact Or.inl ⟨huLeft, hsum⟩
  · have huRight : u4 < u := by omega
    have hu0 : u4 + 1 ≤ u := by omega
    have hVanti :=
      weightedVfloor_antitone_of_OffInv_BoxAt n N (u4 + 1) u
        (by omega) huw hu0 hp hI hBox
    have hVantiNat :
        (N.Vfloor n u).toNat ≤ (N.Vfloor n (u4 + 1)).toNat := by
      omega
    have hVcut : v ≤ v5 := by
      have hvcut := (hViff v hv).mp hUnder
      rw [hV5] at hVantiNat
      omega
    have hsum : u + v ≤ N.w := by
      by_contra hbad
      let v0 : ℕ := N.w + 1 - u
      have hv0pos : 1 ≤ v0 := by
        dsimp [v0]
        omega
      have hv0le : v0 ≤ N.h := by
        dsimp [v0]
        omega
      have hv0v : v0 ≤ v := by
        dsimp [v0]
        omega
      have hv0mem : v0 ∈ Finset.Icc (1 : ℕ) N.h :=
        Finset.mem_Icc.mpr ⟨hv0pos, hv0le⟩
      have hRightDiag : N.H N.w 1 ≤ N.H u v0 := by
        have hD0 : 0 ≤ (N.F.D : ℤ) := Int.natCast_nonneg _
        have hsumT :
            2 * (((u4 + 1 : ℕ) : ℤ) + N.c1) ≤
              ((u : ℤ) + N.c1) + ((N.w : ℤ) + N.c1) := by
          exact_mod_cast (by omega : 2 * (u4 + 1 + N.c1) ≤ u + N.c1 + (N.w + N.c1))
        have hmult := mul_le_mul_of_nonneg_left hsumT hD0
        have hvertex :
            ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
                (((N.w + 1 : ℕ) : ℤ) + N.c1 + N.c2) ≤
              (N.F.D : ℤ) *
                (((u : ℤ) + N.c1) + ((N.w : ℤ) + N.c1)) := by
          nlinarith [hmult, hRightVertex]
        have hDiag :=
          weightedDiag_H_monoOn_right N (N.w + 1) u N.w
            (by omega) (by omega) hvertex
        have hWsub : (N.w + 1) - N.w = 1 := by omega
        have hv0eq : (N.w + 1) - u = v0 := rfl
        have hline : N.H N.w ((N.w + 1) - N.w) ≤
            N.H u ((N.w + 1) - u) := hDiag
        rw [hWsub, hv0eq] at hline
        exact hline
      have hOutside : (n : ℤ) < N.H u v0 :=
        lt_of_lt_of_le hRightBase hRightDiag
      have hVcut' : v ≤ (N.Vfloor n u).toNat :=
        (hViff v hv).mp hUnder
      have hNotCut : ¬ v0 ≤ (N.Vfloor n u).toNat := by
        intro hcut
        have hFeasible := (hViff v0 hv0mem).mpr hcut
        omega
      exact (hNotCut (le_trans hv0v hVcut')).elim
    exact Or.inr ⟨huRight, hVcut, hsum⟩




/-- The right branch triangle follows from the u4Raw choice and the row floor. -/
theorem weightedPolyRight_of_u4Raw
    (n : ℕ) (N : Node) (u4 v5 : ℕ)
    (hu4 : 0 < u4) (hv5 : 0 < v5)
    (hu7w : u4 + 1 + v5 ≤ N.w) (hv5h : v5 ≤ N.h)
    (hu4raw : u4 + N.c1 = N.u4Raw n)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N) :
    ∀ v ∈ Finset.Icc (1 : ℕ) v5,
      ∀ u ∈ Finset.Icc (u4 + 1) (u4 + 1 + v5 - v),
        N.H u v ≤ (n : ℤ) := by
  apply weightedPolyRight_of_diagonal_vertex n N u4 v5
    hu4 hv5 hu7w hv5h hV5 hp hq hI hBox hBox'
  exact weightedRightPolyVertex_of_u4Raw n N u4 v5 hu4raw hV5 hv5 hp hI

/--
Branch correctness with only the right outer diagonal bound left as an
independent geometric input. The left cover edge and left polygon triangle
come from the tangent-controlled shifted floor theorem; the right polygon
triangle comes from the exact u4Raw floor.
-/
theorem weightedRegionSpec_branch_eq_children_of_tangent_geometry
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5h : v5 ≤ N.h)
    (hu4raw : u4 + N.c1 = N.u4Raw n)
    (hV4 : (N.Vfloor n u4).toNat = v4)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hTopBase : (n : ℤ) < N.H 1 N.h)
    (hRightBase : (n : ℤ) < N.H N.w 1)
    (hRightCoverVertex :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          (((N.w + 1 : ℕ) : ℤ) + N.c1 + N.c2) ≤
        2 * (N.F.D : ℤ) * (((u4 + 1 : ℕ) : ℤ) + N.c1)) :
    Node.weightedRegionSpec n N =
      weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n (N.child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n (N.child2 (u4 + 1 + v5) v5) := by
  apply weightedRegionSpec_eq_polygon_add_children_of_geometry
    n N u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hv5h
  · exact weightedBranchCover_of_tangent_bound n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hv5h hu4raw hV5 hp hI hBox hBox'
      hTopBase hRightBase hRightCoverVertex
  · exact weightedPolyLeft_of_tangent n N u4 v4
      hu4 hv4 hv6h (by omega) (by omega) hV4 hp hI hBox'
  · exact weightedPolyRight_of_u4Raw n N u4 v5
      hu4 hv5 hu7w hv5h hu4raw hV5 hp hq hI hBox hBox'




/--
After the tangent, the lower root plus its horizontal coordinate is
nondecreasing. This is the complementary exact inequality to
lowerRoot_shift_real.
-/
private theorem lowerRoot_shift_real_after
    (p K D n t1 t2 : ℝ)
    (hp : 0 < p) (hK : 0 < K) (hD : 0 < D) (hn : 0 ≤ n)
    (hA2 : (K + 2 * p) ^ 2 = 4 * p * D + 1)
    (ht1 : 0 < t1) (ht12 : t1 ≤ t2)
    (hd1 : 0 < t1 ^ 2 - 4 * p * n)
    (hd2 : 0 < t2 ^ 2 - 4 * p * n)
    (hTang : (K + 2 * p) ^ 2 * n ≤ D * t1 ^ 2) :
    K * t2 - Real.sqrt (t2 ^ 2 - 4 * p * n) +
        2 * p * (t2 - t1) ≥
      K * t1 - Real.sqrt (t1 ^ 2 - 4 * p * n) := by
  obtain ⟨A, hAd⟩ : ∃ A : ℝ, A = K + 2 * p := ⟨_, rfl⟩
  have hA : 0 < A := by rw [hAd]; positivity
  have hA2' : A ^ 2 = 4 * p * D + 1 := by rw [hAd]; exact hA2
  have hTang1 : A ^ 2 * n ≤ D * t1 ^ 2 := by rw [hAd]; exact hTang
  have ht2 : 0 < t2 := lt_of_lt_of_le ht1 ht12
  have htSq : t1 ^ 2 ≤ t2 ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr ht12) (by linarith : (0 : ℝ) ≤ t2 + t1)]
  have hTang2 : A ^ 2 * n ≤ D * t2 ^ 2 :=
    le_trans hTang1 (mul_le_mul_of_nonneg_left htSq hD.le)
  obtain ⟨r1, hr1d⟩ : ∃ r : ℝ, r = Real.sqrt (t1 ^ 2 - 4 * p * n) := ⟨_, rfl⟩
  obtain ⟨r2, hr2d⟩ : ∃ r : ℝ, r = Real.sqrt (t2 ^ 2 - 4 * p * n) := ⟨_, rfl⟩
  have hr1sq : r1 ^ 2 = t1 ^ 2 - 4 * p * n := by
    rw [hr1d]; exact Real.sq_sqrt hd1.le
  have hr2sq : r2 ^ 2 = t2 ^ 2 - 4 * p * n := by
    rw [hr2d]; exact Real.sq_sqrt hd2.le
  have hr1pos : 0 < r1 := by rw [hr1d]; exact Real.sqrt_pos.2 hd1
  have hr2pos : 0 < r2 := by rw [hr2d]; exact Real.sqrt_pos.2 hd2
  have hroot1 := le_root_mul_of_tangent p D n A t1 r1 hp hA hr1pos.le hA2' hr1sq hTang1
  have hroot2 := le_root_mul_of_tangent p D n A t2 r2 hp hA hr2pos.le hA2' hr2sq hTang2
  have hsum : t1 + t2 ≤ A * (r1 + r2) := by nlinarith [hroot1, hroot2]
  have hconj : (r2 - r1) * (r2 + r1) = (t2 - t1) * (t1 + t2) := by
    have h : (r2 - r1) * (r2 + r1) = r2 ^ 2 - r1 ^ 2 := by ring
    rw [h, hr1sq, hr2sq]; ring
  have hmul := mul_le_mul_of_nonneg_left hsum (sub_nonneg.mpr ht12)
  have hgapmul : (r2 - r1) * (r2 + r1) ≤ A * (t2 - t1) * (r2 + r1) := by
    calc (r2 - r1) * (r2 + r1)
        = (t2 - t1) * (t1 + t2) := hconj
      _ ≤ (t2 - t1) * (A * (r1 + r2)) := hmul
      _ = A * (t2 - t1) * (r2 + r1) := by ring
  have hgap : r2 - r1 ≤ A * (t2 - t1) :=
    le_of_mul_le_mul_right hgapmul (add_pos hr2pos hr1pos)
  rw [hAd] at hgap
  rw [← hr1d, ← hr2d]
  nlinarith [hgap]

/-- The square-root choice puts the first post-tangent column strictly past
the horizontal tangent. -/
private theorem u4Raw_succ_tangent_bound
    (n : ℕ) (N : Node) :
    (N.F.K + 2 * N.F.p) ^ 2 * n <
      N.F.D * (N.u4Raw n + 1) ^ 2 :=
  u4Raw_succ_tangent_lower n N

/--
For columns to the right of the tangent, the shifted cutoff u+Vfloor(u)
is nondecreasing.
-/
theorem weightedVfloor_shift_monotone_after_tangent
    (n : ℕ) (N : Node) (u1 u2 : ℕ)
    (hu1 : 1 ≤ u1) (hu12 : u1 ≤ u2)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hTang :
      ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n ≤
        (N.F.D : ℝ) * ((u1 : ℝ) + N.c1) ^ 2) :
    N.Vfloor n u2 + (u2 : ℤ) ≥
      N.Vfloor n u1 + (u1 : ℤ) := by
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let KR : ℝ := (N.F.K : ℝ)
  let DR : ℝ := (N.F.D : ℝ)
  let nR : ℝ := (n : ℝ)
  let t1 : ℝ := (u1 : ℝ) + N.c1
  let t2 : ℝ := (u2 : ℝ) + N.c1
  let den : ℤ := 2 * (N.F.p : ℤ)
  let A1 : ℤ := (N.F.K : ℤ) * ((u1 : ℤ) + N.c1)
  let A2 : ℤ := (N.F.K : ℤ) * ((u2 : ℤ) + N.c1)
  let d1 : ℤ := ((u1 : ℤ) + N.c1) ^ 2 -
      4 * (N.F.p : ℤ) * (n : ℤ)
  let d2 : ℤ := ((u2 : ℤ) + N.c1) ^ 2 -
      4 * (N.F.p : ℤ) * (n : ℤ)
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hKR : 0 < KR := by dsimp [KR]; exact_mod_cast N.F.K_pos
  have hDR : 0 < DR := by
    have hDn : 0 < N.F.D := by
      have hDe := N.F.D_eq
      have hK := N.F.K_pos
      omega
    dsimp [DR]
    exact_mod_cast hDn
  have hnR : 0 ≤ nR := by positivity
  have ht1 : 0 < t1 := by dsimp [t1]; positivity
  have ht12 : t1 ≤ t2 := by
    dsimp [t1, t2]
    exact_mod_cast (show u1 + N.c1 ≤ u2 + N.c1 by omega)
  have hd1 : 0 < t1 ^ 2 - 4 * pR * nR := by
    have hoffR : 4 * pR * nR < ((N.c1 : ℝ) + 1) ^ 2 := by
      have h := hI.1
      dsimp [pR, nR]
      exact_mod_cast h
    have h1R : (1 : ℝ) ≤ u1 := by exact_mod_cast hu1
    have hle : (N.c1 : ℝ) + 1 ≤ t1 := by dsimp [t1]; linarith
    have h0 : (0 : ℝ) ≤ (N.c1 : ℝ) + 1 := by positivity
    nlinarith [mul_self_le_mul_self h0 hle]
  have hd2 : 0 < t2 ^ 2 - 4 * pR * nR := by
    have hoffR : 4 * pR * nR < ((N.c1 : ℝ) + 1) ^ 2 := by
      have h := hI.1
      dsimp [pR, nR]
      exact_mod_cast h
    have h1R : (1 : ℝ) ≤ u2 := by exact_mod_cast (le_trans hu1 hu12)
    have hle : (N.c1 : ℝ) + 1 ≤ t2 := by dsimp [t2]; linarith
    have h0 : (0 : ℝ) ≤ (N.c1 : ℝ) + 1 := by positivity
    nlinarith [mul_self_le_mul_self h0 hle]
  have hKsq : (KR + 2 * pR) ^ 2 = 4 * pR * DR + 1 := by
    have hk : (N.F.K : ℝ) ^ 2 =
        4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by exact_mod_cast N.F.K_sq
    have hd : (N.F.D : ℝ) =
        (N.F.p : ℝ) + (N.F.q : ℝ) + (N.F.K : ℝ) := by
      exact_mod_cast N.F.D_eq
    dsimp [KR, pR, DR]
    nlinarith [hk, hd]
  have hReal :=
    lowerRoot_shift_real_after pR KR DR nR t1 t2 hpR hKR hDR hnR
      hKsq ht1 ht12 hd1 hd2 (by simpa [DR, KR, pR, nR, t1] using hTang)
  have hDen : 0 < den := by dsimp [den]; omega
  have hd1Z : 0 ≤ d1 := by
    have h := hd1
    dsimp [d1, pR, nR, t1] at *
    exact_mod_cast (le_of_lt h)
  have hd2Z : 0 ≤ d2 := by
    have h := hd2
    dsimp [d2, pR, nR, t2] at *
    exact_mod_cast (le_of_lt h)
  have hA1R : (A1 : ℝ) = KR * t1 := by
    simp [A1, KR, t1] <;> push_cast <;> ring
  have hA2R : (A2 : ℝ) = KR * t2 := by
    simp [A2, KR, t2] <;> push_cast <;> ring
  have hd1R : (d1 : ℝ) = t1 ^ 2 - 4 * pR * nR := by
    simp [d1, t1, pR, nR] <;> push_cast <;> ring
  have hd2R : (d2 : ℝ) = t2 ^ 2 - 4 * pR * nR := by
    simp [d2, t2, pR, nR] <;> push_cast <;> ring
  have hdenR : (den : ℝ) = 2 * pR := by
    simp [den, pR] <;> push_cast <;> ring
  let k : ℕ := u2 - u1
  have hk : u1 + k = u2 := by dsimp [k]; omega
  have hkR : (k : ℝ) = t2 - t1 := by
    have hcast : (u1 : ℝ) + k = u2 := by exact_mod_cast hk
    dsimp [t1, t2]
    linarith
  have hShiftR :
      (A2 : ℝ) - Real.sqrt (d2 : ℝ) ≥
        (A1 : ℝ) - Real.sqrt (d1 : ℝ) - (k : ℝ) * (den : ℝ) := by
    rw [hA1R, hA2R, hd1R, hd2R, hdenR, hkR]
    linarith [hReal]
  have hFloor :
      floorLinSqrt A2 d2 den ≥ floorLinSqrt A1 d1 den - k := by
    have hFloor' :=
      floorLinSqrt_shift_ge A2 d2 A1 d1 den (-k) hd2Z hd1Z hDen
        (by push_cast; linarith [hShiftR])
    omega
  change
    floorLinSqrt A2 d2 den - (N.c2 : ℤ) + (u2 : ℤ) ≥
      floorLinSqrt A1 d1 den - (N.c2 : ℤ) + (u1 : ℤ)
  omega




/--
Full branch cover from the two post-strip edge exclusions. The tangent
floor monotonicity controls the left side, the complementary monotonicity
controls the right side, and the existing horizontal span box controls v5.
-/
theorem weightedBranchCover_of_shifted_tangent
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hu4raw : u4 + N.c1 = N.u4Raw n)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hTopBase : (n : ℤ) < N.H 1 N.h)
    (hRightBase : (n : ℤ) < N.H N.w 1) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w) := by
  intro u hu v hv hUnder
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
  have hViff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox'
  by_cases huLeft : u ≤ u4
  · have hBaseMem : (1 : ℕ) ∈ Finset.Icc (1 : ℕ) N.w :=
      Finset.mem_Icc.mpr ⟨by omega, by omega⟩
    have hViff1 :=
      weightedVfloor_iff_of_OffInv_BoxAt' n N 1 hBaseMem hp hI hBox'
    have hTopMem : N.h ∈ Finset.Icc (1 : ℕ) N.h :=
      Finset.mem_Icc.mpr ⟨by omega, le_rfl⟩
    have hBaseNot : ¬ N.h ≤ (N.Vfloor n 1).toNat := by
      intro hcut
      have hFeasible := (hViff1 N.h hTopMem).mpr hcut
      omega
    have hBaseCut : N.Vfloor n 1 < (N.h : ℤ) := by omega
    have hTang := weightedU4Raw_tangent_bound n N u4 (le_of_eq hu4raw)
    have hShift :=
      weightedVfloor_shift_antitone_of_tangent n N 1 u
        (by omega) (by omega) hp hI
        (tangent_bound_of_le n N u u4 huLeft hTang)
    have hVcut := (hViff v hv).mp hUnder
    have hVcutInt : (v : ℤ) ≤ N.Vfloor n u :=
      (weighted_nat_le_toNat_iff v (by omega) _).mp hVcut
    have hsum : u + v ≤ N.h := by
      have hShift' : N.Vfloor n u + (u : ℤ) ≤
          N.Vfloor n 1 + 1 := by omega
      omega
    exact Or.inl ⟨huLeft, hsum⟩
  · have huRight : u4 < u := by omega
    have hu0 : u4 + 1 ≤ u := by omega
    have hVanti :=
      weightedVfloor_antitone_of_OffInv_BoxAt n N (u4 + 1) u
        (by omega) huw hu0 hp hI hBox
    have hVantiNat :
        (N.Vfloor n u).toNat ≤ (N.Vfloor n (u4 + 1)).toNat := by
      omega
    have hVcutNat : v ≤ v5 := by
      have hvcut := (hViff v hv).mp hUnder
      rw [hV5] at hVantiNat
      omega
    have hBaseMem : N.w ∈ Finset.Icc (1 : ℕ) N.w :=
      Finset.mem_Icc.mpr ⟨by omega, le_rfl⟩
    have hViffW :=
      weightedVfloor_iff_of_OffInv_BoxAt' n N N.w hBaseMem hp hI hBox'
    have hOneMem : 1 ∈ Finset.Icc (1 : ℕ) N.h :=
      Finset.mem_Icc.mpr ⟨by omega, by omega⟩
    have hBaseNot : ¬ 1 ≤ (N.Vfloor n N.w).toNat := by
      intro hcut
      have hFeasible := (hViffW 1 hOneMem).mpr hcut
      omega
    have hBaseFloor : N.Vfloor n N.w ≤ 0 := by omega
    have hRawLower := u4Raw_succ_tangent_lower n N
    have hTang0 :
        ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n ≤
          (N.F.D : ℝ) * (((u4 + 1 : ℕ) : ℝ) + N.c1) ^ 2 := by
      have hnatEq : u4 + 1 + N.c1 = N.u4Raw n + 1 := by omega
      have hcast :
          ((N.F.K + 2 * N.F.p) ^ 2 * n : ℝ) <
            (N.F.D : ℝ) * ((N.u4Raw n + 1 : ℕ) : ℝ) ^ 2 := by
        exact_mod_cast hRawLower
      have hEq :
          ((N.u4Raw n + 1 : ℕ) : ℝ) =
            ((u4 + 1 : ℕ) : ℝ) + N.c1 := by
        exact_mod_cast hnatEq.symm
      rw [hEq] at hcast
      exact le_of_lt hcast
    have hTangU :
        ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * n ≤
          (N.F.D : ℝ) * ((u : ℝ) + N.c1) ^ 2 := by
      have hu0le : u4 + 1 ≤ u := hu0
      have hsq :
          (((u4 + 1 : ℕ) : ℝ) + N.c1) ^ 2 ≤
            ((u : ℝ) + N.c1) ^ 2 := by
        have hle : ((u4 + 1 : ℕ) : ℝ) + N.c1 ≤ (u : ℝ) + N.c1 := by
          have h' : ((u4 + 1 : ℕ) : ℝ) ≤ (u : ℝ) := by
            exact_mod_cast (show u4 + 1 ≤ u by omega)
          linarith
        nlinarith [mul_nonneg (sub_nonneg.mpr hle)
          (by positivity : 0 ≤ (((u4 + 1 : ℕ) : ℝ) + N.c1) + ((u : ℝ) + N.c1))]
      exact le_trans hTang0
        (mul_le_mul_of_nonneg_left hsq (by positivity))
    have hShift :=
      weightedVfloor_shift_monotone_after_tangent n N u N.w
        hu1 huw hp hI hTangU
    have hVcut := (hViff v hv).mp hUnder
    have hVcutInt : (v : ℤ) ≤ N.Vfloor n u :=
      (weighted_nat_le_toNat_iff v (by omega) _).mp hVcut
    have hsum : u + v ≤ N.w := by
      have hShift' :
          N.Vfloor n u + (u : ℤ) ≤
            N.Vfloor n N.w + (N.w : ℤ) := by omega
      omega
    exact Or.inr ⟨huRight, hVcutNat, hsum⟩




theorem weightedRegionSpec_branch_eq_children_of_shifted_tangent
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hu4raw : u4 + N.c1 = N.u4Raw n)
    (hV4 : (N.Vfloor n u4).toNat = v4)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hTopBase : (n : ℤ) < N.H 1 N.h)
    (hRightBase : (n : ℤ) < N.H N.w 1) :
    Node.weightedRegionSpec n N =
      weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n (N.child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n (N.child2 (u4 + 1 + v5) v5) := by
  have hVmono :=
    weightedVfloor_antitone_of_OffInv_BoxAt n N u4 (u4 + 1)
      (by omega) (by omega) (by omega) hp hI hBox
  have hV4Int : N.Vfloor n u4 = (v4 : ℤ) := by
    change (N.Vfloor n u4).toNat = v4 at hV4
    omega
  have hV5Int : N.Vfloor n (u4 + 1) = (v5 : ℤ) := by
    change (N.Vfloor n (u4 + 1)).toNat = v5 at hV5
    omega
  have hv5leZ : (v5 : ℤ) ≤ (v4 : ℤ) := by
    rw [← hV5Int, ← hV4Int]
    exact hVmono
  have hv5le : v5 ≤ v4 := by exact_mod_cast hv5leZ
  have hv5h : v5 ≤ N.h := by omega
  apply weightedRegionSpec_eq_polygon_add_children_of_geometry
    n N u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hv5h
  · exact weightedBranchCover_of_shifted_tangent n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hu4raw hV5 hp hI hBox hBox'
      hTopBase hRightBase
  · exact weightedPolyLeft_of_tangent n N u4 v4
      hu4 hv4 hv6h (by omega) (by omega) hV4 hp hI hBox'
  · exact weightedPolyRight_of_u4Raw n N u4 v5
      hu4 hv5 hu7w hv5h hu4raw hV5 hp hq hI hBox hBox'




/-- The right edge is unchanged by a column strip: its new rightmost
column is the old rightmost column in shifted coordinates. -/
private theorem strip2_rightEdge_H
    (n : ℕ) (N : Node) (hw : 1 ≤ N.w) :
    (strip2 n N).H (strip2 n N).w 1 = N.H N.w 1 := by
  unfold strip2
  split_ifs with hfire
  · simp only [Node.H, Node.tt, Node.ss]
    rw [Nat.cast_sub (by omega : 1 ≤ N.w)]
    push_cast
    ring
  · rfl

/-- Hyperbola values shift one row after the first (bottom-row) strip. -/
theorem weightedStrip1_H_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hrow : N.H N.w 1 ≤ (n : ℤ)) :
    (strip1 n N).H u v = N.H u (v + 1) := by
  unfold strip1
  rw [if_pos hrow]
  simp [Node.H, Node.tt, Node.ss]
  ring

/-- Hyperbola values shift one column after the second (left-column) strip. -/
theorem weightedStrip2_H_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hcol : N.H 1 N.h ≤ (n : ℤ)) :
    (strip2 n N).H u v = N.H (u + 1) v := by
  unfold strip2
  rw [if_pos hcol]
  simp [Node.H, Node.tt, Node.ss]
  ring

/--
When the column strip fires, the post-strip top-left corner is the parent's
point `(2,h)`. This is the coordinate transport used by the T3 tail lemma.
-/
theorem weightedPostStrip_topLeft_H_of_columnStrip
    (n : ℕ) (N : Node)
    (hcol : (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ))
    (hpost : 0 < (postStrip n N).h) :
    (postStrip n N).H 1 (postStrip n N).h = N.H 2 N.h := by
  by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
  · have hpos : 0 < (strip1 n N).h := by
      have : (postStrip n N).h = (strip1 n N).h := by
        simp [postStrip, strip2, hcol]
      simpa [this] using hpost
    have hposSub : 0 < N.h - 1 := by
      simpa [strip1, hrow] using hpos
    have hHeight : (strip1 n N).h + 1 = N.h := by
      have hN : 1 ≤ N.h := by omega
      simpa [strip1, hrow] using (Nat.sub_add_cancel hN)
    have hPostHeight : (postStrip n N).h = (strip1 n N).h := by
      simp [postStrip, strip2, hcol]
    calc
      (postStrip n N).H 1 (postStrip n N).h =
          (strip2 n (strip1 n N)).H 1 (strip1 n N).h := by
            rw [hPostHeight]
            rfl
      _ = (strip1 n N).H 2 (strip1 n N).h :=
        weightedStrip2_H_shift n (strip1 n N) 1 (strip1 n N).h hcol
      _ = N.H 2 ((strip1 n N).h + 1) :=
        weightedStrip1_H_shift n N 2 (strip1 n N).h hrow
      _ = N.H 2 N.h := by rw [hHeight]
  · have hStrip1 : strip1 n N = N := by
      simp [strip1, hrow]
    have hcolN : N.H 1 N.h ≤ (n : ℤ) := by
      simpa [hStrip1] using hcol
    have hPost : postStrip n N = strip2 n N := by
      simp [postStrip, hStrip1]
    have hStrip2Height : (strip2 n N).h = N.h := by
      simp [strip2, hcolN]
    rw [hPost, hStrip2Height]
    exact weightedStrip2_H_shift n N 1 N.h hcolN

/--
When the first-row strip fires, the post-strip bottom-right corner is the
parent's point `(w,2)`. This is the coordinate transport used by the T1
tail lemma.
-/
theorem weightedPostStrip_bottomRight_H_of_rowStrip
    (n : ℕ) (N : Node)
    (hrow : N.H N.w 1 ≤ (n : ℤ))
    (hpost : 0 < (postStrip n N).w) :
    (postStrip n N).H (postStrip n N).w 1 = N.H N.w 2 := by
  have hStrip1Width : (strip1 n N).w = N.w := by
    simp [strip1, hrow]
  by_cases hcol : (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
  · have hPostWidth : (postStrip n N).w + 1 = (strip1 n N).w := by
      have hpos : 0 < (strip1 n N).w - 1 := by
        simpa [postStrip, strip2, hcol] using hpost
      simp [postStrip, strip2, hcol]
      omega
    calc
      (postStrip n N).H (postStrip n N).w 1 =
          (strip1 n N).H ((postStrip n N).w + 1) 1 := by
            exact weightedStrip2_H_shift n (strip1 n N)
              (postStrip n N).w 1 hcol
      _ = (strip1 n N).H (strip1 n N).w 1 := by rw [hPostWidth]
      _ = (strip1 n N).H N.w 1 := by rw [hStrip1Width]
      _ = N.H N.w 2 :=
        weightedStrip1_H_shift n N N.w 1 hrow
  · have hStrip2 : strip2 n (strip1 n N) = strip1 n N := by
      simp [strip2, hcol]
    have hPost : postStrip n N = strip1 n N := by
      simp [postStrip, hStrip2]
    rw [hPost, hStrip1Width]
    exact weightedStrip1_H_shift n N N.w 1 hrow

/--
A second column strip at the post-strip node is ruled out by the analytic
no-second-strip criterion. If the original column strip did not fire, the
post-strip edge is outside immediately; if it did fire, eps1 has gained one.
-/
theorem weightedPostStrip_topOutside_of_noSecondColumnStrip
    (n : ℕ) (N : Node) (j : ℕ)
    (hn : 0 < n) (hp : 0 < N.F.p) (hI : OffInv n N)
    (hUpper :
      (((postStrip n N).F.K : ℝ) * (((postStrip n N).c1 : ℝ) + 1) +
        Real.sqrt ((((postStrip n N).c1 : ℝ) + 1) ^ 2 -
          4 * ((postStrip n N).F.p : ℝ) * n)) /
        (2 * ((postStrip n N).F.p : ℝ)) >
      ((postStrip n N).h : ℝ) + (postStrip n N).c2)
    (hg : -3 - (j : ℝ) < gOf n (postStrip n N))
    (hρ :
      ((postStrip n N).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)))
    (hA :
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
          ((postStrip n N).F.p : ℝ)))
    (hemax : eps1 n (postStrip n N) ≤ 15 / 2) :
    (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
  let N1 := strip1 n N
  let P := postStrip n N
  have hI1 : OffInv n N1 := strip1_inv n N hI
  have hIP : OffInv n P := postStrip_inv n N hI
  have hpP : 0 < P.F.p := by
    dsimp [P]
    rw [postStrip_F]
    exact hp
  by_contra hTop
  have hH : P.H 1 P.h ≤ (n : ℤ) := not_lt.mp hTop
  have hfire : N1.H 1 N1.h ≤ (n : ℤ) := by
    by_contra hnot
    have hP : P = N1 := by
      show strip2 n N1 = N1
      unfold strip2
      exact if_neg hnot
    rw [hP] at hH
    exact hnot hH
  have heq : eps1 n P = eps1 n N1 + 1 := by
    show eps1 n (strip2 n N1) = _
    unfold strip2
    rw [if_pos hfire]
    simp only [eps1]
    push_cast
    ring
  have hepos : 0 < eps1 n N1 :=
    (eps_pos_of_off n N1 hI1).1
  have he1 : 1 ≤ eps1 n P := by rw [heq]; linarith
  let A : ℝ :=
    Real.sqrt (Real.sqrt ((P.F.p : ℝ) * n)) / (P.F.p : ℝ)
  have hAeq : A =
      Real.sqrt (Real.sqrt ((P.F.p : ℝ) * n)) / (P.F.p : ℝ) := rfl
  have hStrip := strip2_g_le n P hpP hIP.1 hH (by
    simpa [P] using hUpper)
  have hNoSecond :=
    no_second_strip_survival_wide n P.F.p P.F.K (eps1 n P) (j : ℝ) A (gOf n P)
      hpP hn he1 hemax hρ hAeq hA hg hStrip
  exact hNoSecond.elim

/--
The row-side analogue. If the first-row strip did not fire, the right edge
is unchanged by the subsequent column shift. If it fired, eps2 has gained
one and a second row strip is forbidden by no_second_strip.
-/
theorem weightedPostStrip_rightOutside_of_noSecondRowStrip
    (n : ℕ) (N : Node) (j : ℕ) (hw : 0 < N.w)
    (hn : 0 < n) (hq : 0 < N.F.q) (hI : OffInv n N)
    (hUpper :
      (((postStrip n N).F.K : ℝ) * (((postStrip n N).c2 : ℝ) + 1) +
        Real.sqrt ((((postStrip n N).c2 : ℝ) + 1) ^ 2 -
          4 * ((postStrip n N).F.q : ℝ) * n)) /
        (2 * ((postStrip n N).F.q : ℝ)) >
      ((postStrip n N).w : ℝ) + (postStrip n N).c1)
    (hgw : -3 - (j : ℝ) < gwOf n (postStrip n N))
    (hρ :
      ((postStrip n N).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)))
    (hA :
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
          ((postStrip n N).F.q : ℝ)))
    (hemax : eps2 n (postStrip n N) ≤ 15 / 2) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  let N1 := strip1 n N
  let P := postStrip n N
  have hI1 : OffInv n N1 := strip1_inv n N hI
  by_contra hRight
  have hH : P.H P.w 1 ≤ (n : ℤ) := not_lt.mp hRight
  by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
  · have hIP : OffInv n P := postStrip_inv n N hI
    have hqP : 0 < P.F.q := by
      dsimp [P]
      rw [postStrip_F]
      exact hq
    have heq : eps2 n P = eps2 n N + 1 := by
      have h1 : eps2 n P = eps2 n N1 := by
        show eps2 n (strip2 n N1) = eps2 n N1
        unfold strip2
        split_ifs <;> rfl
      have h2 : eps2 n N1 = eps2 n N + 1 := by
        show eps2 n (strip1 n N) = _
        unfold strip1
        rw [if_pos hrow]
        simp only [eps2]
        push_cast
        ring
      rw [h1, h2]
    have hepos : 0 < eps2 n N :=
      (eps_pos_of_off n N hI).2
    have he1 : 1 ≤ eps2 n P := by rw [heq]; linarith
    let A : ℝ :=
      Real.sqrt (Real.sqrt ((P.F.q : ℝ) * n)) / (P.F.q : ℝ)
    have hAeq : A =
        Real.sqrt (Real.sqrt ((P.F.q : ℝ) * n)) / (P.F.q : ℝ) := rfl
    have hStrip := strip1_gw_le n P hqP hIP.2 hH (by
      simpa [P] using hUpper)
    have hNoSecond :=
      no_second_strip_survival_wide n P.F.q P.F.K (eps2 n P) (j : ℝ) A (gwOf n P)
        hqP hn he1 hemax hρ hAeq hA hgw hStrip
    exact hNoSecond.elim
  · have hN1 : N1 = N := by
      dsimp [N1, strip1]
      simp [hrow]
    have hEdge :
        P.H P.w 1 = N1.H N1.w 1 := by
      dsimp [P, postStrip]
      exact strip2_rightEdge_H n N1 (by rw [hN1]; omega)
    have hOriginal : (n : ℤ) < N.H N.w 1 := by omega
    have hTarget : (n : ℤ) < P.H P.w 1 := by
      rw [hEdge, hN1]
      exact hOriginal
    exact hRight hTarget




/-
The branch recursion identity with both strip-boundary facts discharged by
the existing no-second-strip estimates. The remaining analytic inputs are
the upper-root inequalities and the entry bounds for g, g_w, and eps.
-/
/-- The horizontal span box is unchanged by the first (row) strip. -/
private theorem weightedBoxAt_strip1
    (n : ℕ) (N : Node) :
    BoxAt n (strip1 n N) ↔ BoxAt n N := by
  unfold BoxAt strip1
  split_ifs <;> exact Iff.rfl

/-- The vertical span box is unchanged by the first (row) strip, provided h>0. -/
theorem weightedBoxAt'_strip1
    (n : ℕ) (N : Node) (hh : 1 ≤ N.h) :
    BoxAt' n (strip1 n N) ↔ BoxAt' n N := by
  unfold BoxAt' strip1
  split_ifs with h
  · have hcast :
        ((N.h - 1 : ℕ) : ℤ) + ((N.c2 + 1 : ℕ) : ℤ) =
          (N.h : ℤ) + (N.c2 : ℤ) := by
      rw [Nat.cast_sub hh]
      push_cast
      omega
    simp only [Node.F, Node.h, Node.c2]
    rw [hcast]
  · rfl

/-- The horizontal span box is unchanged by the second (column) strip, provided w>0. -/
private theorem weightedBoxAt_strip2
    (n : ℕ) (N : Node) (hw : 1 ≤ N.w) :
    BoxAt n (strip2 n N) ↔ BoxAt n N := by
  unfold BoxAt strip2
  split_ifs with h
  · have hcast :
        ((N.w - 1 : ℕ) : ℤ) + ((N.c1 + 1 : ℕ) : ℤ) =
          (N.w : ℤ) + (N.c1 : ℤ) := by
      rw [Nat.cast_sub hw]
      push_cast
      omega
    simp only [Node.F, Node.w, Node.c1]
    rw [hcast]
  · rfl

/-- The vertical span box is unchanged by the second (column) strip. -/
private theorem weightedBoxAt'_strip2
    (n : ℕ) (N : Node) :
    BoxAt' n (strip2 n N) ↔ BoxAt' n N := by
  unfold BoxAt' strip2
  split_ifs <;> exact Iff.rfl

/-- Both span boxes are preserved by a nonempty post-strip operation. -/
theorem weightedBoxAt_postStrip
    (n : ℕ) (N : Node) (hw : 1 ≤ N.w) :
    BoxAt n (postStrip n N) ↔ BoxAt n N := by
  unfold postStrip
  rw [weightedBoxAt_strip2 n (strip1 n N) (by unfold strip1; split_ifs <;> exact hw)]
  exact weightedBoxAt_strip1 n N

theorem weightedBoxAt'_postStrip
    (n : ℕ) (N : Node) (hh : 1 ≤ N.h) :
    BoxAt' n (postStrip n N) ↔ BoxAt' n N := by
  unfold postStrip
  rw [weightedBoxAt'_strip2 n (strip1 n N)]
  exact weightedBoxAt'_strip1 n N hh


theorem weightedRegionSpec_branch_eq_children_of_tangent_and_strip_bounds
    (n : ℕ) (N : Node) (jLeft jRight : ℕ) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hw : 1 ≤ N.w) (hh : 1 ≤ N.h)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hn : 0 < n) (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hg : -3 - (jLeft : ℝ) < gOf n (postStrip n N))
    (hρp :
      ((postStrip n N).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)))
    (hAp :
      3 + (jLeft : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
          ((postStrip n N).F.p : ℝ)))
    (heps1 : eps1 n (postStrip n N) ≤ 15 / 2)
    (hgw : -3 - (jRight : ℝ) < gwOf n (postStrip n N))
    (hρq :
      ((postStrip n N).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)))
    (hAq :
      3 + (jRight : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
          ((postStrip n N).F.q : ℝ)))
    (heps2 : eps2 n (postStrip n N) ≤ 15 / 2) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hBoxP : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N hw).2 hBox
  have hBoxP' : BoxAt' n (postStrip n N) :=
    (weightedBoxAt'_postStrip n N hh).2 hBox'
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hTopUpper :=
    weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N) hpP hIP hBoxP'
  have hRightUpper :=
    weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N) hqP hIP hBoxP
  have hTop :=
    weightedPostStrip_topOutside_of_noSecondColumnStrip n N jLeft
      hn hp hI hTopUpper hg hρp hAp heps1
  have hRight :=
    weightedPostStrip_rightOutside_of_noSecondRowStrip n N jRight
      (by omega) hn hq hI hRightUpper hgw hρq hAq heps2
  exact weightedRegionSpec_branch_eq_children_of_shifted_tangent
    n (postStrip n N) u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
    hpP hqP hIP hBoxP hBoxP' hTop hRight








/-- If the second (column) strip does not fire, the post-strip top edge is
already outside the region. -/
theorem weightedPostStrip_topOutside_of_noColumnStrip
    (n : ℕ) (N : Node)
    (hNoColumn :
      ¬ (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)) :
    (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
  have hP : postStrip n N = strip1 n N := by
    simp [postStrip, strip2, hNoColumn]
  rw [hP]
  exact lt_of_not_ge hNoColumn

/-- If the first (row) strip does not fire, the post-strip right edge is
unchanged by the later column strip and is already outside the region. -/
theorem weightedPostStrip_rightOutside_of_noRowStrip
    (n : ℕ) (N : Node) (hw : 1 ≤ N.w)
    (hNoRow : ¬ N.H N.w 1 ≤ (n : ℤ)) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  have hN1 : strip1 n N = N := by
    simp [strip1, hNoRow]
  have hw1 : 1 ≤ (strip1 n N).w := by
    rw [hN1]
    exact hw
  have hEdge :
      (postStrip n N).H (postStrip n N).w 1 = N.H N.w 1 := by
    calc
      (postStrip n N).H (postStrip n N).w 1 =
          (strip2 n (strip1 n N)).H (strip2 n (strip1 n N)).w 1 := rfl
      _ = (strip1 n N).H (strip1 n N).w 1 :=
        strip2_rightEdge_H n (strip1 n N) hw1
      _ = N.H N.w 1 := by rw [hN1]
  rw [hEdge]
  exact lt_of_not_ge hNoRow


/--
Assemble exact branch correctness from a node's left- and right-spine
certificates. The left spine controls the column-strip boundary and
epsilon1; the right spine controls the row-strip boundary and epsilon2.
The geometric upper-root inequalities are consequences of the corresponding
span boxes, so they are not extra inputs here.
-/
theorem weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds
    (n : ℕ) (N : Node)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : FireCol n N → ∀ j, j ≤ mL →
      ((j < mL ∧ FireCol n (NL (j + 1))) ∨ FireCol n (NL j)) →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : FireCol n N → ∀ j, j ≤ mL →
      ((j < mL ∧ FireCol n (NL (j + 1))) ∨ FireCol n (NL j)) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : FireRow n N → ∀ j, j ≤ mR →
      ((j < mR ∧ FireRow n (NR (j + 1))) ∨ FireRow n (NR j)) →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : FireRow n N → ∀ j, j ≤ mR →
      ((j < mR ∧ FireRow n (NR (j + 1))) ∨ FireRow n (NR j)) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hn : 0 < n) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hI : OffInv n N := by
    rw [← hNL]
    exact SL.inv jL hjL
  have hp : 0 < N.F.p := by
    rw [← hNL]
    exact SL.hp jL hjL
  have hq : 0 < N.F.q := by
    rw [← hNR]
    exact SR.hq jR hjR
  have hBoxL : ∀ j, j ≤ mL → BoxAt' n (NL j) := by
    intro j hj
    exact (weightedBoxAt'_postStrip n (NL j) (SL.hpos j hj)).1
      (hBoxLPost j hj)
  have hBoxR : ∀ j, j ≤ mR → BoxAt n (NR j) := by
    intro j hj
    exact (weightedBoxAt_postStrip n (NR j) (SR.hpos j hj)).1
      (hBoxRPost j hj)
  have hBox : BoxAt n N := by
    rw [← hNR]
    exact hBoxR jR hjR
  have hBox' : BoxAt' n N := by
    rw [← hNL]
    exact hBoxL jL hjL
  have hupL : ∀ j, j ≤ mL → FireCol n (NL j) →
      UpperOK n (strip1 n (NL j)) := by
    intro j hj hfire
    have hIj := strip1_inv n (NL j) (SL.inv j hj)
    have hpj : 0 < (strip1 n (NL j)).F.p := by
      rw [strip1_F]
      exact SL.hp j hj
    have hBj : BoxAt' n (strip1 n (NL j)) :=
      (weightedBoxAt'_strip1 n (NL j) (SL.hpos j hj)).2 (hBoxL j hj)
    have hUpper :=
      weightedV_upperRoot_of_OffInv_BoxAt' n (strip1 n (NL j)) hpj hIj hBj
    simpa [UpperOK] using hUpper
  have hupR : ∀ j, j ≤ mR → FireRow n (NR j) →
      UpperOKRow n (NR j) := by
    intro j hj hfire
    have hIj := SR.inv j hj
    have hqj : 0 < (NR j).F.q := SR.hq j hj
    have hBj : BoxAt n (NR j) := hBoxR j hj
    have hUpper :=
      weightedU_upperRoot_of_OffInv_BoxAt n (NR j) hqj hIj hBj
    simpa [UpperOKRow] using hUpper
  have hG : -3 - (jL : ℝ) < gOf n (postStrip n N) := by
    have h := left_g_lower n NL SL gL jL hjL
    rw [← hNL, gOf_postStrip n _ (SL.hpos jL hjL)]
    exact h
  have hGw : -3 - (jR : ℝ) < gwOf n (postStrip n N) := by
    have h := right_gw_lower n NR SR gwR jR hjR
    rw [← hNR, gwOf_postStrip n _ (SR.hpos jR hjR)]
    exact h
  have hw : 1 ≤ N.w := by
    rw [← hNR]
    exact SR.hpos jR hjR
  have hh : 1 ≤ N.h := by
    rw [← hNL]
    exact SL.hpos jL hjL
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hBoxP : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N hw).2 hBox
  have hBoxP' : BoxAt' n (postStrip n N) :=
    (weightedBoxAt'_postStrip n N hh).2 hBox'
  have hTop : (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
    by_cases hFire : FireCol n N
    · have hFireL : FireCol n (NL jL) := by rw [hNL]; exact hFire
      have hOneL :=
        left_spine_one_strip_survival_wide_of_fireBounds
          n hn NL SL eL gL hupL (hKL hFire) (hAL hFire)
      have hChoiceL := hOneL jL hjL
      have hEps1 : eps1 n (postStrip n N) ≤ 15 / 2 := by
        rw [← hNL, eps1_post_exact, if_pos hFireL]
        rw [hChoiceL.2 hFireL]
        linarith
      have hRhoP : ((postStrip n N).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) := by
        have h := (hKL hFire) jL hjL (Or.inr hFireL)
        rw [hNL] at h
        simpa [postStrip_F] using h
      have hAp : 3 + (jL : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
            ((postStrip n N).F.p : ℝ)) := by
        have h := (hAL hFire) jL hjL (Or.inr hFireL)
        rw [hNL] at h
        simpa [postStrip_F] using h
      have hUpperP :=
        weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N)
          hpP hIP hBoxP'
      exact weightedPostStrip_topOutside_of_noSecondColumnStrip n N jL
        hn hp hI hUpperP hG hRhoP hAp hEps1
    · exact weightedPostStrip_topOutside_of_noColumnStrip n N hFire
  have hRight : (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
    by_cases hFire : FireRow n N
    · have hFireR : FireRow n (NR jR) := by rw [hNR]; exact hFire
      have hOneR :=
        right_spine_one_strip_survival_wide_of_fireBounds
          n hn NR SR eR gwR hupR (hKR hFire) (hAR hFire)
      have hChoiceR := hOneR jR hjR
      have hEps2 : eps2 n (postStrip n N) ≤ 15 / 2 := by
        rw [← hNR, eps2_post_exact, if_pos hFireR]
        rw [hChoiceR.2 hFireR]
        linarith
      have hRhoQ : ((postStrip n N).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) := by
        have h := (hKR hFire) jR hjR (Or.inr hFireR)
        rw [hNR] at h
        simpa [postStrip_F] using h
      have hAq : 3 + (jR : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
            ((postStrip n N).F.q : ℝ)) := by
        have h := (hAR hFire) jR hjR (Or.inr hFireR)
        rw [hNR] at h
        simpa [postStrip_F] using h
      have hUpperQ :=
        weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N)
          hqP hIP hBoxP
      exact weightedPostStrip_rightOutside_of_noSecondRowStrip n N jR hw
        hn hq hI hUpperQ hGw hRhoQ hAq hEps2
    · exact weightedPostStrip_rightOutside_of_noRowStrip n N hw hFire
  exact weightedRegionSpec_branch_eq_children_of_shifted_tangent
    n (postStrip n N) u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
    hpP hqP hIP hBoxP hBoxP' hTop hRight

/--
Spine-based weighted branch correctness with the start-entry assumptions
discharged from the parent branch's two child-start theorems.
The two sequences begin at the right and left Farey children of N2,
respectively, and meet at the current node N.
-/
theorem weightedRegionSpec_branch_eq_children_of_spines_from_parent
    (n : ℕ) (N2 N : Node)
    (hn : 0 < n) (hI2 : OffInv n N2) (hp2 : 0 < N2.F.p)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (uR vR4 vR5 : ℕ) (huR : 0 < uR) (hvR4 : 0 < vR4)
    (hRawR : uR + N2.c1 = N2.u4Raw n)
    (hV4R : (N2.Vfloor n uR).toNat = vR4)
    (hV5R : (N2.Vfloor n (uR + 1)).toNat = vR5)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL0 : NL 0 = N2.child2 (uR + 1 + vR5) vR5)
    (hNR0 : NR 0 = N2.child1 uR (uR + vR4))
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : ∀ j, j ≤ mL → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : ∀ j, j ≤ mR → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hvR5 : 0 < vR5 := by
    have hh := SL.hpos 0 (by omega)
    rw [hNL0] at hh
    simp only [Node.child2] at hh
    omega
  have hV5RInt : (vR5 : ℤ) = N2.Vfloor n (uR + 1) := by
    change (N2.Vfloor n (uR + 1)).toNat = vR5 at hV5R
    omega
  have hV4RInt : (vR4 : ℤ) = N2.Vfloor n uR := by
    change (N2.Vfloor n uR).toNat = vR4 at hV4R
    omega
  have hEntryL :=
    rightStart_weightedEntryBounds n hn N2 hI2 hp2
      uR vR5 huR hRawR hV5RInt hκ
  have hEntryR :=
    leftStart_weightedEntryBounds n hn N2 hI2 hp2
      uR vR4 huR hRawR hV4RInt hκ
  have heL : eps1 n (NL 0) ≤ 13 / 2 := by
    rw [hNL0]
    exact hEntryL.1
  have hgL : -3 < gOf n (NL 0) := by
    rw [hNL0]
    exact hEntryL.2
  have heR : eps2 n (NR 0) ≤ 13 / 2 := by
    rw [hNR0]
    exact hEntryR.1
  have hgwR : -3 < gwOf n (NR 0) := by
    rw [hNR0]
    exact hEntryR.2
  exact weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds
    n N NL NR mL mR jL jR SL SR hNL hjL hNR hjR
    heL hgL heR hgwR hBoxLPost hBoxRPost
    (fun _ j hj _ => hKL j hj)
    (fun _ j hj _ => hAL j hj)
    (fun _ j hj _ => hKR j hj)
    (fun _ j hj _ => hAR j hj)
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5 hn



/-- The left spine preserves the first Farey product p. -/
theorem leftSpine_p_constant
    (n : ℕ) (N : ℕ → Node) (m : ℕ)
    (S : IsLeftSpine n N m) :
    ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
  intro j
  induction j with
  | zero =>
      intro _
      rfl
  | succ j ih =>
      intro hj
      have hjm : j < m := by omega
      obtain ⟨u, v, hv, hstep⟩ := S.step j hjm
      have hprev := ih (by omega)
      calc
        (N (j + 1)).F.p =
            ((postStrip n (N j)).child1 u v).F.p := by rw [hstep]
        _ = (postStrip n (N j)).F.p := by
          simp [Node.child1]
        _ = (N j).F.p := by rw [postStrip_F]
        _ = (N 0).F.p := hprev

/-- The right spine preserves the second Farey product q. -/
theorem rightSpine_q_constant
    (n : ℕ) (N : ℕ → Node) (m : ℕ)
    (S : IsRightSpine n N m) :
    ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
  intro j
  induction j with
  | zero =>
      intro _
      rfl
  | succ j ih =>
      intro hj
      have hjm : j < m := by omega
      obtain ⟨u, v, hu, hstep⟩ := S.step j hjm
      have hprev := ih (by omega)
      calc
        (N (j + 1)).F.q =
            ((postStrip n (N j)).child2 u v).F.q := by rw [hstep]
        _ = (postStrip n (N j)).F.q := by
          simp [Node.child2]
        _ = (N j).F.q := by rw [postStrip_F]
        _ = (N 0).F.q := hprev

/--
Use the quantitative outputs of the strengthened left/right lineage
theorems directly. The Farey products p and q are constant along their
respective spines, so the uniform bounds at each index become the
pointwise hypotheses required by the weighted branch adapter.
-/
theorem weightedRegionSpec_branch_eq_children_of_spines_and_lineageBounds
    (n : ℕ) (N2 N : Node)
    (hn : 0 < n) (hI2 : OffInv n N2) (hp2 : 0 < N2.F.p)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (uR vR4 vR5 : ℕ) (huR : 0 < uR) (hvR4 : 0 < vR4)
    (hRawR : uR + N2.c1 = N2.u4Raw n)
    (hV4R : (N2.Vfloor n uR).toNat = vR4)
    (hV5R : (N2.Vfloor n (uR + 1)).toNat = vR5)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL0 : NL 0 = N2.child2 (uR + 1 + vR5) vR5)
    (hNR0 : NR 0 = N2.child1 uR (uR + vR4))
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKLeft : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL 0).F.p : ℝ) * n)))
    (hALeft : ∀ j, j ≤ mL → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL 0).F.p : ℝ) * n)) /
          ((NL 0).F.p : ℝ)))
    (hKRight : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR 0).F.q : ℝ) * n)))
    (hARight : ∀ j, j ≤ mR → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR 0).F.q : ℝ) * n)) /
          ((NR 0).F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hpConst := leftSpine_p_constant n NL mL SL
  have hqConst := rightSpine_q_constant n NR mR SR
  have hKL : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) := by
    intro j hj
    rw [hpConst j hj]
    exact hKLeft j hj
  have hAL : ∀ j, j ≤ mL → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)) := by
    intro j hj
    rw [hpConst j hj]
    exact hALeft j hj
  have hKR : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) := by
    intro j hj
    rw [hqConst j hj]
    exact hKRight j hj
  have hAR : ∀ j, j ≤ mR → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)) := by
    intro j hj
    rw [hqConst j hj]
    exact hARight j hj
  exact weightedRegionSpec_branch_eq_children_of_spines_from_parent
    n N2 N hn hI2 hp2 hκ uR vR4 vR5 huR hvR4 hRawR hV4R hV5R
    NL NR mL mR jL jR SL SR hNL0 hNR0 hNL hjL hNR hjR
    hBoxLPost hBoxRPost hKL hAL hKR hAR
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5



/--
Follow an actual left-child branch path through TreeSpan. At each visited
node, TreeSpan supplies the two span boxes at its post-strip node.
-/
theorem leftPath_Box2_of_TreeSpan
    (n C F m : ℕ) (N : ℕ → Node)
    (hTree : TreeSpan n C F (N 0)) (hmF : m < F)
    (hBranchL : ∀ j, j < m →
      ∃ w R, step n C (N j) = .branch w (N (j + 1)) R)
    (hBranchEnd : ∃ w L R, step n C (N m) = .branch w L R) :
    ∀ j, j ≤ m → Box2 n (postStrip n (N j)) := by
  have hTreeAt : ∀ j, j ≤ m → TreeSpan n C (F - j) (N j) := by
    intro j
    induction j with
    | zero =>
        intro _
        simpa using hTree
    | succ j ih =>
        intro hj
        have hjm : j < m := by omega
        obtain ⟨w, R, hstep⟩ := hBranchL j hjm
        have ht := ih (by omega)
        have hfuel : F - j = (F - (j + 1)) + 1 := by omega
        rw [hfuel] at ht
        simp only [TreeSpan, hstep] at ht
        exact ht.2.1
  intro j hj
  have hpositive : 0 < F - j := by omega
  have ht := hTreeAt j hj
  cases hfuel : F - j with
  | zero =>
      omega
  | succ f =>
      rw [hfuel] at ht
      have hBranch : ∃ w L R,
          step n C (N j) = Outcome.branch w L R := by
        by_cases hjm : j < m
        · obtain ⟨w, R, hstep⟩ := hBranchL j hjm
          exact ⟨w, N (j + 1), R, hstep⟩
        · have hjeq : j = m := by omega
          subst j
          exact hBranchEnd
      rcases hBranch with ⟨w, L, R, hstep⟩
      simp only [TreeSpan, hstep] at ht
      exact ht.1

/--
The symmetric actual right-child branch-path extraction from TreeSpan.
-/
theorem rightPath_Box2_of_TreeSpan
    (n C F m : ℕ) (N : ℕ → Node)
    (hTree : TreeSpan n C F (N 0)) (hmF : m < F)
    (hBranchR : ∀ j, j < m →
      ∃ w L, step n C (N j) = .branch w L (N (j + 1)))
    (hBranchEnd : ∃ w L R, step n C (N m) = .branch w L R) :
    ∀ j, j ≤ m → Box2 n (postStrip n (N j)) := by
  have hTreeAt : ∀ j, j ≤ m → TreeSpan n C (F - j) (N j) := by
    intro j
    induction j with
    | zero =>
        intro _
        simpa using hTree
    | succ j ih =>
        intro hj
        have hjm : j < m := by omega
        obtain ⟨w, L, hstep⟩ := hBranchR j hjm
        have ht := ih (by omega)
        have hfuel : F - j = (F - (j + 1)) + 1 := by omega
        rw [hfuel] at ht
        simp only [TreeSpan, hstep] at ht
        exact ht.2.2
  intro j hj
  have hpositive : 0 < F - j := by omega
  have ht := hTreeAt j hj
  cases hfuel : F - j with
  | zero =>
      omega
  | succ f =>
      rw [hfuel] at ht
      have hBranch : ∃ w L R,
          step n C (N j) = Outcome.branch w L R := by
        by_cases hjm : j < m
        · obtain ⟨w, L, hstep⟩ := hBranchR j hjm
          exact ⟨w, L, N (j + 1), hstep⟩
        · have hjeq : j = m := by omega
          subst j
          exact hBranchEnd
      rcases hBranch with ⟨w, L, R, hstep⟩
      simp only [TreeSpan, hstep] at ht
      exact ht.1

/--
Complete branch correctness assuming the actual left/right recursion paths
and TreeSpan certificates. The two box families are extracted from the
recursion tree rather than supplied independently.
-/
theorem weightedRegionSpec_branch_eq_children_of_treeSpines
    (n C : ℕ) (N2 N : Node)
    (hn : 0 < n) (hI2 : OffInv n N2) (hp2 : 0 < N2.F.p)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (uR vR4 vR5 : ℕ) (huR : 0 < uR) (hvR4 : 0 < vR4)
    (hRawR : uR + N2.c1 = N2.u4Raw n)
    (hV4R : (N2.Vfloor n uR).toNat = vR4)
    (hV5R : (N2.Vfloor n (uR + 1)).toNat = vR5)
    (NL NR : ℕ → Node) (mL mR jL jR FL FR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL0 : NL 0 = N2.child2 (uR + 1 + vR5) vR5)
    (hNR0 : NR 0 = N2.child1 uR (uR + vR4))
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (hTreeL : TreeSpan n C FL (NL 0)) (hmFL : mL < FL)
    (hBranchL : ∀ j, j < mL →
      ∃ w R, step n C (NL j) = .branch w (NL (j + 1)) R)
    (hBranchLEnd : ∃ w L R, step n C (NL mL) = .branch w L R)
    (hTreeR : TreeSpan n C FR (NR 0)) (hmFR : mR < FR)
    (hBranchR : ∀ j, j < mR →
      ∃ w L, step n C (NR j) = .branch w L (NR (j + 1)))
    (hBranchREnd : ∃ w L R, step n C (NR mR) = .branch w L R)
    (hKLeft : ∀ j, j ≤ mL →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL 0).F.p : ℝ) * n)))
    (hALeft : ∀ j, j ≤ mL → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL 0).F.p : ℝ) * n)) /
          ((NL 0).F.p : ℝ)))
    (hKRight : ∀ j, j ≤ mR →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR 0).F.q : ℝ) * n)))
    (hARight : ∀ j, j ≤ mR → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR 0).F.q : ℝ) * n)) /
          ((NR 0).F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hBoxesL := leftPath_Box2_of_TreeSpan n C FL mL NL hTreeL hmFL
    hBranchL hBranchLEnd
  have hBoxesR := rightPath_Box2_of_TreeSpan n C FR mR NR hTreeR hmFR
    hBranchR hBranchREnd
  have hBoxL : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)) := by
    intro j hj
    exact (hBoxesL j hj).2
  have hBoxR : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)) := by
    intro j hj
    exact (hBoxesR j hj).1
  exact weightedRegionSpec_branch_eq_children_of_spines_and_lineageBounds
    n N2 N hn hI2 hp2 hκ uR vR4 vR5 huR hvR4 hRawR hV4R hV5R
    NL NR mL mR jL jR SL SR hNL0 hNR0 hNL hjL hNR hjR
    hBoxL hBoxR hKLeft hALeft hKRight hARight
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5



/--
If the local recursion takes a genuine branch at threshold 10, then the
unstripped node has both dimensions at least 11. Each strip only decreases a
dimension, while a branch requires both post-strip dimensions to exceed 10.
-/
theorem step_branch_dims_ge_11
    (n : ℕ) (N : Node) (w : ℕ) (L R : Node)
    (hstep : step n 10 N = .branch w L R) :
    11 ≤ N.w ∧ 11 ≤ N.h := by
  have hN0 : ¬ (N.w = 0 ∨ N.h = 0) := by
    intro h
    simp [step, h] at hstep
  have hS0 : ¬ (strip1 n N).h = 0 := by
    intro h
    simp [step, hN0, h] at hstep
  have hP0 : ¬ ((postStrip n N).w = 0 ∨ (postStrip n N).h = 0) := by
    intro h
    simp [step, hN0, hS0, h] at hstep
  have hcore :
      stepCore n 10 (postStrip n N) = .branch w L R := by
    simpa [step, hN0, hS0, hP0] using hstep
  have hW : ¬ (postStrip n N).w ≤ 10 := by
    intro h
    simp [stepCore, h] at hcore
  have hH : ¬ (postStrip n N).h ≤ 10 := by
    intro h
    by_cases hw : (postStrip n N).w ≤ 10
    · simp [stepCore, hw] at hcore
    · simp [stepCore, hw, h] at hcore
  have hstrip1W : (strip1 n N).w = N.w := by
    unfold strip1
    split_ifs <;> rfl
  have hstrip1H : (strip1 n N).h ≤ N.h := by
    by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
    · simpa [strip1, hrow] using (Nat.sub_le N.h 1)
    · simp [strip1, hrow]
  have hstrip2W :
      (strip2 n (strip1 n N)).w ≤ (strip1 n N).w := by
    by_cases hcol :
        (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
    · simpa [strip2, hcol] using
        (Nat.sub_le (strip1 n N).w 1)
    · simp [strip2, hcol]
  have hstrip2H :
      (strip2 n (strip1 n N)).h = (strip1 n N).h := by
    unfold strip2
    split_ifs <;> rfl
  have hpostW : (postStrip n N).w ≤ N.w := by
    change (strip2 n (strip1 n N)).w ≤ N.w
    calc
      (strip2 n (strip1 n N)).w ≤ (strip1 n N).w := hstrip2W
      _ = N.w := hstrip1W
  have hpostH : (postStrip n N).h ≤ N.h := by
    change (strip2 n (strip1 n N)).h ≤ N.h
    calc
      (strip2 n (strip1 n N)).h = (strip1 n N).h := hstrip2H
      _ ≤ N.h := hstrip1H
  constructor <;> omega

/-- Every visited node of a left-child spine (including its branching
endpoint) has width at least 11. -/
theorem leftSpine_branch_width_ge_11
    (n : ℕ) (N : ℕ → Node) (m : ℕ)
    (hBranch : ∀ j, j < m →
      ∃ w R, step n 10 (N j) = .branch w (N (j + 1)) R)
    (hEnd : ∃ w L R, step n 10 (N m) = .branch w L R) :
    ∀ j, 1 ≤ j → j ≤ m → 11 ≤ (N j).w := by
  intro j hj1 hjm
  by_cases hjlt : j < m
  · obtain ⟨w, R, hs⟩ := hBranch j hjlt
    exact (step_branch_dims_ge_11 n (N j) w (N (j + 1)) R hs).1
  · have hjeq : j = m := by omega
    subst j
    obtain ⟨w, L, R, hs⟩ := hEnd
    exact (step_branch_dims_ge_11 n (N m) w L R hs).1

/-- Every visited node of a right-child spine (including its branching
endpoint) has height at least 11. -/
theorem rightSpine_branch_height_ge_11
    (n : ℕ) (N : ℕ → Node) (m : ℕ)
    (hBranch : ∀ j, j < m →
      ∃ w L, step n 10 (N j) = .branch w L (N (j + 1)))
    (hEnd : ∃ w L R, step n 10 (N m) = .branch w L R) :
    ∀ j, 1 ≤ j → j ≤ m → 11 ≤ (N j).h := by
  intro j hj1 hjm
  by_cases hjlt : j < m
  · obtain ⟨w, L, hs⟩ := hBranch j hjlt
    exact (step_branch_dims_ge_11 n (N j) w L (N (j + 1)) hs).2
  · have hjeq : j = m := by omega
    subst j
    obtain ⟨w, L, R, hs⟩ := hEnd
    exact (step_branch_dims_ge_11 n (N m) w L R hs).2




/--
Both boundary exclusions for a post-strip node follow from one no-second
strip estimate plus the fact that the opposite first strip did not fire.
This is the useful one-sided interface for recursion paths.
-/
theorem weightedPostStrip_edges_of_columnNoSecond_rowNoStrip
    (n : ℕ) (N : Node) (hw : 1 ≤ N.w)
    (hTop :
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hNoRow : ¬ N.H N.w 1 ≤ (n : ℤ)) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 ∧
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
  exact ⟨weightedPostStrip_rightOutside_of_noRowStrip n N hw hNoRow, hTop⟩

theorem weightedPostStrip_edges_of_rowNoSecond_columnNoStrip
    (n : ℕ) (N : Node)
    (hNoColumn :
      ¬ (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ))
    (hRight :
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) :
    (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 ∧
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
  exact ⟨hRight,
    weightedPostStrip_topOutside_of_noColumnStrip n N hNoColumn⟩



/--
Weighted branch correctness for a node on a left-child spine. The left
spine's one-strip theorem proves the post-strip top edge. The opposite
right edge is immediate when the first row strip did not fire.
-/
theorem weightedRegionSpec_branch_eq_children_of_leftSpine
    (n : ℕ) (N : Node) (NL : ℕ → Node) (m j : ℕ)
    (S : IsLeftSpine n NL m) (hj : j ≤ m) (hN : NL j = N)
    (hn : 0 < n) (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hBoxPost : ∀ k, k ≤ m → BoxAt' n (postStrip n (NL k)))
    (e0 : eps1 n (NL 0) ≤ 13 / 2)
    (g0 : -3 < gOf n (NL 0))
    (hK : ∀ k, k ≤ m →
      ((NL k).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NL k).F.p : ℝ) * n)))
    (hA : ∀ k, k ≤ m → 3 + (k : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL k).F.p : ℝ) * n)) /
          ((NL k).F.p : ℝ)))
    (hNoRow : ¬ N.H N.w 1 ≤ (n : ℤ))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hup : ∀ k, k ≤ m → FireCol n (NL k) →
      UpperOK n (strip1 n (NL k)) := by
    intro k hk hfire
    have hIk : OffInv n (NL k) := S.inv k hk
    have hpj : 0 < (strip1 n (NL k)).F.p := by
      rw [strip1_F]
      exact S.hp k hk
    have hNodeBox : BoxAt' n (NL k) :=
      (weightedBoxAt'_postStrip n (NL k) (S.hpos k hk)).1
        (hBoxPost k hk)
    have hBj : BoxAt' n (strip1 n (NL k)) :=
      (weightedBoxAt'_strip1 n (NL k) (S.hpos k hk)).2 hNodeBox
    have hUpper :=
      weightedV_upperRoot_of_OffInv_BoxAt' n (strip1 n (NL k))
        hpj (strip1_inv n (NL k) hIk) hBj
    simpa [UpperOK] using hUpper
  have hOne :=
    left_spine_one_strip_survival_wide n hn NL S e0 g0 hup hK hA
  have hChoice := hOne j hj
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hpostWle : (postStrip n N).w ≤ N.w := by
    calc
      (postStrip n N).w = (strip2 n (strip1 n N)).w := rfl
      _ ≤ (strip1 n N).w := by
        unfold strip2
        split_ifs <;> simp
      _ = N.w := by
        unfold strip1
        split_ifs <;> rfl
  have hwN : 1 ≤ N.w := by
    have hbound : u4 + 1 + v5 ≤ N.w := le_trans hu7w hpostWle
    omega
  have hBoxP : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N hwN).2 hBox
  have hBoxP' : BoxAt' n (postStrip n N) := by
    simpa [← hN] using hBoxPost j hj
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hUpper :=
    weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N) hpP hIP hBoxP'
  have hg := left_g_lower n NL S g0 j hj
  have hG : -3 - (j : ℝ) < gOf n (postStrip n N) := by
    rw [← hN, gOf_postStrip n _ (S.hpos j hj)]
    exact hg
  have hEps1 : eps1 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hN, eps1_post_exact]
    by_cases hf : FireCol n (NL j)
    · rw [if_pos hf, hChoice.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoice.1 with he | he <;> linarith
  have hKj := hK j hj
  rw [hN] at hKj
  have hRho : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) := by
    simpa [postStrip_F] using hKj
  have hAj := hA j hj
  rw [hN] at hAj
  have hDepth : 3 + (j : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
        ((postStrip n N).F.p : ℝ)) := by
    simpa [postStrip_F] using hAj
  have hTop :=
    weightedPostStrip_topOutside_of_noSecondColumnStrip n N j
      hn hp hI hUpper hG hRho hDepth hEps1
  have hRight :=
    weightedPostStrip_rightOutside_of_noRowStrip n N hwN hNoRow
  exact weightedRegionSpec_branch_eq_children_of_shifted_tangent
    n (postStrip n N) u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
    hpP hqP hIP hBoxP hBoxP' hTop hRight

/--
Mirror weighted branch correctness for a node on a right-child spine. The
right spine proves the post-strip right edge; the opposite top edge is
immediate when the first column strip did not fire.
-/
theorem weightedRegionSpec_branch_eq_children_of_rightSpine
    (n : ℕ) (N : Node) (NR : ℕ → Node) (m j : ℕ)
    (S : IsRightSpine n NR m) (hj : j ≤ m) (hN : NR j = N)
    (hn : 0 < n) (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hBoxPost : ∀ k, k ≤ m → BoxAt n (postStrip n (NR k)))
    (e0 : eps2 n (NR 0) ≤ 13 / 2)
    (gw0 : -3 < gwOf n (NR 0))
    (hK : ∀ k, k ≤ m →
      ((NR k).F.K : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt (Real.sqrt (((NR k).F.q : ℝ) * n)))
    (hA : ∀ k, k ≤ m → 3 + (k : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR k).F.q : ℝ) * n)) /
          ((NR k).F.q : ℝ)))
    (hNoColumn :
      ¬ (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5) :
    Node.weightedRegionSpec n (postStrip n N) =
      weightedPolygonN n (postStrip n N) (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n ((postStrip n N).child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n ((postStrip n N).child2 (u4 + 1 + v5) v5) := by
  have hup : ∀ k, k ≤ m → FireRow n (NR k) →
      UpperOKRow n (NR k) := by
    intro k hk hfire
    have hIk : OffInv n (NR k) := S.inv k hk
    have hqk : 0 < (NR k).F.q := S.hq k hk
    have hNodeBox : BoxAt n (NR k) :=
      (weightedBoxAt_postStrip n (NR k) (S.hpos k hk)).1
        (hBoxPost k hk)
    have hUpper :=
      weightedU_upperRoot_of_OffInv_BoxAt n (NR k) hqk hIk hNodeBox
    simpa [UpperOKRow] using hUpper
  have hOne :=
    right_spine_one_strip_survival_wide n hn NR S e0 gw0 hup hK hA
  have hChoice := hOne j hj
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hBoxP : BoxAt n (postStrip n N) := by
    simpa [← hN] using hBoxPost j hj
  have hpostHle : (postStrip n N).h ≤ N.h := by
    calc
      (postStrip n N).h = (strip2 n (strip1 n N)).h := rfl
      _ = (strip1 n N).h := by
        unfold strip2
        split_ifs <;> rfl
      _ ≤ N.h := by
        unfold strip1
        split_ifs <;> simp
  have hhN : 1 ≤ N.h := by
    have hbound : u4 + v4 ≤ N.h := le_trans hv6h hpostHle
    omega
  have hBoxP' : BoxAt' n (postStrip n N) :=
    (weightedBoxAt'_postStrip n N hhN).2 hBox'
  have hUpper :=
    weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N) hqP hIP hBoxP
  have hgw := right_gw_lower n NR S gw0 j hj
  have hGw : -3 - (j : ℝ) < gwOf n (postStrip n N) := by
    rw [← hN, gwOf_postStrip n _ (S.hpos j hj)]
    exact hgw
  have hEps2 : eps2 n (postStrip n N) ≤ 15 / 2 := by
    rw [← hN, eps2_post_exact]
    by_cases hf : FireRow n (NR j)
    · rw [if_pos hf, hChoice.2 hf]
      linarith
    · rw [if_neg hf]
      rcases hChoice.1 with he | he <;> linarith
  have hKj := hK j hj
  rw [hN] at hKj
  have hRho : ((postStrip n N).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) := by
    simpa [postStrip_F] using hKj
  have hAj := hA j hj
  rw [hN] at hAj
  have hDepth : 3 + (j : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
        ((postStrip n N).F.q : ℝ)) := by
    simpa [postStrip_F] using hAj
  have hTop :=
    weightedPostStrip_topOutside_of_noColumnStrip n N hNoColumn
  have hwN : 0 < N.w := by
    rw [← hN]
    exact Nat.zero_lt_of_lt (S.hpos j hj)
  have hRight :=
    weightedPostStrip_rightOutside_of_noSecondRowStrip n N j hwN
      hn hq hI hUpper hGw hRho hDepth hEps2
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  exact weightedRegionSpec_branch_eq_children_of_shifted_tangent
    n (postStrip n N) u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
    hpP hqP hIP hBoxP hBoxP' hTop hRight

/-- Hyperbola coordinate transport for a left Farey child. -/
private theorem weightedLeftChild_H_parent
    (P : Node) (u4 v6 u v : ℕ)
    (hu : u ≤ u4) (hu4v6 : u4 ≤ v6) :
    (P.child1 u4 v6).H u v = P.H u (v + v6 - u) := by
  calc
    (P.child1 u4 v6).H u v =
        (P.child1 u4 v6).weightedX u v *
          (P.child1 u4 v6).weightedY u v :=
      Node.H_eq_weightedX_mul_weightedY _ _ _
    _ = P.weightedX u (v + v6 - u) *
          P.weightedY u (v + v6 - u) := by
      rw [Node.child1_weightedX P u4 v6 u v hu hu4v6,
        Node.child1_weightedY P u4 v6 u v hu hu4v6]
    _ = P.H u (v + v6 - u) :=
      (Node.H_eq_weightedX_mul_weightedY _ _ _).symm

/--
On arrival at a genuine left child, its first row is outside the hyperbola.
The endpoint of that row maps back to the parent point immediately above
the exact Vfloor cutoff at column u4.
-/
theorem weightedLeftChild_firstRowOutside
    (n : ℕ) (P : Node) (u4 v4 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4)
    (hu4w : u4 ≤ P.w) (hv6h : u4 + v4 ≤ P.h)
    (hp : 0 < P.F.p) (hI : OffInv n P) (hBox' : BoxAt' n P)
    (hV4 : (P.Vfloor n u4).toNat = v4) :
    ¬ (P.child1 u4 (u4 + v4)).H
        (P.child1 u4 (u4 + v4)).w 1 ≤ (n : ℤ) := by
  have hu4mem : u4 ∈ Finset.Icc (1 : ℕ) P.w :=
    Finset.mem_Icc.mpr ⟨by omega, hu4w⟩
  have hvNext : v4 + 1 ∈ Finset.Icc (1 : ℕ) P.h := by
    apply Finset.mem_Icc.mpr
    constructor
    · omega
    · have hu4pos : 1 ≤ u4 := by omega
      have hv4lt : v4 + 1 ≤ u4 + v4 := by omega
      exact le_trans hv4lt hv6h
  have hiff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n P u4 hu4mem hp hI hBox'
  have hNoV : ¬ v4 + 1 ≤ (P.Vfloor n u4).toNat := by
    rw [hV4]
    omega
  have hOutside : (n : ℤ) < P.H u4 (v4 + 1) := by
    by_contra h
    have hcut := (hiff (v4 + 1) hvNext).mp (le_of_not_gt h)
    exact hNoV hcut
  have hChild :
      (P.child1 u4 (u4 + v4)).H u4 1 =
        P.H u4 (v4 + 1) := by
    have hu4le : u4 ≤ u4 + v4 := by omega
    rw [weightedLeftChild_H_parent P u4 (u4 + v4) u4 1
      (by omega) hu4le]
    congr 1
    omega
  have hWidth : (P.child1 u4 (u4 + v4)).w = u4 := rfl
  rw [hWidth, hChild]
  exact not_le_of_gt hOutside



/--
A proved branch cover propagates all four edge exclusions needed by the
children. For the left child, the top edge is inherited from hCover and
the right edge is just beyond the parent's exact Vfloor cutoff at u4.
For the right child, both edges map to parent points violating hCover.
-/
theorem weightedChild_boundaries_of_branchCover
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5v4 : v5 ≤ v4)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hBox' : BoxAt' n N)
    (hV4 : (N.Vfloor n u4).toNat = v4)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w)) :
    (¬ (N.child1 u4 (u4 + v4)).H
        (N.child1 u4 (u4 + v4)).w 1 ≤ (n : ℤ) ∧
      (∀ u ∈ Finset.Icc (1 : ℕ) (N.child1 u4 (u4 + v4)).w,
        (n : ℤ) < (N.child1 u4 (u4 + v4)).H u
          ((N.child1 u4 (u4 + v4)).h + 1))) ∧
    ((∀ v ∈ Finset.Icc (1 : ℕ) (N.child2 (u4 + 1 + v5) v5).h,
        (n : ℤ) < (N.child2 (u4 + 1 + v5) v5).H
          ((N.child2 (u4 + 1 + v5) v5).w + 1) v) ∧
      (∀ u ∈ Finset.Icc (1 : ℕ) (N.child2 (u4 + 1 + v5) v5).w,
        (n : ℤ) < (N.child2 (u4 + 1 + v5) v5).H u
          ((N.child2 (u4 + 1 + v5) v5).h + 1))) := by
  have hLeftRight :=
    weightedLeftChild_firstRowOutside n N u4 v4
      hu4 hv4 (by omega) hv6h hp hI hBox' hV4
  have hLeftTop :=
    weightedChild1_topOutside_of_hCover n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hv5v4 hCover
  have hRightTop :=
    weightedChild2_topOutside_of_hCover n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hv5v4 hCover
  have hRightRight :=
    weightedChild2_rightOutside_of_hCover n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hv5v4 hCover
  exact ⟨⟨hLeftRight, hLeftTop⟩,
    ⟨hRightRight, hRightTop⟩⟩



/--
The entire right boundary of a left child is outside the parent region:
it maps to parent column u4 strictly above Vfloor(u4)=v4.
This is the all-rows form needed to bound Ufloor by the child width.
-/
private theorem weightedLeftChild_H_parent_of_natBound
    (P : Node) (u4 v6 u v : ℕ)
    (hu4v6 : u4 ≤ v6) (hsub : u ≤ v + v6) :
    (P.child1 u4 v6).H u v = P.H u (v + v6 - u) := by
  have hX :
      (P.child1 u4 v6).weightedX u v =
        P.weightedX u (v + v6 - u) := by
    simp [Node.weightedX, Node.tt, Node.ss, Node.child1, Farey.leftChild]
    rw [Nat.cast_sub hsub]
    push_cast
    ring_nf
  have hY :
      (P.child1 u4 v6).weightedY u v =
        P.weightedY u (v + v6 - u) := by
    simp [Node.weightedY, Node.tt, Node.ss, Node.child1, Farey.leftChild]
    rw [Nat.cast_sub hsub]
    push_cast
    ring_nf
  calc
    (P.child1 u4 v6).H u v =
        (P.child1 u4 v6).weightedX u v *
          (P.child1 u4 v6).weightedY u v :=
      Node.H_eq_weightedX_mul_weightedY _ _ _
    _ = P.weightedX u (v + v6 - u) *
          P.weightedY u (v + v6 - u) := by rw [hX, hY]
    _ = P.H u (v + v6 - u) :=
      (Node.H_eq_weightedX_mul_weightedY _ _ _).symm

/--
The entire column immediately to the right of a left child is outside the
parent region, provided the adjacent tangent floors drop strictly
(v5 < v4). Its points map to parent column u4+1 at or above v4.
This is the all-rows boundary needed for the child's Ufloor cutoff.

The last column inside a left child is outside the parent region, with
no strict comparison between the adjacent floors. Its parent coordinates
are (u4, v + v4), which lie strictly above Vfloor(u4)=v4.
This is the boundary needed for the child's inside bottom-right corner and
remains valid when Vfloor(u4+1)=Vfloor(u4).
-/
theorem weightedLeftChild_rightmostColumnOutside
    (n : ℕ) (P : Node) (u4 v4 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4)
    (hu4w : u4 ≤ P.w)
    (hv6h : u4 + v4 ≤ P.h)
    (hp : 0 < P.F.p) (hI : OffInv n P) (hBox' : BoxAt' n P)
    (hV4 : (P.Vfloor n u4).toNat = v4) :
    ∀ v ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).h,
      (n : ℤ) < (P.child1 u4 (u4 + v4)).H
        (P.child1 u4 (u4 + v4)).w v := by
  intro v hv
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hu4mem : u4 ∈ Finset.Icc (1 : ℕ) P.w :=
    Finset.mem_Icc.mpr ⟨by omega, hu4w⟩
  have hvParent : v + v4 ∈ Finset.Icc (1 : ℕ) P.h := by
    apply Finset.mem_Icc.mpr
    constructor
    · omega
    · have hvBound : v ≤ P.h - (u4 + v4) := by
        simpa [Node.child1] using (Finset.mem_Icc.mp hv).2
      omega
  have hiff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n P u4 hu4mem hp hI hBox'
  have hNoV : ¬ v + v4 ≤ (P.Vfloor n u4).toNat := by
    rw [hV4]
    omega
  have hOutside : (n : ℤ) < P.H u4 (v + v4) := by
    by_contra h
    have hcut := (hiff (v + v4) hvParent).mp (le_of_not_gt h)
    exact hNoV hcut
  have hsub : u4 ≤ v + (u4 + v4) := by omega
  have hChild :
      (P.child1 u4 (u4 + v4)).H u4 v =
        P.H u4 (v + v4) := by
    rw [weightedLeftChild_H_parent_of_natBound P u4 (u4 + v4)
      u4 v (by omega) hsub]
    congr 1
    omega
  have hWidth : (P.child1 u4 (u4 + v4)).w = u4 := rfl
  rw [hWidth, hChild]
  exact hOutside


theorem weightedLeftChild_rightOutside
    (n : ℕ) (P : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hu7w : u4 + 1 + v5 ≤ P.w)
    (hv6h : u4 + v4 ≤ P.h)
    (hv5ltv4 : v5 < v4)
    (hp : 0 < P.F.p) (hI : OffInv n P) (hBox' : BoxAt' n P)
    (hV5 : (P.Vfloor n (u4 + 1)).toNat = v5) :
    ∀ v ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).h,
      (n : ℤ) <
        (P.child1 u4 (u4 + v4)).H
          ((P.child1 u4 (u4 + v4)).w + 1) v := by
  intro v hv
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have huParent : u4 + 1 ∈ Finset.Icc (1 : ℕ) P.w := by
    apply Finset.mem_Icc.mpr
    constructor <;> omega
  let vParent : ℕ := v + v4 - 1
  have hvParentEq : vParent = v + v4 - 1 := rfl
  have hvParent : vParent ∈ Finset.Icc (1 : ℕ) P.h := by
    apply Finset.mem_Icc.mpr
    constructor
    · rw [hvParentEq]
      omega
    · have hvBound : v ≤ P.h - (u4 + v4) := by
        simpa [Node.child1] using (Finset.mem_Icc.mp hv).2
      rw [hvParentEq]
      omega
  have hiff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n P (u4 + 1) huParent hp hI hBox'
  have hNoV : ¬ vParent ≤ (P.Vfloor n (u4 + 1)).toNat := by
    rw [hV5]
    have hparentGt : v5 < vParent := by
      rw [hvParentEq]
      omega
    exact not_le_of_gt hparentGt
  have hOutside : (n : ℤ) < P.H (u4 + 1) vParent := by
    by_contra h
    have hcut := (hiff vParent hvParent).mp (le_of_not_gt h)
    exact hNoV hcut
  have hsub : u4 + 1 ≤ v + (u4 + v4) := by omega
  have hChild :
      (P.child1 u4 (u4 + v4)).H (u4 + 1) v =
        P.H (u4 + 1) vParent := by
    rw [weightedLeftChild_H_parent_of_natBound P u4 (u4 + v4)
      (u4 + 1) v (by omega) hsub]
    rw [hvParentEq]
    congr 1
    omega
  have hWidth : (P.child1 u4 (u4 + v4)).w = u4 := rfl
  rw [hWidth, hChild]
  exact hOutside
/--
A branch cover propagates the complete outside strips bounding both
children's terminal floor cutoffs.  For the left child the right strip is
obtained from Vfloor at u4; for the right child both strips come from hCover.
-/
theorem weightedChild_floorBoundary_of_branchCover
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5v4 : v5 < v4)
    (hp : 0 < N.F.p) (hI : OffInv n N)
    (hBox' : BoxAt' n N)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w)) :
    (∀ v ∈ Finset.Icc (1 : ℕ) (N.child1 u4 (u4 + v4)).h,
      (n : ℤ) <
        (N.child1 u4 (u4 + v4)).H
          ((N.child1 u4 (u4 + v4)).w + 1) v) ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) (N.child1 u4 (u4 + v4)).w,
      (n : ℤ) <
        (N.child1 u4 (u4 + v4)).H u
          ((N.child1 u4 (u4 + v4)).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) (N.child2 (u4 + 1 + v5) v5).h,
      (n : ℤ) <
        (N.child2 (u4 + 1 + v5) v5).H
          ((N.child2 (u4 + 1 + v5) v5).w + 1) v) ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) (N.child2 (u4 + 1 + v5) v5).w,
      (n : ℤ) <
        (N.child2 (u4 + 1 + v5) v5).H u
          ((N.child2 (u4 + 1 + v5) v5).h + 1) ) := by
  have hLeftRight :=
    weightedLeftChild_rightOutside n N u4 v4 v5
      hu4 hv4 hv5 hu7w hv6h hv5v4 hp hI hBox' hV5
  have hLeftTop :=
    weightedChild1_topOutside_of_hCover n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w (le_of_lt hv5v4) hCover
  have hRightTop :=
    weightedChild2_topOutside_of_hCover n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w (le_of_lt hv5v4) hCover
  have hRightRight :=
    weightedChild2_rightOutside_of_hCover n N u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w (le_of_lt hv5v4) hCover
  exact ⟨hLeftRight, hLeftTop, hRightRight, hRightTop⟩



/--
A node whose exact Vfloor and Ufloor cutoffs stay inside its rectangle has
both closed terminal formulas equal to its filtered region specification.
The OffInv and span-box hypotheses provide the exact floor characterizations.
-/
theorem weightedTerminalFormulas_eq_regionSpec_of_boundary
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hVbound : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h)
    (hUbound : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w) :
    weightedTerminalColumns n N = Node.weightedRegionSpec n N ∧
      weightedTerminalRows n N = Node.weightedRegionSpec n N := by
  have hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat) := by
    intro u hu v hv
    exact weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox' v hv
  have hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat) := by
    intro v hv u hu
    exact weightedUfloor_iff_of_OffInv_BoxAt n N v hv hq hI hBox u hu
  exact ⟨weightedTerminalColumns_eq_regionSpec_of_Vfloor n N hV hVbound,
    weightedTerminalRows_eq_regionSpec_of_Ufloor n N hU hUbound⟩

/--
The terminal branch of weightedRun chooses one of the two closed formulas;
under the exact floor characterizations and cutoff bounds either choice
equals the full node region specification.
-/
theorem weightedTerminalChoice_eq_regionSpec_of_boundary
    (n C : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hVbound : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h)
    (hUbound : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w) :
    (if N.w ≤ C then weightedTerminalColumns n N
      else weightedTerminalRows n N) = Node.weightedRegionSpec n N := by
  have hBoth :=
    weightedTerminalFormulas_eq_regionSpec_of_boundary n N
      hp hq hI hBox hBox' hVbound hUbound
  split_ifs
  · exact hBoth.1
  · exact hBoth.2



/--
The smaller-axis fallback is exact under the same floor characterization
and cutoff bounds, selecting the corresponding terminal-column or
terminal-row closed form.
-/
theorem weightedFallback_eq_regionSpec_of_boundary
    (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hVbound : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h)
    (hUbound : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w) :
    weightedFallback n N = Node.weightedRegionSpec n N := by
  have hBoth :=
    weightedTerminalFormulas_eq_regionSpec_of_boundary n N
      hp hq hI hBox hBox' hVbound hUbound
  unfold weightedFallback
  split_ifs
  · exact hBoth.1
  · exact hBoth.2



/-! ### Turning strip endpoint tests into whole-strip feasibility -/

/--
On a node satisfying the offset invariant and the horizontal span box, the
endpoint test used by `strip1` certifies every point of the first row.
The exact Ufloor characterization makes the feasible part of that row an
initial interval in u.
-/
theorem weightedStrip1_row_under_of_endpoint
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hq : 0 < N.F.q) (hI : OffInv n N) (hBox : BoxAt n N)
    (hEndpoint : N.H N.w 1 ≤ (n : ℤ)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      N.H u 1 ≤ (n : ℤ) := by
  have hiff := weightedUfloor_iff_of_OffInv_BoxAt n N 1
    (Finset.mem_Icc.mpr ⟨by omega, hh⟩) hq hI hBox
  have hEnd : N.w ≤ (N.Ufloor n 1).toNat :=
    (hiff N.w (Finset.mem_Icc.mpr ⟨hw, le_rfl⟩)).mp hEndpoint
  intro u hu
  exact (hiff u hu).mpr (le_trans (Finset.mem_Icc.mp hu).2 hEnd)

/--
The column analogue: under the offset invariant and vertical span box, the
endpoint test used by `strip2` certifies every point of the first column.
-/
theorem weightedStrip2_column_under_of_endpoint
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hp : 0 < N.F.p) (hI : OffInv n N) (hBox' : BoxAt' n N)
    (hEndpoint : N.H 1 N.h ≤ (n : ℤ)) :
    ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      N.H 1 v ≤ (n : ℤ) := by
  have hiff := weightedVfloor_iff_of_OffInv_BoxAt' n N 1
    (Finset.mem_Icc.mpr ⟨by omega, hw⟩) hp hI hBox'
  have hEnd : N.h ≤ (N.Vfloor n 1).toNat :=
    (hiff N.h (Finset.mem_Icc.mpr ⟨hh, le_rfl⟩)).mp hEndpoint
  intro v hv
  exact (hiff v hv).mpr (le_trans (Finset.mem_Icc.mp hv).2 hEnd)


end Sladkey
end DirichletDivisor

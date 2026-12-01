import DirichletDivisor.Sladkey.WeightedDiagonalGeometry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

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
  let A : ℝ := K + 2 * p
  let r1 : ℝ := Real.sqrt (t1 ^ 2 - 4 * p * n)
  let r2 : ℝ := Real.sqrt (t2 ^ 2 - 4 * p * n)
  have hA : 0 < A := by dsimp [A]; positivity
  have ht2 : 0 < t2 := lt_of_lt_of_le ht1 ht12
  have htang1 : D * t1 ^ 2 ≤ A ^ 2 * n := by
    dsimp [A] at *
    have htSq : t1 ^ 2 ≤ t2 ^ 2 := by
      nlinarith [mul_nonneg (t2 - t1) (t2 + t1)]
    exact le_trans (mul_le_mul_of_nonneg_left htSq hD.le) hTang
  have hr1sq : r1 ^ 2 = t1 ^ 2 - 4 * p * n := by
    dsimp [r1]
    exact Real.sq_sqrt (le_of_lt hd1)
  have hr2sq : r2 ^ 2 = t2 ^ 2 - 4 * p * n := by
    dsimp [r2]
    exact Real.sq_sqrt (le_of_lt hd2)
  have hr1pos : 0 < r1 := by
    dsimp [r1]
    exact Real.sqrt_pos.2 hd1
  have hr2pos : 0 < r2 := by
    dsimp [r2]
    exact Real.sqrt_pos.2 hd2
  have hroot1 : A * r1 ≤ t1 := by
    by_contra h
    have hlt : t1 < A * r1 := lt_of_not_ge h
    have hsq := mul_self_lt_mul_self (le_of_lt ht1) hlt
    dsimp [A] at hA2 htang1
    nlinarith [hr1sq, hsq, hA2, htang1]
  have hroot2 : A * r2 ≤ t2 := by
    by_contra h
    have hlt : t2 < A * r2 := lt_of_not_ge h
    have hsq := mul_self_lt_mul_self (le_of_lt ht2) hlt
    dsimp [A] at hA2 hTang
    nlinarith [hr2sq, hsq, hA2, hTang]
  have hsum : A * (r1 + r2) ≤ t1 + t2 := by
    nlinarith [hroot1, hroot2]
  have hconj : (r2 - r1) * (r2 + r1) =
      (t2 - t1) * (t2 + t1) := by
    rw [hr1sq, hr2sq]
    ring
  have hmul := mul_le_mul_of_nonneg_left hsum (sub_nonneg.mpr ht12)
  have hgapmul :
      A * (t2 - t1) * (r2 + r1) ≤ (r2 - r1) * (r2 + r1) := by
    calc
      A * (t2 - t1) * (r2 + r1) =
          (t2 - t1) * (A * (r1 + r2)) := by ring
      _ ≤ (t2 - t1) * (t1 + t2) := hmul
      _ = (r2 - r1) * (r2 + r1) := hconj.symm
  have hgap : A * (t2 - t1) ≤ r2 - r1 :=
    (le_of_mul_le_mul_right hgapmul (add_pos hr1pos hr2pos))
  dsimp [A] at hgap
  dsimp [r1, r2]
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
    dsimp [DR]
    have := N.F.D_eq
    have hK := N.F.K_pos
    omega
  have hnR : 0 ≤ nR := by positivity
  have ht1 : 0 < t1 := by
    dsimp [t1]
    positivity
  have ht12 : t1 ≤ t2 := by
    dsimp [t1, t2]
    exact_mod_cast (show u1 + N.c1 ≤ u2 + N.c1 by omega)
  have hd1 : 0 < t1 ^ 2 - 4 * pR * nR := by
    have hoff := hI.1
    dsimp [pR, nR, t1]
    exact_mod_cast (by
      have ht : N.c1 + 1 ≤ u1 + N.c1 := by omega
      have hs := Nat.pow_le_pow_left ht 2
      omega)
  have hd2 : 0 < t2 ^ 2 - 4 * pR * nR := by
    have hoff := hI.1
    dsimp [pR, nR, t2]
    exact_mod_cast (by
      have ht : N.c1 + 1 ≤ u2 + N.c1 := by omega
      have hs := Nat.pow_le_pow_left ht 2
      omega)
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
    have hcast : (u1 + k : ℕ) = u2 := hk
    dsimp [t1, t2]
    push_cast
    omega
  have hShiftR :
      (A1 : ℝ) - Real.sqrt (d1 : ℝ) ≥
        (A2 : ℝ) - Real.sqrt (d2 : ℝ) + (k : ℝ) * (den : ℝ) := by
    rw [hA1R, hA2R, hd1R, hd2R, hdenR, hkR]
    exact hReal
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
  let A : ℕ := (N.F.K + 2 * N.F.p) ^ 2 * n
  let D : ℕ := N.F.D
  have hD : 0 < D := by
    dsimp [D]
    have := N.F.D_eq
    have hK := N.F.K_pos
    omega
  have hroot : (Nat.sqrt (A / D)) ^ 2 ≤ A / D :=
    Nat.sqrt_le' (A / D)
  have hdiv : A / D * D ≤ A := Nat.div_mul_le_self A D
  have hraw :
      D * (N.u4Raw n) ^ 2 ≤ A := by
    dsimp [N.u4Raw, A, D] at *
    calc
      N.F.D * (Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D)) ^ 2 ≤
          N.F.D * ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) :=
        Nat.mul_le_mul_left _ hroot
      _ = ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D) * N.F.D := by ring
      _ ≤ (N.F.K + 2 * N.F.p) ^ 2 * n := hdiv
  have hle : u + N.c1 ≤ N.u4Raw n := hu
  have hpow := Nat.pow_le_pow_left hle 2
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
  have hu4 : u ≤ u4 := (Finset.mem_Icc.mp hu).2
  have huMem : u ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨hu1, le_trans hu4 hu4w⟩
  have hvLe : v ≤ N.h := by omega
  have hvMem : v ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨(Finset.mem_Icc.mp hv).1, hvLe⟩
  have hu4Mem : u4 ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨by omega, hu4w⟩
  have hv4Mem : v4 ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨hv4, by omega⟩
  have hViff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u huMem hp hI hBox
  have hV4iff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u4 hu4Mem hp hI hBox
  have hCorner : N.H u4 v4 ≤ (n : ℤ) :=
    (hV4iff v4 hv4Mem).2 (by simp [hV4])
  have hTang := weightedU4Raw_tangent_bound n N u4 hRaw
  have hShift :=
    weightedVfloor_shift_antitone_of_tangent n N u u4 hu1 hu4 hp hI hTang
  have hFloor4 : N.Vfloor n u4 = (v4 : ℤ) := by
    change (N.Vfloor n u4).toNat = v4 at hV4
    omega
  have huv : u + v ≤ u4 + v4 := by
    have hv' := (Finset.mem_Icc.mp hv).2
    omega
  have hcutInt : (v : ℤ) ≤ N.Vfloor n u := by
    rw [hFloor4] at hShift
    omega
  have hcut :=
    (weighted_nat_le_toNat_iff v (by omega) (N.Vfloor n u)).2 hcutInt
  exact (hViff v hvMem).mpr hcut


end Sladkey
end DirichletDivisor

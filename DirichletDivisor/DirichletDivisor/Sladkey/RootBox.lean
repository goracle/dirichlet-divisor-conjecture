import DirichletDivisor.Sladkey.RightBox
import DirichletDivisor.Sladkey.RootEntry
import DirichletDivisor.Sladkey.SpineEntryRoot

set_option linter.style.whitespace false

/-!
# Sladkey: the span-law box at a root (span_law Prop. 2, root row: `g = ε − 1 − θ < 0`)

At a root `mkRoot s w h c₁ c₂` (`p = s+1`, `q = s`, `K = 2s+1`), with `x₅ = ⌊√(n/(s+1))⌋ + 1`,
`Y₅ = ⌊n/x₅⌋`, `d = x₅ − X ∈ (0, 1]`, `X = √(n/(s+1))`:

`h + c₂ − (2s+1) X ≤ (s+1) d²/x₅ − d ≤ 0`   as soon as  `s + 1 ≤ x₅`,

and the mirror for the width with `X₂ = ⌊√(n/s)⌋ ≥ s`.  Both follow from the exact identities of
`RootEntry` (`root_core`, `root_core2`) plus `Y ≤ n/x`.

The only new input is the size condition on roots `s² (s+1) ≤ n` (the Python's roots have
`s ≤ 0.63 n^(1/3)`; the paper's "`κ_p ≤ 1/2` at roots").

* `root_le1`, `root_le2` : the real inequalities;
* `root_boxAt'`, `root_boxAt` : `BoxAt'` / `BoxAt` at the root;
* `root_box2_post` : `Box2` at the post-strip root.
-/

namespace DirichletDivisor
namespace Sladkey

theorem root_le1 (n s x5 Y : ℕ) (hx5 : 0 < x5) (hY : Y = n / x5) (X : ℝ)
    (hX : X = Real.sqrt ((n : ℝ) / ((s : ℝ) + 1))) (hlo : X < x5) (hhi : (x5 : ℝ) ≤ X + 1)
    (hsx : s + 1 ≤ x5) :
    (s : ℝ) * x5 + Y - (2 * s + 1) * X ≤ 0 := by
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hX2 : X ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := by
    rw [hX]; exact Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = ((s : ℝ) + 1) * X ^ 2 := by rw [hX2]; field_simp
  have hx : (0 : ℝ) < x5 := by exact_mod_cast hx5
  have hY' : (Y : ℝ) ≤ (n : ℝ) / x5 := by
    rw [hY]; exact Nat.cast_div_le
  have key : (s : ℝ) * x5 + (n : ℝ) / x5 - (2 * s + 1) * X + (x5 - X)
      = ((s : ℝ) + 1) * (x5 - X) ^ 2 / x5 := by
    rw [hn]; field_simp; ring
  have hsxR : (s : ℝ) + 1 ≤ x5 := by exact_mod_cast hsx
  have hd0 : 0 ≤ (x5 : ℝ) - X := by linarith
  have hd1 : (x5 : ℝ) - X ≤ 1 := by linarith
  have hs0 : (0 : ℝ) ≤ (s : ℝ) + 1 := ha.le
  have a : ((s : ℝ) + 1) * ((x5 : ℝ) - X) ≤ x5 := by
    nlinarith [mul_nonneg hs0 (sub_nonneg.2 hd1)]
  have h1 : ((s : ℝ) + 1) * ((x5 : ℝ) - X) ^ 2 / x5 ≤ (x5 : ℝ) - X := by
    rw [div_le_iff₀ hx]
    nlinarith [mul_le_mul_of_nonneg_left a hd0]
  linarith

theorem root_le2 (n s x Y : ℕ) (hx : 0 < x) (hY : Y = n / x) (X : ℝ)
    (hX : X = Real.sqrt ((n : ℝ) / (s : ℝ))) (hs : 1 ≤ s) (hlo : (x : ℝ) ≤ X) (hhi : X < x + 1)
    (hsx : s ≤ x) :
    ((s : ℝ) + 1) * x + Y - (2 * s + 1) * X ≤ 0 := by
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have hX2 : X ^ 2 = (n : ℝ) / (s : ℝ) := by
    rw [hX]; exact Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = (s : ℝ) * X ^ 2 := by rw [hX2]; field_simp
  have hx0 : (0 : ℝ) < x := by exact_mod_cast hx
  have hY' : (Y : ℝ) ≤ (n : ℝ) / x := by
    rw [hY]; exact Nat.cast_div_le
  have key : ((s : ℝ) + 1) * x + (n : ℝ) / x - (2 * s + 1) * X + (X - x)
      = (s : ℝ) * (x - X) ^ 2 / x := by
    rw [hn]; field_simp; ring
  have hsxR : (s : ℝ) ≤ x := by exact_mod_cast hsx
  have he0 : 0 ≤ X - (x : ℝ) := by linarith
  have he1 : X - (x : ℝ) ≤ 1 := by linarith
  have a : (s : ℝ) * (X - (x : ℝ)) ≤ x := by
    nlinarith [mul_nonneg hs0.le (sub_nonneg.2 he1)]
  have h1 : (s : ℝ) * (x - X) ^ 2 / x ≤ X - (x : ℝ) := by
    rw [div_le_iff₀ hx0]
    nlinarith [mul_le_mul_of_nonneg_left a he0]
  linarith

/-- `s ≤ ⌊√(n/(s+1))⌋` and `s ≤ ⌊√(n/s)⌋` from `s² (s+1) ≤ n`. -/
theorem root_size (n s : ℕ) (hs : 1 ≤ s) (hsn : s * s * (s + 1) ≤ n) :
    s ≤ Nat.sqrt (n / (s + 1)) ∧ s ≤ Nat.sqrt (n / s) := by
  constructor
  · exact Nat.le_sqrt.2 ((Nat.le_div_iff_mul_le (by omega)).2 hsn)
  · refine Nat.le_sqrt.2 ((Nat.le_div_iff_mul_le (by omega)).2 ?_)
    exact le_trans (Nat.mul_le_mul_left _ (Nat.le_succ s)) hsn

theorem root_boxAt' (n s w h c1 c2 Y5 X2 Y2 : ℕ) (hs : 1 ≤ s) (hsn : s * s * (s + 1) ≤ n)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (hC2 : c2 = s * X2 + Y2) :
    BoxAt' n (mkRoot s w h c1 c2) := by
  have hK : (((rootS s).K : ℕ) : ℝ) = 2 * s + 1 := by
    simp only [rootS, Farey.K]; push_cast; ring
  have hp : (((rootS s).p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [rootS, Farey.p]; push_cast; ring
  have hb := sqrt_div_bounds n (s + 1) (by omega)
  push_cast at hb
  have hhc : (h : ℝ) + c2 = (s : ℝ) * (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) + Y5 := by
    have : (h : ℤ) + c2 = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) := by
      rw [hC2]; push_cast; linarith
    exact_mod_cast this
  have hsx : s + 1 ≤ Nat.sqrt (n / (s + 1)) + 1 := by
    have := (root_size n s hs hsn).1
    omega
  have hc := root_le1 n s (Nat.sqrt (n / (s + 1)) + 1) Y5 (Nat.succ_pos _) hY5
    (Real.sqrt ((n : ℝ) / ((s : ℝ) + 1))) rfl
    (by push_cast; linarith [hb.2]) (by push_cast; linarith [hb.1]) hsx
  push_cast at hc
  have hle : (h : ℝ) + c2 ≤ (2 * s + 1) * Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) := by
    linarith [hc, hhc]
  have hs0 : (0 : ℝ) ≤ (h : ℝ) + c2 := by positivity
  have hsq := pow_le_pow_left₀ hs0 hle 2
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hX2 : Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) ^ 2 = (n : ℝ) / ((s : ℝ) + 1) :=
    Real.sq_sqrt (by positivity)
  have hfin : ((s : ℝ) + 1) * ((h : ℝ) + c2) ^ 2 ≤ (n : ℝ) * (2 * s + 1) ^ 2 := by
    calc ((s : ℝ) + 1) * ((h : ℝ) + c2) ^ 2
        ≤ ((s : ℝ) + 1) * ((2 * s + 1) * Real.sqrt ((n : ℝ) / ((s : ℝ) + 1))) ^ 2 :=
          mul_le_mul_of_nonneg_left hsq ha.le
      _ = (n : ℝ) * (2 * s + 1) ^ 2 := by
          rw [mul_pow, hX2]; field_simp
  show ((rootS s).p : ℤ) * ((h : ℤ) + (c2 : ℤ)) ^ 2 ≤ (n : ℤ) * ((rootS s).K : ℤ) ^ 2
  rw [← Int.cast_le (R := ℝ)]
  push_cast
  rw [hp, hK]
  exact hfin

theorem root_boxAt (n s w h c1 c2 Y5 X2 Y2 : ℕ) (hs : 1 ≤ s) (hsn : s * s * (s + 1) ≤ n)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ))) :
    BoxAt n (mkRoot s w h c1 c2) := by
  have hK : (((rootS s).K : ℕ) : ℝ) = 2 * s + 1 := by
    simp only [rootS, Farey.K]; push_cast; ring
  have hq : (((rootS s).q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [rootS, Farey.q]; push_cast; ring
  have hb := sqrt_div_bounds n s (by omega)
  rw [← hX2] at hb
  have hwc : (w : ℝ) + c1 = ((s : ℝ) + 1) * X2 + Y2 := by
    have : (w : ℤ) + c1 = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) := by
      rw [hC1]; push_cast; linarith
    exact_mod_cast this
  have hsx : s ≤ X2 := by
    rw [hX2]; exact (root_size n s hs hsn).2
  have hc := root_le2 n s X2 Y2 hX2pos hY2 (Real.sqrt ((n : ℝ) / (s : ℝ))) rfl hs hb.1 hb.2 hsx
  have hle : (w : ℝ) + c1 ≤ (2 * s + 1) * Real.sqrt ((n : ℝ) / (s : ℝ)) := by
    linarith [hc, hwc]
  have hs0 : (0 : ℝ) ≤ (w : ℝ) + c1 := by positivity
  have hsq := pow_le_pow_left₀ hs0 hle 2
  have ha : (0 : ℝ) < (s : ℝ) := by exact_mod_cast hs
  have hX2' : Real.sqrt ((n : ℝ) / (s : ℝ)) ^ 2 = (n : ℝ) / (s : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hfin : (s : ℝ) * ((w : ℝ) + c1) ^ 2 ≤ (n : ℝ) * (2 * s + 1) ^ 2 := by
    calc (s : ℝ) * ((w : ℝ) + c1) ^ 2
        ≤ (s : ℝ) * ((2 * s + 1) * Real.sqrt ((n : ℝ) / (s : ℝ))) ^ 2 :=
          mul_le_mul_of_nonneg_left hsq ha.le
      _ = (n : ℝ) * (2 * s + 1) ^ 2 := by
          rw [mul_pow, hX2']; field_simp
  show ((rootS s).q : ℤ) * ((w : ℤ) + (c1 : ℤ)) ^ 2 ≤ (n : ℤ) * ((rootS s).K : ℤ) ^ 2
  rw [← Int.cast_le (R := ℝ)]
  push_cast
  rw [hq, hK]
  exact hfin

/-- `Box2` at the post-strip root. -/
theorem root_box2_post (n s w h c1 c2 Y5 X2 Y2 : ℕ) (hs : 1 ≤ s) (hsn : s * s * (s + 1) ≤ n)
    (hw : 1 ≤ w) (hh : 1 ≤ h)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)))
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ))) :
    Box2 n (postStrip n (mkRoot s w h c1 c2)) := by
  refine ⟨?_, ?_⟩
  · exact (boxAt_postStrip n _ hw).2
      (root_boxAt n s w h c1 c2 Y5 X2 Y2 hs hsn hX2 hX2pos hY2 hC1 hW)
  · exact (boxAt'_postStrip n _ hh).2
      (root_boxAt' n s w h c1 c2 Y5 X2 Y2 hs hsn hY5 hH hC2)


/-- The root epsilon bound follows from the exact arithmetic root-size condition. -/
theorem root_eps1_le_of_rootSizeRootBox
    (n s w h c1 c2 Y5 : ℕ) (hs : 1 ≤ s)
    (hsn : s * s * (s + 1) ≤ n)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5) :
    eps1 n (mkRoot s w h c1 c2) ≤ 2 := by
  have hp : (((mkRoot s w h c1 c2).F.p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.p]; push_cast; ring
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hb := sqrt_div_bounds n (s + 1) (by omega)
  push_cast at hb
  set X := Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) with hXdef
  have hX2 : X ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = ((s : ℝ) + 1) * X ^ 2 := by rw [hX2]; field_simp
  have hsqrt : Real.sqrt (((s : ℝ) + 1) * n) = ((s : ℝ) + 1) * X :=
    (mul_sqrt_div ((s : ℝ) + 1) n ha).symm
  have hhc : (c1 : ℝ) = ((s : ℝ) + 1) *
      (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) + Y5 := by
    rw [hC1]; push_cast; ring
  have hY : (Y5 : ℝ) ≤
      (n : ℝ) / (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) := by
    have h : (Y5 : ℝ) ≤
        (n : ℝ) / ((Nat.sqrt (n / (s + 1)) + 1 : ℕ) : ℝ) := by
      rw [hY5]; exact Nat.cast_div_le
    push_cast at h
    exact h
  have hxsize : s + 1 ≤ Nat.sqrt (n / (s + 1)) + 1 := by
    have h := (root_size n s hs hsn).1
    omega
  have hxsizeR : (s : ℝ) + 1 ≤
      ((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1 := by exact_mod_cast hxsize
  have hc := root_eps_core ((s : ℝ) + 1)
      (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) Y5 X n ha
      (by positivity) hn hY
      (abs_le.2 ⟨by linarith [hb.1, hb.2], by linarith [hb.1, hb.2]⟩)
      hxsizeR
  unfold eps1
  rw [hp, hsqrt]
  have hc1 : (((mkRoot s w h c1 c2).c1 : ℕ) : ℝ) = (c1 : ℝ) := rfl
  rw [hc1, hhc]
  linarith [hc]

/-- The second root epsilon bound follows from the same root-size condition. -/
theorem root_eps2_le_of_rootSizeRootBox
    (n s w h c1 c2 X2 Y2 : ℕ) (hs : 1 ≤ s)
    (hsn : s * s * (s + 1) ≤ n)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2)
    (hY2 : Y2 = n / X2) (hC2 : c2 = s * X2 + Y2) :
    eps2 n (mkRoot s w h c1 c2) ≤ 2 := by
  have hq : (((mkRoot s w h c1 c2).F.q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [mkRoot, rootS, Farey.q]; push_cast; ring
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have hb := sqrt_div_bounds n s (by omega)
  rw [← hX2] at hb
  set X := Real.sqrt ((n : ℝ) / (s : ℝ)) with hXdef
  have hXs : X ^ 2 = (n : ℝ) / (s : ℝ) := Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = (s : ℝ) * X ^ 2 := by rw [hXs]; field_simp
  have hsqrt : Real.sqrt ((s : ℝ) * n) = (s : ℝ) * X :=
    (mul_sqrt_div (s : ℝ) n hs0).symm
  have hhc : (c2 : ℝ) = (s : ℝ) * (X2 : ℝ) + Y2 := by
    rw [hC2]; push_cast; ring
  have hY : (Y2 : ℝ) ≤ (n : ℝ) / (X2 : ℝ) := by
    rw [hY2]; exact Nat.cast_div_le
  have hxsize : s ≤ X2 := by rw [hX2]; exact (root_size n s hs hsn).2
  have hxsizeR : (s : ℝ) ≤ (X2 : ℝ) := by exact_mod_cast hxsize
  have hc := root_eps_core (s : ℝ) (X2 : ℝ) Y2 X n hs0
      (by exact_mod_cast hX2pos) hn hY
      (abs_le.2 ⟨by linarith [hb.1, hb.2], by linarith [hb.1, hb.2]⟩)
      hxsizeR
  unfold eps2
  rw [hq, hsqrt]
  have hc2 : (((mkRoot s w h c1 c2).c2 : ℕ) : ℝ) = (c2 : ℝ) := rfl
  rw [hc2, hhc]
  linarith [hc]

end Sladkey
end DirichletDivisor

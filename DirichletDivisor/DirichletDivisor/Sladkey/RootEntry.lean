import DirichletDivisor.Sladkey.GRec
import DirichletDivisor.Sladkey.RootModel

set_option linter.style.whitespace false

/-!
# Sladkey: entry data at the roots  (`h1_removed` Lemma 2)

At a root `mkRoot s w h c₁ c₂` (Farey pair `((s+1,1),(s,1))`, so `p = s+1`, `q = s`, `K = 2s+1`):

* `root_g_gt`  : `g  > −2`  (first vector, `x₅ = ⌊√(n/(s+1))⌋ + 1`);
* `root_gw_gt` : `g_w > −2` (second vector, `X₂ = ⌊√(n/s)⌋ > 0`).

Hypotheses are exactly the Python's root equations (`Y5`, `C1`, `W`, `H`, `C2`, `Y2`) as already
used in `total_work_upper_final_off`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `n/a < ⌊n/a⌋ + 1` over `ℝ`. -/
theorem real_div_lt_natdiv_add_one (n a : ℕ) (ha : 0 < a) :
    (n : ℝ) / a < ((n / a : ℕ) : ℝ) + 1 := by
  have h := Nat.lt_mul_div_succ n ha
  have h' : (n : ℝ) < (a : ℝ) * (((n / a : ℕ) : ℝ) + 1) := by exact_mod_cast h
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  rw [div_lt_iff₀ ha']
  nlinarith [h']

/-- `Nat.sqrt (n/a) ≤ √(n/a) < Nat.sqrt (n/a) + 1`. -/
theorem sqrt_div_bounds (n a : ℕ) (ha : 0 < a) :
    ((Nat.sqrt (n / a) : ℕ) : ℝ) ≤ Real.sqrt ((n : ℝ) / a) ∧
    Real.sqrt ((n : ℝ) / a) < ((Nat.sqrt (n / a) : ℕ) : ℝ) + 1 := by
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have h1 : (((Nat.sqrt (n / a) : ℕ) : ℝ)) ^ 2 ≤ (n : ℝ) / a := by
    have h := Nat.sqrt_le' (n / a)
    have h' : (((Nat.sqrt (n / a)) ^ 2 : ℕ) : ℝ) ≤ ((n / a : ℕ) : ℝ) := by exact_mod_cast h
    push_cast at h'
    exact h'.trans (Nat.cast_div_le)
  have h2 : (n : ℝ) / a < (((Nat.sqrt (n / a) : ℕ) : ℝ) + 1) ^ 2 := by
    have h := Nat.succ_le_of_lt (Nat.lt_succ_sqrt' (n / a))
    have h3 := real_div_lt_natdiv_add_one n a ha
    have hq : ((n / a : ℕ) : ℝ) + 1 ≤ (((Nat.sqrt (n / a) : ℕ) : ℝ) + 1) ^ 2 := by
      have : (((n / a).succ : ℕ) : ℝ) ≤ (((Nat.sqrt (n / a)).succ ^ 2 : ℕ) : ℝ) := by
        exact_mod_cast h
      push_cast at this
      exact this
    linarith
  constructor
  · calc ((Nat.sqrt (n / a) : ℕ) : ℝ)
        = Real.sqrt (((Nat.sqrt (n / a) : ℕ) : ℝ) ^ 2) := (Real.sqrt_sq (Nat.cast_nonneg _)).symm
      _ ≤ Real.sqrt ((n : ℝ) / a) := Real.sqrt_le_sqrt h1
  · exact (Real.sqrt_lt' (by positivity)).2 h2

/-- Core inequality, first vector. -/
theorem root_core (n s x5 Y : ℕ) (hx5 : 0 < x5) (hY : Y = n / x5) (X : ℝ)
    (hX : X = Real.sqrt ((n : ℝ) / ((s : ℝ) + 1))) (hlo : X < x5) (hhi : (x5 : ℝ) ≤ X + 1) :
    -2 < (s : ℝ) * x5 + Y - (2 * s + 1) * X := by
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hX2 : X ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := by
    rw [hX]; exact Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = ((s : ℝ) + 1) * X ^ 2 := by rw [hX2]; field_simp
  have hx : (0 : ℝ) < x5 := by exact_mod_cast hx5
  have hfl : (n : ℝ) / x5 < (Y : ℝ) + 1 := by
    rw [hY]; exact real_div_lt_natdiv_add_one n x5 hx5
  have key : (s : ℝ) * x5 + (n : ℝ) / x5 - (2 * s + 1) * X + (x5 - X)
      = ((s : ℝ) + 1) * (x5 - X) ^ 2 / x5 := by
    rw [hn]; field_simp; ring
  have hnn : 0 ≤ ((s : ℝ) + 1) * (x5 - X) ^ 2 / x5 := by positivity
  linarith

/-- Core inequality, second vector (`x = ⌊√(n/s)⌋ > 0`). -/
theorem root_core2 (n s x Y : ℕ) (hs : 1 ≤ s) (hx : 0 < x) (hY : Y = n / x) (X : ℝ)
    (hX : X = Real.sqrt ((n : ℝ) / (s : ℝ))) (hlo : (x : ℝ) ≤ X) (hhi : X < x + 1) :
    -2 < ((s : ℝ) + 1) * x + Y - (2 * s + 1) * X := by
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have hX2 : X ^ 2 = (n : ℝ) / (s : ℝ) := by
    rw [hX]; exact Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = (s : ℝ) * X ^ 2 := by rw [hX2]; field_simp
  have hx0 : (0 : ℝ) < x := by exact_mod_cast hx
  have hfl : (n : ℝ) / x < (Y : ℝ) + 1 := by
    rw [hY]; exact real_div_lt_natdiv_add_one n x hx
  have key : ((s : ℝ) + 1) * x + (n : ℝ) / x - (2 * s + 1) * X + (X - x)
      = (s : ℝ) * (x - X) ^ 2 / x := by
    rw [hn]; field_simp; ring
  have hnn : 0 ≤ (s : ℝ) * (x - X) ^ 2 / x := by positivity
  linarith

/-- **`g > −2` at a root** (H1R Lemma 2). -/
theorem root_g_gt (n s w h c1 c2 Y5 X2 Y2 : ℕ) (hs : 1 ≤ s)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (hC2 : c2 = s * X2 + Y2) :
    -2 < gOf n (mkRoot s w h c1 c2) := by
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
  have hc := root_core n s (Nat.sqrt (n / (s + 1)) + 1) Y5 (Nat.succ_pos _) hY5
    (Real.sqrt ((n : ℝ) / ((s : ℝ) + 1))) rfl
    (by push_cast; linarith [hb.2]) (by push_cast; linarith [hb.1])
  push_cast at hc
  simp only [gOf, mkRoot, hK, hp]
  linarith [hc, hhc]

/-- **`g_w > −2` at a root** (H1R Lemma 2, second vector). -/
theorem root_gw_gt (n s w h c1 c2 Y5 X2 Y2 : ℕ) (hs : 1 ≤ s)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ))) :
    -2 < gwOf n (mkRoot s w h c1 c2) := by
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
  have hc := root_core2 n s X2 Y2 hs hX2pos hY2 (Real.sqrt ((n : ℝ) / (s : ℝ))) rfl hb.1 hb.2
  simp only [gwOf, mkRoot, hK, hq]
  linarith [hc, hwc]

end Sladkey
end DirichletDivisor

import DirichletDivisor.Sladkey.WeightedAlgebra

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Triangle moments: the closed forms in `triMoments` are the literal sums

`triMoments L d` (Python `tri_moments`) is claimed to be the six moments
`(1, u, v, u², uv, v²)` over `{(u,v) : u = r + d, v = s, r,s ≥ 1, r+s ≤ L+1}`.
Here that triangle is the nested sum `triSum L d f`, with `r = i+1`, `s = j+1`,
`i < L`, `j < L - i`.  The closed forms are proved division-free by induction
on `L` (peeling the row `r = 1`, which shifts `d` by one), and the natural
number divisions in `triMoments` are then shown exact.
-/

/-- Sum of `f u v` over the shifted triangle `u = r + d`, `v = s`, `r+s ≤ L+1`. -/
def triSum (L d : ℕ) (f : ℕ → ℕ → ℤ) : ℤ :=
  ∑ r ∈ Finset.range L, ∑ s ∈ Finset.range (L - r), f (r + 1 + d) (s + 1)

/-- Peeling the first row `r = 1` leaves the triangle of size `L`, shifted by one. -/
theorem triSum_succ (L d : ℕ) (f : ℕ → ℕ → ℤ) :
    triSum (L + 1) d f =
      (∑ s ∈ Finset.range (L + 1), f (1 + d) (s + 1)) + triSum L (d + 1) f := by
  unfold triSum
  rw [Finset.sum_range_succ']
  refine (add_comm _ _).trans ?_
  simp only [Nat.sub_zero, Nat.zero_add]
  apply congrArg (fun z : ℤ =>
    (∑ s ∈ Finset.range (L + 1), f (1 + d) (s + 1)) + z)
  apply Finset.sum_congr rfl
  intro r hr
  have hlen : L + 1 - (r + 1) = L - r := by omega
  rw [hlen]
  apply Finset.sum_congr rfl
  intro s hs
  exact congrArg (fun u => f u (s + 1)) (by omega)

private theorem tri_row_const (m : ℕ) (c : ℤ) :
    ∑ _s ∈ Finset.range m, c = (m : ℤ) * c := by
  simp

private theorem tri_row_id (m : ℕ) :
    2 * ∑ s ∈ Finset.range m, ((s : ℤ) + 1) = (m : ℤ) * ((m : ℤ) + 1) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ]
    push_cast
    linear_combination ih

private theorem tri_row_lin (m : ℕ) (c : ℤ) :
    2 * ∑ s ∈ Finset.range m, c * ((s : ℤ) + 1) = c * ((m : ℤ) * ((m : ℤ) + 1)) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ]
    push_cast
    linear_combination ih

private theorem tri_row_sq (m : ℕ) :
    6 * ∑ s ∈ Finset.range m, ((s : ℤ) + 1) ^ 2 =
      (m : ℤ) * ((m : ℤ) + 1) * (2 * (m : ℤ) + 1) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ]
    push_cast
    linear_combination ih

/-- `M00`: twice the count is `L(L+1)`. -/
theorem triSum_one (L : ℕ) : ∀ d : ℕ,
    2 * triSum L d (fun _ _ => (1 : ℤ)) = (L : ℤ) * ((L : ℤ) + 1) := by
  induction L with
  | zero => intro d; simp [triSum]
  | succ L ih =>
    intro d
    rw [triSum_succ]
    have h1 := ih (d + 1)
    have h2 := tri_row_const (L + 1) (1 : ℤ)
    push_cast at h1 h2 ⊢
    linear_combination 2 * h2 + h1

/-- `M01`: six times the `v`-moment is `L(L+1)(L+2)`, independent of the shift. -/
theorem triSum_v (L : ℕ) : ∀ d : ℕ,
    6 * triSum L d (fun _ v => (v : ℤ)) =
      (L : ℤ) * ((L : ℤ) + 1) * ((L : ℤ) + 2) := by
  induction L with
  | zero => intro d; simp [triSum]
  | succ L ih =>
    intro d
    rw [triSum_succ]
    have h1 := ih (d + 1)
    have hA := tri_row_id (L + 1)
    push_cast at h1 hA ⊢
    linear_combination 3 * hA + h1

/-- `M10`: the `u`-moment, with the shift. -/
theorem triSum_u (L : ℕ) : ∀ d : ℕ,
    6 * triSum L d (fun u _ => (u : ℤ)) =
      (L : ℤ) * ((L : ℤ) + 1) * ((L : ℤ) + 2)
        + 3 * (d : ℤ) * ((L : ℤ) * ((L : ℤ) + 1)) := by
  induction L with
  | zero => intro d; simp [triSum]
  | succ L ih =>
    intro d
    rw [triSum_succ]
    have h1 := ih (d + 1)
    have h2 := tri_row_const (L + 1) ((1 : ℤ) + (d : ℤ))
    push_cast at h1 h2 ⊢
    linear_combination 6 * h2 + h1

/-- `M02`: the `v²`-moment, independent of the shift. -/
theorem triSum_vv (L : ℕ) : ∀ d : ℕ,
    12 * triSum L d (fun _ v => (v : ℤ) ^ 2) =
      (L : ℤ) * ((L : ℤ) + 1) ^ 2 * ((L : ℤ) + 2) := by
  induction L with
  | zero => intro d; simp [triSum]
  | succ L ih =>
    intro d
    rw [triSum_succ]
    have h1 := ih (d + 1)
    have hA := tri_row_sq (L + 1)
    push_cast at h1 hA ⊢
    linear_combination 2 * hA + h1

/-- `M20`: the `u²`-moment, with the shift. -/
theorem triSum_uu (L : ℕ) : ∀ d : ℕ,
    12 * triSum L d (fun u _ => (u : ℤ) ^ 2) =
      (L : ℤ) * ((L : ℤ) + 1) ^ 2 * ((L : ℤ) + 2)
        + 4 * (d : ℤ) * ((L : ℤ) * ((L : ℤ) + 1) * ((L : ℤ) + 2))
        + 6 * (d : ℤ) ^ 2 * ((L : ℤ) * ((L : ℤ) + 1)) := by
  induction L with
  | zero => intro d; simp [triSum]
  | succ L ih =>
    intro d
    rw [triSum_succ]
    have h1 := ih (d + 1)
    have h2 := tri_row_const (L + 1) (((1 : ℤ) + (d : ℤ)) ^ 2)
    push_cast at h1 h2 ⊢
    linear_combination 12 * h2 + h1

/-- `M11`: the mixed moment, with the shift. -/
theorem triSum_uv (L : ℕ) : ∀ d : ℕ,
    24 * triSum L d (fun u v => (u : ℤ) * (v : ℤ)) =
      (L : ℤ) * ((L : ℤ) + 1) * ((L : ℤ) + 2) * ((L : ℤ) + 3)
        + 4 * (d : ℤ) * ((L : ℤ) * ((L : ℤ) + 1) * ((L : ℤ) + 2)) := by
  induction L with
  | zero => intro d; simp [triSum]
  | succ L ih =>
    intro d
    rw [triSum_succ]
    have h1 := ih (d + 1)
    have hA := tri_row_lin (L + 1) ((1 : ℤ) + (d : ℤ))
    push_cast at h1 hA ⊢
    linear_combination 12 * hA + h1

/-- A natural-number quotient is exact when the integer identity `x = k * T` holds. -/
private theorem tri_cast_natdiv (x k : ℕ) (T : ℤ) (hk : 0 < k)
    (h : (x : ℤ) = (k : ℤ) * T) : ((x / k : ℕ) : ℤ) = T := by
  have hk' : (k : ℤ) ≠ 0 := by exact_mod_cast hk.ne'
  have e : ((x / k : ℕ) : ℤ) = (x : ℤ) / (k : ℤ) := by
    first
      | exact Int.natCast_div x k
      | exact Int.ofNat_ediv x k
      | norm_cast
  rw [e, h]
  exact Int.mul_ediv_cancel_left T hk'

theorem triMoments_m00 (L d : ℕ) :
    (triMoments L d).m00 = triSum L d (fun _ _ => (1 : ℤ)) := by
  have F := triSum_one L d
  have h2 := tri_cast_natdiv (L * (L + 1)) 2 (triSum L d (fun _ _ => (1 : ℤ)))
    (by norm_num) (by push_cast; linarith [F])
  simp only [triMoments]
  exact h2

theorem triMoments_m01 (L d : ℕ) :
    (triMoments L d).m01 = triSum L d (fun _ v => (v : ℤ)) := by
  have F := triSum_v L d
  have h6 := tri_cast_natdiv (L * (L + 1) * (L + 2)) 6
    (triSum L d (fun _ v => (v : ℤ))) (by norm_num) (by push_cast; linarith [F])
  simp only [triMoments]
  exact h6

theorem triMoments_m02 (L d : ℕ) :
    (triMoments L d).m02 = triSum L d (fun _ v => (v : ℤ) ^ 2) := by
  have F := triSum_vv L d
  have h12 := tri_cast_natdiv (L * (L + 1) * (L + 1) * (L + 2)) 12
    (triSum L d (fun _ v => (v : ℤ) ^ 2)) (by norm_num) (by push_cast; linarith [F])
  simp only [triMoments]
  exact h12

theorem triMoments_m10 (L d : ℕ) :
    (triMoments L d).m10 = triSum L d (fun u _ => (u : ℤ)) := by
  have F0 := triSum_one L d
  have F1 := triSum_v L d
  have Fu := triSum_u L d
  have h2 := tri_cast_natdiv (L * (L + 1)) 2 (triSum L d (fun _ _ => (1 : ℤ)))
    (by norm_num) (by push_cast; linarith [F0])
  have h6 := tri_cast_natdiv (L * (L + 1) * (L + 2)) 6
    (triSum L d (fun _ v => (v : ℤ))) (by norm_num) (by push_cast; linarith [F1])
  simp only [triMoments, Nat.cast_add, Nat.cast_mul, h2, h6]
  apply mul_left_cancel₀ (show (6 : ℤ) ≠ 0 by norm_num)
  linear_combination F1 + 3 * (d : ℤ) * F0 - Fu

theorem triMoments_m20 (L d : ℕ) :
    (triMoments L d).m20 = triSum L d (fun u _ => (u : ℤ) ^ 2) := by
  have F0 := triSum_one L d
  have F1 := triSum_v L d
  have F2 := triSum_vv L d
  have Fu := triSum_uu L d
  have h2 := tri_cast_natdiv (L * (L + 1)) 2 (triSum L d (fun _ _ => (1 : ℤ)))
    (by norm_num) (by push_cast; linarith [F0])
  have h6 := tri_cast_natdiv (L * (L + 1) * (L + 2)) 6
    (triSum L d (fun _ v => (v : ℤ))) (by norm_num) (by push_cast; linarith [F1])
  have h12 := tri_cast_natdiv (L * (L + 1) * (L + 1) * (L + 2)) 12
    (triSum L d (fun _ v => (v : ℤ) ^ 2)) (by norm_num) (by push_cast; linarith [F2])
  simp only [triMoments, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, h2, h6, h12]
  apply mul_left_cancel₀ (show (12 : ℤ) ≠ 0 by norm_num)
  linear_combination F2 + 4 * (d : ℤ) * F1 + 6 * (d : ℤ) ^ 2 * F0 - Fu

theorem triMoments_m11 (L d : ℕ) :
    (triMoments L d).m11 = triSum L d (fun u v => (u : ℤ) * (v : ℤ)) := by
  have F1 := triSum_v L d
  have Fz := triSum_uv L 0
  have Fd := triSum_uv L d
  push_cast at Fz
  have h6 := tri_cast_natdiv (L * (L + 1) * (L + 2)) 6
    (triSum L d (fun _ v => (v : ℤ))) (by norm_num) (by push_cast; linarith [F1])
  have h24 := tri_cast_natdiv (L * (L + 1) * (L + 2) * (L + 3)) 24
    (triSum L 0 (fun u v => (u : ℤ) * (v : ℤ))) (by norm_num)
    (by push_cast; linarith [Fz])
  simp only [triMoments, Nat.cast_add, Nat.cast_mul, h6, h24]
  apply mul_left_cancel₀ (show (24 : ℤ) ≠ 0 by norm_num)
  linear_combination Fz + 4 * (d : ℤ) * F1 - Fd


/-- The six literal nested-sum moments of a shifted triangle. -/
def triMomentSums (L d : ℕ) : Moment6 :=
  ⟨triSum L d (fun _ _ => (1 : ℤ)),
    triSum L d (fun u _ => (u : ℤ)),
    triSum L d (fun _ v => (v : ℤ)),
    triSum L d (fun u _ => (u : ℤ) ^ 2),
    triSum L d (fun u v => (u : ℤ) * (v : ℤ)),
    triSum L d (fun _ v => (v : ℤ) ^ 2)⟩

/-- The closed triangle moment tuple is exactly its six literal sums. -/
theorem triMoments_eq_triMomentSums (L d : ℕ) :
    triMoments L d = triMomentSums L d := by
  apply Moment6.ext
  · exact triMoments_m00 L d
  · exact triMoments_m10 L d
  · exact triMoments_m01 L d
  · exact triMoments_m20 L d
  · exact triMoments_m11 L d
  · exact triMoments_m02 L d

/--
The polygon moment formula is the signed sum of the three triangular
moment tuples used by Python's polygon_N_moments.
-/
theorem polygonNMoments_eq_signed_triMomentSums
    (u4 v4 u5 v5 : ℕ) :
    polygonNMoments u4 v4 u5 v5 =
      Moment6.add
        (Moment6.sub (triMomentSums (u4 + v4 - 1) 0)
          (triMomentSums (u4 + v4 - u5) (u5 - 1)))
        (triMomentSums (u5 + v5 - u5) (u5 - 1)) := by
  simp [polygonNMoments, Moment6.sub, Moment6.add,
    triMoments_eq_triMomentSums]


/-- Nested triangle sums distribute over addition. -/
private theorem triSum_add (L d : ℕ) (f g : ℕ → ℕ → ℤ) :
    triSum L d (fun u v => f u v + g u v) =
      triSum L d f + triSum L d g := by
  simp [triSum, Finset.sum_add_distrib]

/-- Nested triangle sums distribute over subtraction. -/
private theorem triSum_sub (L d : ℕ) (f g : ℕ → ℕ → ℤ) :
    triSum L d (fun u v => f u v - g u v) =
      triSum L d f - triSum L d g := by
  simp [triSum, Finset.sum_sub_distrib]

/-- A scalar can be pulled out of a nested triangle sum. -/
private theorem triSum_mul_left (L d : ℕ) (c : ℤ) (f : ℕ → ℕ → ℤ) :
    triSum L d (fun u v => c * f u v) =
      c * triSum L d f := by
  simp [triSum, ← Finset.mul_sum]

/--
The sum of a quadratic polynomial on a shifted triangle is determined
by its six ordinary moments.
-/
private theorem triSum_quadratic (L d : ℕ) (A B C D E F : ℤ) :
    triSum L d (fun u v =>
      A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
        D * (u : ℤ) ^ 2 + E * ((u : ℤ) * (v : ℤ)) +
        F * (v : ℤ) ^ 2) =
      A * triSum L d (fun _ _ => (1 : ℤ)) +
        B * triSum L d (fun u _ => (u : ℤ)) +
        C * triSum L d (fun _ v => (v : ℤ)) +
        D * triSum L d (fun u _ => (u : ℤ) ^ 2) +
        E * triSum L d (fun u v => (u : ℤ) * (v : ℤ)) +
        F * triSum L d (fun _ v => (v : ℤ) ^ 2) := by
  simp only [triSum_add, triSum_mul_left]
  ring

/--
The recursive weighted polygon functional evaluated on the literal
moments of one shifted triangle is exactly the sum of weightedPoint
over that triangle.
-/
theorem weightedPolygonN_eq_triMomentSums
    (n : ℕ) (N : Node) (L d : ℕ) :
    weightedPolygonN n N (triMomentSums L d) =
      triSum L d (fun u v => weightedPoint n N u v) := by
  let c1 : ℤ := N.c1
  let c2 : ℤ := N.c2
  let p : ℤ := N.F.p
  let q : ℤ := N.F.q
  let K : ℤ := N.F.K
  let A : ℤ := (n : ℤ) + 1 + q * c1 ^ 2 - K * c1 * c2 + p * c2 ^ 2
  let B : ℤ := 2 * q * c1 - K * c2
  let C : ℤ := -K * c1 + 2 * p * c2
  have hpoint (u v : ℕ) :
      weightedPoint n N u v =
        A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
          q * (u : ℤ) ^ 2 - K * ((u : ℤ) * (v : ℤ)) +
          p * (v : ℤ) ^ 2 := by
    simp [weightedPoint, Node.tt, Node.ss, A, B, C, c1, c2, p, q, K]
    ring
  calc
    weightedPolygonN n N (triMomentSums L d) =
        A * triSum L d (fun _ _ => (1 : ℤ)) +
          B * triSum L d (fun u _ => (u : ℤ)) +
          C * triSum L d (fun _ v => (v : ℤ)) +
          q * triSum L d (fun u _ => (u : ℤ) ^ 2) -
          K * triSum L d (fun u v => (u : ℤ) * (v : ℤ)) +
          p * triSum L d (fun _ v => (v : ℤ) ^ 2) := by
      simp [weightedPolygonN, triMomentSums, A, B, C, c1, c2, p, q, K]
      ring
    _ = triSum L d (fun u v =>
          A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
            q * (u : ℤ) ^ 2 - K * ((u : ℤ) * (v : ℤ)) +
            p * (v : ℤ) ^ 2) := by
      calc
        A * triSum L d (fun _ _ => (1 : ℤ)) +
            B * triSum L d (fun u _ => (u : ℤ)) +
            C * triSum L d (fun _ v => (v : ℤ)) +
            q * triSum L d (fun u _ => (u : ℤ) ^ 2) -
            K * triSum L d (fun u v => (u : ℤ) * (v : ℤ)) +
            p * triSum L d (fun _ v => (v : ℤ) ^ 2) =
          A * triSum L d (fun _ _ => (1 : ℤ)) +
            B * triSum L d (fun u _ => (u : ℤ)) +
            C * triSum L d (fun _ v => (v : ℤ)) +
            q * triSum L d (fun u _ => (u : ℤ) ^ 2) +
            (-K) * triSum L d (fun u v => (u : ℤ) * (v : ℤ)) +
            p * triSum L d (fun _ v => (v : ℤ) ^ 2) := by ring
        _ = triSum L d (fun u v =>
              A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
                q * (u : ℤ) ^ 2 + (-K) * ((u : ℤ) * (v : ℤ)) +
                p * (v : ℤ) ^ 2) :=
          (triSum_quadratic L d A B C q (-K) p).symm
        _ = triSum L d (fun u v =>
              A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
                q * (u : ℤ) ^ 2 - K * ((u : ℤ) * (v : ℤ)) +
                p * (v : ℤ) ^ 2) := by
          apply congrArg (triSum L d)
          funext u v
          ring
    _ = triSum L d (fun u v => weightedPoint n N u v) := by
      apply congrArg (triSum L d)
      funext u v
      exact (hpoint u v).symm

/-- weightedPolygonN is additive in its six-moment input. -/
theorem weightedPolygonN_add
    (n : ℕ) (N : Node) (M M' : Moment6) :
    weightedPolygonN n N (Moment6.add M M') =
      weightedPolygonN n N M + weightedPolygonN n N M' := by
  simp [weightedPolygonN, Moment6.add]
  ring

/-- weightedPolygonN is subtractive in its six-moment input. -/
theorem weightedPolygonN_sub
    (n : ℕ) (N : Node) (M M' : Moment6) :
    weightedPolygonN n N (Moment6.sub M M') =
      weightedPolygonN n N M - weightedPolygonN n N M' := by
  simp [weightedPolygonN, Moment6.sub]
  ring

/--
The weighted recursive polygon is the signed sum of the three exact
weighted shifted-triangle sums appearing in Python's polygon_N_moments.
-/
theorem weightedPolygonN_eq_signed_triMomentSums
    (n : ℕ) (N : Node) (u4 v4 u5 v5 : ℕ) :
    weightedPolygonN n N (polygonNMoments u4 v4 u5 v5) =
      triSum (u4 + v4 - 1) 0
          (fun u v => weightedPoint n N u v) -
        triSum (u4 + v4 - u5) (u5 - 1)
          (fun u v => weightedPoint n N u v) +
        triSum (u5 + v5 - u5) (u5 - 1)
          (fun u v => weightedPoint n N u v) := by
  rw [polygonNMoments_eq_signed_triMomentSums]
  rw [weightedPolygonN_add, weightedPolygonN_sub]
  rw [weightedPolygonN_eq_triMomentSums, weightedPolygonN_eq_triMomentSums,
    weightedPolygonN_eq_triMomentSums]

end Sladkey
end DirichletDivisor

module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineSelectorParameterEnvelope

@[expose] public section

set_option linter.style.whitespace false

/-!
# A branch-sensitive linear cutoff for the entire-series fallback

The Nat/Bool dispatcher selects Watson whenever
(4*N+2)*vd^2*sn ≤ 3*vn^2*sd and vn>0. If it selects the entire-series
fallback, either vn=0 or that inequality fails.

In the positive-vn case, failure gives
vn^2*sd < (4*N+2)*vd^2*sn. Consequently the integer quotient used in the
entire cutoff is strictly smaller than 8*(4*N+2). Thus the fallback cutoff
is at most 8*(4*N+2)+m = 32*N+16+m.

This removes the previous quadratic-in-M cutoff cap from the fallback
core and operation-count envelopes. No positivity assumptions on the
rational inputs are needed for this purely natural-number implication.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Linear cutoff cap forced by failure of the integer Watson selector. -/
def mordellFalseSelectorEntireCutoffParameterBound
    (N m : ℕ) : ℕ :=
  8 * (4 * N + 2) + m

/-- When the selector rejects Watson, the actual entire-series cutoff is
bounded by the linear expression 32*N+16+m. -/
theorem mordellEntireCutoff_le_of_selector_false
    (N sn sd vn vd m : ℕ)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = false) :
    mordellEntireCutoff sn sd vn vd m ≤
      mordellFalseSelectorEntireCutoffParameterBound N m := by
  have hnot :
      ¬ (0 < vn ∧
        (4 * N + 2) * vd ^ 2 * sn ≤ 3 * vn ^ 2 * sd) := by
    intro h
    have htrue : mordellWatsonSafeSelector N sn sd vn vd = true := by
      unfold mordellWatsonSafeSelector
      exact decide_eq_true h
    rw [hsel] at htrue
    contradiction
  by_cases hvn : 0 < vn
  · have hcrossNot :
        ¬ ((4 * N + 2) * vd ^ 2 * sn ≤ 3 * vn ^ 2 * sd) := by
      intro hle
      exact hnot ⟨hvn, hle⟩
    have hcross :
        3 * vn ^ 2 * sd < (4 * N + 2) * vd ^ 2 * sn := by
      omega
    have hcoeff : vn ^ 2 ≤ 3 * vn ^ 2 := by omega
    have hA : vn ^ 2 * sd ≤ 3 * vn ^ 2 * sd :=
      Nat.mul_le_mul_right sd hcoeff
    have hAstrict :
        vn ^ 2 * sd < (4 * N + 2) * vd ^ 2 * sn :=
      lt_of_le_of_lt hA hcross
    have hscaled :
        8 * (vn ^ 2 * sd) <
          (8 * (4 * N + 2)) * (vd ^ 2 * sn) := by
      calc
        8 * (vn ^ 2 * sd) <
            8 * ((4 * N + 2) * vd ^ 2 * sn) :=
          Nat.mul_lt_mul_of_pos_left hAstrict (by omega)
        _ = (8 * (4 * N + 2)) * (vd ^ 2 * sn) := by ring
    let q : ℕ := (8 * vn ^ 2 * sd) / (vd ^ 2 * sn)
    have hquot : q * (vd ^ 2 * sn) ≤ 8 * (vn ^ 2 * sd) := by
      dsimp [q]
      exact (Nat.div_mul_le_self (8 * vn ^ 2 * sd) (vd ^ 2 * sn)).trans
        (le_of_eq (by ring))
    have hq : q < 8 * (4 * N + 2) := by
      by_contra hq
      have hle : 8 * (4 * N + 2) ≤ q := by omega
      have hprod :
          (8 * (4 * N + 2)) * (vd ^ 2 * sn) ≤
            q * (vd ^ 2 * sn) :=
        Nat.mul_le_mul_right (vd ^ 2 * sn) hle
      have hcontra :
          (8 * (4 * N + 2)) * (vd ^ 2 * sn) ≤
            8 * (vn ^ 2 * sd) :=
        le_trans hprod hquot
      omega
    have hbase :
        (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) + 1 ≤
          8 * (4 * N + 2) := by
      have hq' :
          (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) <
            8 * (4 * N + 2) := by
        simpa [q] using hq
      omega
    unfold mordellEntireCutoff mordellEntireBaseCutoff
      mordellFalseSelectorEntireCutoffParameterBound
    exact Nat.add_le_add_right hbase m
  · have hvn0 : vn = 0 := by omega
    unfold mordellEntireCutoff mordellEntireBaseCutoff
      mordellFalseSelectorEntireCutoffParameterBound
    simp [hvn0]
    omega

end ThreeTen
end DirichletDivisor

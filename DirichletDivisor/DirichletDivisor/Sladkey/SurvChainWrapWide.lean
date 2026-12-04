import DirichletDivisor.Sladkey.SurvCrossDimsWide
import DirichletDivisor.Sladkey.SurvEndpoint

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
At the endpoint of a left spine, either the actual step branches or it is
the certified fallback leaf. The endpoint dimensions come from the wide
23/100, 4/5 spine estimates.
-/
theorem left_step_dichotomy_survival_wide
    (n C : ℕ) (hn : 0 < n) (hC : C ≤ 10)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (P R : Node) (w : ℕ)
    (hs : step n C P = .branch w (N m) R)
    (hpP : 0 < P.F.p)
    (e0 : eps1 n (N 0) ≤ 13 / 2)
    (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) →
      UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ)))
    (hpq : (N m).F.p < (N m).F.q)
    (hΛ : 23 ≤ LamOf n (((N m).F.p : ℕ) : ℝ)
      (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ))
    (he2 : eps2 n (postStrip n (N m)) ≤ 15 / 2) :
    (∃ (w' : ℕ) (L R' : Node), step n C (N m) = .branch w' L R') ∨
    (∃ r : FallbackReason,
      step n C (N m) =
        .leaf (.fallback r) (1 + min (postStrip n (N m)).w
          (postStrip n (N m)).h) ∧
      LamOf n (((N m).F.p : ℕ) : ℝ)
          (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) -
            21 / 2 < ((postStrip n (N m)).w : ℝ) ∧
      LamOf n (((N m).F.p : ℕ) : ℝ)
          (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) -
            21 / 2 < ((postStrip n (N m)).h : ℝ)) := by
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ :=
    left_node_dims_of_lam23_wide n C hn hC N S P R w hs hpP
      e0 g0 hup hK hA hpq hΛ he2
  by_cases hb : ∃ (w' : ℕ) (L R' : Node), step n C (N m) = .branch w' L R'
  · exact Or.inl hb
  · right
    have hcore := step_eq_core n C (N m) hwC hhC
    have hnb :
        ¬ ∃ (w' : ℕ) (L R' : Node),
          stepCore n C (postStrip n (N m)) = .branch w' L R' := by
      rintro ⟨w', L, R', h⟩
      exact hb ⟨w', L, R', hcore.trans h⟩
    obtain ⟨r, w', hr⟩ :=
      stepCore_fallback_of_not_branch n C _ hwC hhC hnb
    obtain ⟨hw', -, -⟩ := stepCore_fallback n C _ r w' hr
    have hleaf :
        step n C (N m) =
          .leaf (.fallback r) (1 + min (postStrip n (N m)).w
            (postStrip n (N m)).h) := by
      rw [hcore, hr, hw']
    exact Or.inr ⟨r, hleaf, hwΛ, hhΛ⟩

/-- Right-spine version of left_step_dichotomy_survival_wide. -/
theorem right_step_dichotomy_survival_wide
    (n C : ℕ) (hn : 0 < n) (hC : C ≤ 10)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (P L : Node) (w : ℕ)
    (hs : step n C P = .branch w L (N m))
    (hI : OffInv n P) (hpP : 0 < P.F.p) (hqP : 0 < P.F.q)
    (e0 : eps2 n (N 0) ≤ 13 / 2)
    (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) →
      UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ)))
    (hqp : (N m).F.q < (N m).F.p)
    (hΛ : 23 ≤ LamOf n (((N m).F.q : ℕ) : ℝ)
      (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ))
    (he1 : eps1 n (postStrip n (N m)) ≤ 15 / 2) :
    (∃ (w' : ℕ) (L' R' : Node), step n C (N m) = .branch w' L' R') ∨
    (∃ r : FallbackReason,
      step n C (N m) =
        .leaf (.fallback r) (1 + min (postStrip n (N m)).w
          (postStrip n (N m)).h) ∧
      LamOf n (((N m).F.q : ℕ) : ℝ)
          (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) -
            21 / 2 < ((postStrip n (N m)).w : ℝ) ∧
      LamOf n (((N m).F.q : ℕ) : ℝ)
          (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) -
            21 / 2 < ((postStrip n (N m)).h : ℝ)) := by
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ :=
    right_node_dims_of_lam23_wide n C hn hC N S P L w hs
      hI hpP hqP e0 g0 hup hK hA hqp hΛ he1
  by_cases hb : ∃ (w' : ℕ) (L' R' : Node), step n C (N m) = .branch w' L' R'
  · exact Or.inl hb
  · right
    have hcore := step_eq_core n C (N m) hwC hhC
    have hnb :
        ¬ ∃ (w' : ℕ) (L' R' : Node),
          stepCore n C (postStrip n (N m)) = .branch w' L' R' := by
      rintro ⟨w', L', R', h⟩
      exact hb ⟨w', L', R', hcore.trans h⟩
    obtain ⟨r, w', hr⟩ :=
      stepCore_fallback_of_not_branch n C _ hwC hhC hnb
    obtain ⟨hw', -, -⟩ := stepCore_fallback n C _ r w' hr
    have hleaf :
        step n C (N m) =
          .leaf (.fallback r) (1 + min (postStrip n (N m)).w
            (postStrip n (N m)).h) := by
      rw [hcore, hr, hw']
    exact Or.inr ⟨r, hleaf, hwΛ, hhΛ⟩

end Sladkey
end DirichletDivisor

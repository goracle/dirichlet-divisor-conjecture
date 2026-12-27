import DirichletDivisor.FrequencyLocalized.MordellLeafSum

/-!
# Hand-synchronised operation counts for the Mordell window evaluator (WP6, risk R5)

**Status: hand-synchronised, NOT formally tied to the value definitions.** The loop bounds are the
value definitions' own (`mordellAllN`, `mordellNmax`, `winCount`); the per-coefficient node counts
are the ones the explicit value lemmas use (`centralNr` for the central/quadrature route). The sync
lemmas below tie the *loop bounds*; the per-operation costs are a stated model.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Operations to produce one coefficient: `20` per quadrature node (central node count `nr`) plus a
constant overhead (E-recurrence step / Γ-series step / peeled correction). -/
def mordellCoefOps (nr : ℕ) : ℕ := 20 * (nr + 1) + 40

/-- Operations of one window polynomial: `N` coefficients plus a Horner evaluation. -/
def mordellWinOps (N nr : ℕ) : ℕ := N * (mordellCoefOps nr + 4) + 10

theorem mordellWinOps_mono_N {N N' : ℕ} (nr : ℕ) (h : N ≤ N') : mordellWinOps N nr ≤ mordellWinOps N' nr := by
  unfold mordellWinOps; nlinarith

theorem mordellWinOps_mono_nr (N : ℕ) {nr nr' : ℕ} (h : nr ≤ nr') : mordellWinOps N nr ≤ mordellWinOps N nr' := by
  unfold mordellWinOps mordellCoefOps; nlinarith

/-- **Sync lemma**: the window op count at the value definition's degree `mordellAllN` is bounded by
the uniform one at `mordellNmax`. -/
theorem mordellWinOps_unif (σ u0 δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (nr : ℕ) :
    mordellWinOps (mordellAllN σ u0 δ) nr ≤ mordellWinOps (mordellNmax σ δ) nr :=
  mordellWinOps_mono_N nr (mordellAllN_le_max σ u0 δ hσ hδ)

end ThreeTen
end DirichletDivisor

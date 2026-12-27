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

/-- Operations of one level: `W · N` windows (`W = (csOf τ).W`, `N` integer pieces), each one window
polynomial of degree at most `Nd`. -/
def levelOps (W N Nd nr : ℕ) : ℕ := W * N * mordellWinOps Nd nr + 10

/-- Operations of the schedule: `2L` k-terms, each at most `levelOps`. -/
def schedOps (L W N Nd nr : ℕ) : ℕ := 2 * L * levelOps W N Nd nr + 10

theorem levelOps_mono {W N N' Nd Nd' nr nr' : ℕ} (hN : N ≤ N') (hd : Nd ≤ Nd') (hr : nr ≤ nr') :
    levelOps W N Nd nr ≤ levelOps W N' Nd' nr' := by
  unfold levelOps
  have h1 := mordellWinOps_mono_N nr hd
  have h2 := mordellWinOps_mono_nr Nd' hr
  have h3 : mordellWinOps Nd nr ≤ mordellWinOps Nd' nr' := h1.trans h2
  have := Nat.mul_le_mul (Nat.mul_le_mul_left W hN) h3
  omega

/-- **Level ops from the closed-form window count**: with `W ≤ Wb`, `N ≤ Nb` (`Nb` from `NOf_le`),
`degree ≤ Nmax`, the level costs at most `Wb · Nb · mordellWinOps Nmax nr + 10`. -/
theorem levelOps_le (W Wb N Nb Nd Nmax nr : ℕ) (hW : W ≤ Wb) (hN : N ≤ Nb) (hd : Nd ≤ Nmax) :
    levelOps W N Nd nr ≤ levelOps Wb Nb Nmax nr := by
  unfold levelOps
  have h3 : mordellWinOps Nd nr ≤ mordellWinOps Nmax nr := mordellWinOps_mono_N nr hd
  have := Nat.mul_le_mul (Nat.mul_le_mul hW hN) h3
  omega

theorem schedOps_le_of {L W N Nd nr : ℕ} {B : ℕ} (h : levelOps W N Nd nr ≤ B) : schedOps L W N Nd nr ≤ 2 * L * B + 10 := by
  unfold schedOps
  have := Nat.mul_le_mul_left (2 * L) h
  omega

end ThreeTen
end DirichletDivisor

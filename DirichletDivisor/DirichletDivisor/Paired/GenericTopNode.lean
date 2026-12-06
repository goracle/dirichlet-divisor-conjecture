import DirichletDivisor.Paired.GeneralWeightPartition
import DirichletDivisor.Sladkey.WeightedTop

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# A top-loop node region as a product-band sum, for any weight

Generic-weight copy of `weightedTopNodeRegion_eq_productBandSum`: the same
bijection `(u,v) ↦ (X,Y)` between the node's lattice points and the tangent
band, with the summand `F (x*y)` in place of `n + 1 - x*y`.  Only the last
step differs; `N.H u v = X * Y` holds by `rfl`.

This identifies `F (N.H u v)` with the product-weight `f (x*y)` of
`cumSum`, which is the node-level ingredient of the generic-weight
top-level decomposition `hdecomp` in `TruncatedAssembly.lean`.
-/

variable {R : Type*} [AddCommMonoid R]

theorem nodeWeightSum_eq_productBandSum
    (F : ℤ → R)
    (n : ℕ) (N : Node) (a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5) (hC2 : N.c2 = c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5) :
    nodeWeightSum F n N =
      Finset.sum
        (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5)
        (fun (p : ℤ × ℤ) => F (p.1 * p.2)) := by
  classical
  have hC2Z : (c2 : ℤ) =
      (a2 : ℤ) * (x2 : ℤ) + (y2 : ℤ) := by
    exact_mod_cast hC2form
  have hmap :
      ∀ (p : ℕ × ℕ), p ∈ Node.weightedPointSet n N →
        (N.weightedX p.1 p.2, N.weightedY p.1 p.2) ∈
          weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5 := by
    intro p hp
    have hbounds := weightedTopNodeRegion_subset_productBand
        n N a2 x2 y2 x5 y5 c2 c5
        hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form
        hW hH hWpos hHpos
    rcases hbounds p hp with
      ⟨hxlo, hxhi, hyOldLo, hyOldHi, hyNewLo, hyNewHi, hprod⟩
    have hxpos : (1 : ℤ) ≤ N.weightedX p.1 p.2 := by
      linarith [hxlo]
    have hdiff : (1 : ℤ) ≤
        (x2 : ℤ) - N.weightedX p.1 p.2 := by
      linarith [hxhi]
    have ha2 : (0 : ℤ) ≤ (a2 : ℤ) := by positivity
    have hdiff0 : (0 : ℤ) ≤
        (x2 : ℤ) - N.weightedX p.1 p.2 := by linarith [hdiff]
    have hprodNonneg : (0 : ℤ) ≤
        (a2 : ℤ) * ((x2 : ℤ) - N.weightedX p.1 p.2) :=
      mul_nonneg ha2 hdiff0
    have hy2 : (0 : ℤ) ≤ (y2 : ℤ) := by positivity
    have hypos : (1 : ℤ) ≤ N.weightedY p.1 p.2 := by
      rw [hC2Z] at hyOldLo
      nlinarith [hprodNonneg]
    have hprodLower :
        N.weightedY p.1 p.2 ≤
          N.weightedX p.1 p.2 * N.weightedY p.1 p.2 := by
      calc
        N.weightedY p.1 p.2 =
            1 * N.weightedY p.1 p.2 := by ring
        _ ≤ N.weightedX p.1 p.2 * N.weightedY p.1 p.2 :=
          mul_le_mul_of_nonneg_right hxpos (by linarith)
    have hyn : N.weightedY p.1 p.2 ≤ (n : ℤ) :=
      hprodLower.trans hprod
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_product.mpr
      ⟨Finset.mem_Icc.mpr ⟨hxlo, hxhi⟩,
       Finset.mem_Icc.mpr ⟨hypos, hyn⟩⟩, ?_⟩
    exact ⟨hyOldLo, hyOldHi, hyNewLo, hyNewHi, hprod⟩
  have hinj :
      ∀ (p₁ : ℕ × ℕ) (hp₁ : p₁ ∈ Node.weightedPointSet n N)
        (p₂ : ℕ × ℕ) (hp₂ : p₂ ∈ Node.weightedPointSet n N),
        (N.weightedX p₁.1 p₁.2, N.weightedY p₁.1 p₁.2) =
          (N.weightedX p₂.1 p₂.2, N.weightedY p₂.1 p₂.2) →
            p₁ = p₂ := by
    intro p₁ hp₁ p₂ hp₂ h
    exact Node.weightedCoordinates_injective N h
  have hsurj :
      ∀ (q : ℤ × ℤ),
        q ∈ weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5 →
        ∃ (p : ℕ × ℕ), ∃ (_hp : p ∈ Node.weightedPointSet n N),
          (N.weightedX p.1 p.2, N.weightedY p.1 p.2) = q := by
    intro q hq
    rcases Finset.mem_filter.mp hq with ⟨hqbox, hqcond⟩
    rcases Finset.mem_product.mp hqbox with ⟨hxbox, hybox⟩
    rcases hqcond with
      ⟨hyOldLo, hyOldHi, hyNewLo, hyNewHi, hxyZ⟩
    have hxlo : (x5 : ℤ) + 1 ≤ q.1 :=
      (Finset.mem_Icc.mp hxbox).1
    have hxhi : q.1 ≤ (x2 : ℤ) - 1 :=
      (Finset.mem_Icc.mp hxbox).2
    have hypos : (1 : ℤ) ≤ q.2 :=
      (Finset.mem_Icc.mp hybox).1
    have hyn : q.2 ≤ (n : ℤ) :=
      (Finset.mem_Icc.mp hybox).2
    have hx0 : 0 ≤ q.1 := by omega
    have hy0 : 0 ≤ q.2 := by omega
    let x : ℕ := q.1.toNat
    let y : ℕ := q.2.toNat
    have hxCast : (x : ℤ) = q.1 := by
      exact Int.toNat_of_nonneg hx0
    have hyCast : (y : ℤ) = q.2 := by
      exact Int.toNat_of_nonneg hy0
    have hxlo' : (x5 : ℤ) + 1 ≤ (x : ℤ) := by
      simpa [hxCast] using hxlo
    have hxhi' : (x : ℤ) ≤ (x2 : ℤ) - 1 := by
      simpa [hxCast] using hxhi
    have hyOldLo' :
        (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) + 1 ≤ (y : ℤ) := by
      simpa [hxCast, hyCast] using hyOldLo
    have hyOldHi' :
        (y : ℤ) ≤
          (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ) := by
      simpa [hxCast, hyCast] using hyOldHi
    have hyNewLo' :
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) := by
      simpa [hxCast, hyCast] using hyNewLo
    have hyNewHi' :
        (y : ℤ) ≤
          ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ) := by
      simpa [hxCast, hyCast] using hyNewHi
    have hxy : x * y ≤ n := by
      have hxy' : (x : ℤ) * (y : ℤ) ≤ (n : ℤ) := by
        simpa [hxCast, hyCast] using hxyZ
      exact_mod_cast hxy'
    rcases weightedTopNode_localCoordinates_of_productBand
        n N a2 x2 y2 x5 y5 c2 c5
        hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form
        hW hH hWpos hHpos x y hxlo' hxhi'
        hyOldLo' hyOldHi' hyNewLo' hyNewHi' hxy with
      ⟨u, v, hmem, hX, hY⟩
    have hXq : N.weightedX u v = q.1 := by
      calc
        N.weightedX u v = (x : ℤ) := hX
        _ = q.1 := hxCast
    have hYq : N.weightedY u v = q.2 := by
      calc
        N.weightedY u v = (y : ℤ) := hY
        _ = q.2 := hyCast
    exact ⟨(u, v), ⟨hmem, Prod.ext hXq hYq⟩⟩
  unfold nodeWeightSum
  refine Finset.sum_bij
    (fun (p : ℕ × ℕ) (_hp : p ∈ Node.weightedPointSet n N) =>
      (N.weightedX p.1 p.2, N.weightedY p.1 p.2))
    hmap hinj hsurj ?_
  intro p hp
  rfl

end Paired
end DirichletDivisor

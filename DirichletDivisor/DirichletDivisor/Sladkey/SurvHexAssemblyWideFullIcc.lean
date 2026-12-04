import DirichletDivisor.Sladkey.SurvHexAssemblyWide
import DirichletDivisor.Sladkey.SurvHexRootGapSmall

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
Assemble the wide Hex context directly from a full emitted root prefix.
Unlike hexCtxWide_of_posRoots, this version proves positive-root coverage
internally from the widened adjacent-floor gap estimate.
-/
theorem hexCtxWide_of_fullIcc
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ)
    (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (hfull : Finset.Icc 1 R ⊆ rs0)
    (t c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (ht4000 : 4000 ≤ t)
    (hRt : (R : ℝ) ≤ c' * t)
    (hcRwide : c' * t + 1 ≤ t / 10)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0,
      C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) *
          ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hXR : X ≤ R)
    (hXplus : (X : ℝ) + 1 ≤ t / 4000) :
    HexCtxWide n C F
      (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))
      (posRoots Wv Hv rs0) t X := by
  have hcov := hexCov_of_fullIcc_wide n X R t Wv Hv X2 Y2 Y5 rs0
    hXR hfull hn ht hX2 hY2 hY5 hW hH (by linarith [hXplus])
  exact hexCtxWide_of_posRoots n C F hC hF Wv Hv C1 C2 X2 Y2 Y5
    rs0 R hrs t c' hn ht ht4000 hRt hcRwide
    hX2 hX2pos hY2 hY5 hC1 hC2 hW hH X hXplus hcov

end Sladkey
end DirichletDivisor

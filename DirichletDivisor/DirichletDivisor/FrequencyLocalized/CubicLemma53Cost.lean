module

public import DirichletDivisor.FrequencyLocalized.CubicNearCost
public import DirichletDivisor.FrequencyLocalized.CubicLemma53Closed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operation count of Lemma 5.3 with the closed parameters

The near evaluation uses `N = 4l+4` pieces, `T` Taylor terms and far evaluations of order
`L = l + T`, each with truncation `D ≤ nearDb`; the far evaluation uses order `l + 1` and
`D ≤ nearDb (l+1)`.  Both are bounded by the single polynomial `nearCostEnvelope` of the
sum of the size parameters (`c` is the cost of one moment call).  The sizes entering
`nearDb` are logarithmic in `Λ`, hence polylogarithmic in the Hiary ranges.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem nearCostEnvelope_mono {B B' : ℕ} (h : B ≤ B') : nearCostEnvelope B ≤ nearCostEnvelope B' := by
  unfold nearCostEnvelope
  gcongr

theorem lemma53_near_ops_le (s l T N c : ℕ) (Λ : ℝ) :
    nearPartitionTOps N T (l + T) (nearDb s (l + T + 1) Λ) c ≤
      nearCostEnvelope (N + T + (l + T) + nearDb s (l + T + 1) Λ + c) :=
  nearPartitionTOps_le_envelope _ _ _ _ _ _ (by omega) (by omega) (by omega) (by omega)
    (by omega)

theorem lemma53_far_ops_le (s l c : ℕ) (Λ : ℝ) :
    farEvalOps (l + 1) (nearDb s (l + 1) Λ) c ≤
      nearCostEnvelope (1 + 1 + (l + 1) + nearDb s (l + 1) Λ + c) := by
  have h := nearPartitionTOps_le_envelope 1 1 (l + 1) (nearDb s (l + 1) Λ) c
    (1 + 1 + (l + 1) + nearDb s (l + 1) Λ + c) (by omega) (by omega) (by omega) (by omega)
    (by omega)
  unfold nearPartitionTOps at h
  omega

/-- **Lemma 5.3 total operation count** (either branch of `lemma53_closed`). -/
theorem lemma53_ops_le (s l T N c : ℕ) (Λn Λf : ℝ) :
    max (nearPartitionTOps N T (l + T) (nearDb s (l + T + 1) Λn) c)
        (farEvalOps (l + 1) (nearDb (s + 1) (l + 1) Λf) c) ≤
      nearCostEnvelope (N + 1 + T + (l + T) + nearDb s (l + T + 1) Λn +
        nearDb (s + 1) (l + 1) Λf + c + 2) := by
  refine max_le ?_ ?_
  · refine (lemma53_near_ops_le s l T N c Λn).trans ?_
    exact nearCostEnvelope_mono (by omega)
  · refine (lemma53_far_ops_le (s + 1) l c Λf).trans ?_
    exact nearCostEnvelope_mono (by omega)

end ThreeTen
end DirichletDivisor

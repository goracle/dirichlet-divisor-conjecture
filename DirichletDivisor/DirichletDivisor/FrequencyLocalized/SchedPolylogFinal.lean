import DirichletDivisor.FrequencyLocalized.SchedOpsPolylog
import DirichletDivisor.FrequencyLocalized.SchedLeafOK
import DirichletDivisor.FrequencyLocalized.TermBandsSize

/-!
# Polylog schedule op count (explicit polynomial in `w = lgu δ + lgu σ`)
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Per-window-polynomial node count bound as a polynomial in `w = lgu δ + lgu σ`. -/
noncomputable def nrPoly (w : ℝ) : ℝ :=
  2356 * (50100 + 17 * w) ^ 2 * (130 * (w + 800) ^ 2) + 2356 * (50100 + 17 * w) ^ 2

theorem nr_le_nrPoly (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) (nr : ℕ)
    (hR : nr ≤ max (oracleNodeTerms (σ / 2) δ) (edgeNodeTerms σ δ * edgeQuadStar σ δ)) :
    (nr : ℝ) ≤ nrPoly (lgu δ + lgu σ) := by
  have hD := lgu_nonneg δ
  have hS := lgu_nonneg σ
  have h1 := oracleNodeTerms_poly (σ / 2) δ hδ (by linarith)
  have h2 := edgeNodeTerms_poly σ δ hσ hσ1 hδ
  have h3 := edgeQuadStar_le σ δ hσ hσ1 hδ
  rw [show 2 * (σ / 2) = σ by ring] at h1
  have hw : 0 ≤ lgu δ + lgu σ := by linarith
  have o : (oracleNodeTerms (σ / 2) δ : ℝ) ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 := by
    refine h1.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ 2) (by norm_num))
    linarith
  have e : ((edgeNodeTerms σ δ * edgeQuadStar σ δ : ℕ) : ℝ) ≤
      2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 * (130 * (lgu δ + lgu σ + 800) ^ 2) := by
    push_cast
    exact mul_le_mul h2 h3 (by positivity) (by positivity)
  have hnr : (nr : ℝ) ≤ max (oracleNodeTerms (σ / 2) δ : ℝ) ((edgeNodeTerms σ δ * edgeQuadStar σ δ : ℕ) : ℝ) := by
    rcases max_cases (oracleNodeTerms (σ / 2) δ) (edgeNodeTerms σ δ * edgeQuadStar σ δ) with ⟨h, _⟩ | ⟨h, _⟩
    · exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_left _ _)
    · exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_right _ _)
  refine hnr.trans (max_le ?_ ?_)
  · unfold nrPoly; have : 0 ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 * (130 * (lgu δ + lgu σ + 800) ^ 2) := by positivity
    linarith
  · unfold nrPoly; have : 0 ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 := by positivity
    linarith

/-- **Polylog schedule ops** at `σ = 1/n0`, any `δ` with `0<δ≤1`: the count is
`2L(P(Db(20(nrPoly w+1)+44)+10)+10)+10` with `Db = 200000(w+1)`, `w = lgu δ + lgu σ`. -/
theorem schedOps_polylog (L W N Nd nr : ℕ) (P σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ)
    (hP : ((W * N : ℕ) : ℝ) ≤ P)
    (hD : Nd ≤ mordellNmax σ δ)
    (hR : nr ≤ max (oracleNodeTerms (σ / 2) δ) (edgeNodeTerms σ δ * edgeQuadStar σ δ)) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (P * (200000 * (lgu δ + lgu σ + 1) * (20 * (nrPoly (lgu δ + lgu σ) + 1) + 44) + 10) + 10) + 10 := by
  have hDb : (Nd : ℝ) ≤ 200000 * (lgu δ + lgu σ + 1) :=
    (Nat.cast_le.2 hD).trans (mordellNmax_le_w σ δ hσ hσ1 hδ)
  exact schedOps_win_le L W N Nd nr P _ _ hP hDb (nr_le_nrPoly σ δ hσ hσ1 hδ nr hR)

theorem nrPoly_mono {a b : ℝ} (ha : 0 ≤ a) (h : a ≤ b) : nrPoly a ≤ nrPoly b := by
  unfold nrPoly; gcongr

/-- **Polylog schedule ops with explicit bit size.** At `σ = 1/n0`, `δ = remParDelta`, the op count
is bounded by the polynomial with `w ≤ Wb := (ℓ + k(j+1) + p + R + t + 5) + R`. -/
theorem schedOps_polylog_bits (s0 : RecipState) (n0 L W N Nd nr : ℕ) (K xa xb : ℝ) (j : ℕ) (T P : ℝ)
    (hT : 0 < T) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L)
    (R k p ℓ t : ℕ) (hn0 : 1 ≤ n0) (hn0R : n0 ≤ 2 ^ R) (hKk : K ≤ 2 ^ k)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) (hLℓ : L ≤ 2 ^ ℓ) (hTt : 1 / T ≤ 2 ^ t)
    (hd1 : remParDelta s0 n0 L K xa xb j T ≤ 1)
    (hP : ((W * N : ℕ) : ℝ) ≤ P)
    (hD : Nd ≤ mordellNmax (1 / (n0 : ℝ)) (remParDelta s0 n0 L K xa xb j T))
    (hR : nr ≤ max (oracleNodeTerms (1 / (n0 : ℝ) / 2) (remParDelta s0 n0 L K xa xb j T))
      (edgeNodeTerms (1 / (n0 : ℝ)) (remParDelta s0 n0 L K xa xb j T) *
        edgeQuadStar (1 / (n0 : ℝ)) (remParDelta s0 n0 L K xa xb j T))) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (P * (200000 * (((ℓ + k * (j + 1) + p + R + t + 5 : ℕ) : ℝ) + R + 1) *
        (20 * (nrPoly (((ℓ + k * (j + 1) + p + R + t + 5 : ℕ) : ℝ) + R) + 1) + 44) + 10) + 10) + 10 := by
  have hn0r : (1 : ℝ) ≤ n0 := by exact_mod_cast hn0
  have hn0pos : (0 : ℝ) < n0 := by linarith
  have hσ : 0 < 1 / (n0 : ℝ) := by positivity
  have hσ1 : 1 / (n0 : ℝ) ≤ 1 := div_le_one_of_le₀ hn0r hn0pos.le
  have hδpos : 0 < remParDelta s0 n0 L K xa xb j T := by unfold remParDelta; positivity
  have hb := remParDelta_bits s0 n0 L K xa xb j T hT hK hxab hL R k p ℓ t hn0 hn0R hKk hxa hxb hLℓ hTt
  have hlδ : lgu (remParDelta s0 n0 L K xa xb j T) ≤ ((ℓ + k * (j + 1) + p + R + t + 5 : ℕ) : ℝ) :=
    lgu_le_of_inv _ hδpos _ hb
  have hlσ : lgu (1 / (n0 : ℝ)) ≤ R := by
    apply lgu_le_of_inv _ hσ
    simpa using (show (n0 : ℝ) ≤ 2 ^ R by exact_mod_cast hn0R)
  have hmain := schedOps_polylog L W N Nd nr P _ _ hσ hσ1 hδpos hP hD hR
  have hw0 : 0 ≤ lgu (remParDelta s0 n0 L K xa xb j T) + lgu (1 / (n0 : ℝ)) :=
    add_nonneg (lgu_nonneg _) (lgu_nonneg _)
  have hwb : lgu (remParDelta s0 n0 L K xa xb j T) + lgu (1 / (n0 : ℝ)) ≤
      ((ℓ + k * (j + 1) + p + R + t + 5 : ℕ) : ℝ) + R := by linarith
  have hnp := nrPoly_mono hw0 hwb
  have hP0 : 0 ≤ P := le_trans (Nat.cast_nonneg _) hP
  refine hmain.trans ?_
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg _
  have hnn : 0 ≤ nrPoly (lgu (remParDelta s0 n0 L K xa xb j T) + lgu (1 / (n0 : ℝ))) := by
    unfold nrPoly; positivity
  gcongr

theorem remParDelta_le_quarter (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ)
    (hT : 0 < T) (hT4 : T ≤ 4) : remParDelta s0 n0 L K xa xb j T ≤ 1 := by
  unfold remParDelta
  have : (0 : ℝ) ≤ |schedFloorA s0 n0 L K xa xb j| := abs_nonneg _
  rw [div_le_one (by positivity)]
  nlinarith

/-- **Conditional end-to-end polylog schedule theorem.** Under the leaf condition `SchedLeafOK`
(every window error monotone affine with coefficients `≤ 2^T`, `≤ 2^cnt` windows per level) and
bit-size hypotheses on `n0, K, xa, xb, L, 1/T, bmax`, all four accuracy parameters satisfy
`1/δ, 1/η, 1/ε, 1/εA ≤ 2^polylog`, and the op count is bounded by an explicit polynomial. -/
theorem schedule_polylog (s0 : RecipState) (n0 L W N Nd nr : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (T0 P : ℝ) (hT : 0 < T0) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L)
    (Rn k p ℓ t T cnt bB a : ℕ) (B : ℕ) (hB : 0 < B) (hrat : RatInv B s0) (hBb : B ≤ 2 ^ bB)
    (hα : |s0.2.1| ≤ 2 ^ a) (hn0 : 1 ≤ n0) (hn0R : n0 ≤ 2 ^ Rn) (hKk : K ≤ 2 ^ k)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) (hLℓ : L ≤ 2 ^ ℓ) (hTt : 1 / T0 ≤ 2 ^ t)
    (hT4 : T0 ≤ 4)
    (hleaf : SchedLeafOK T cnt s0 n0 L q0 q1 q2 c K xa xb (remParDelta s0 n0 L K xa xb j T0)
      (remParEta s0 n0 L K xa xb j T0) j R m)
    (hP : ((W * N : ℕ) : ℝ) ≤ P)
    (hD : Nd ≤ mordellNmax (1 / (n0 : ℝ)) (remParDelta s0 n0 L K xa xb j T0))
    (hR : nr ≤ max (oracleNodeTerms (1 / (n0 : ℝ) / 2) (remParDelta s0 n0 L K xa xb j T0))
      (edgeNodeTerms (1 / (n0 : ℝ)) (remParDelta s0 n0 L K xa xb j T0) *
        edgeQuadStar (1 / (n0 : ℝ)) (remParDelta s0 n0 L K xa xb j T0))) :
    1 / remParDelta s0 n0 L K xa xb j T0 ≤ 2 ^ (ℓ + k * (j + 1) + p + Rn + t + 5) ∧
    1 / remParEta s0 n0 L K xa xb j T0 ≤
      2 ^ (ℓ + (k * (j + 1) + (p + 1) + (2 * p + 5) + Rn +
        ((((bB * Rn + a + Rn + 3) + p + 4) + 4 + Rn) + (9100 + 4 * ((ℓ + k * (j + 1) + p + Rn + t + 5) + Rn) + (7700 + 5 * (ℓ + k * (j + 1) + p + Rn + t + 5))) + 1)) + t + 4) ∧
    1 / remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T0 ≤ 2 ^ ((cnt + T) + ℓ + t + 4) ∧
    1 / remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T0 ≤ 2 ^ ((cnt + T) + ℓ + t + 4) ∧
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (P * (200000 * (((ℓ + k * (j + 1) + p + Rn + t + 5 : ℕ) : ℝ) + Rn + 1) *
        (20 * (nrPoly (((ℓ + k * (j + 1) + p + Rn + t + 5 : ℕ) : ℝ) + Rn) + 1) + 44) + 10) + 10) + 10 := by
  have hd1 := remParDelta_le_quarter s0 n0 L K xa xb j T0 hT hT4
  have e := schedule_eps_bits s0 n0 L q0 q1 q2 c K xa xb j R m T0 hT T cnt ℓ t hLℓ hTt hleaf
  exact ⟨remParDelta_bits s0 n0 L K xa xb j T0 hT hK hxab hL Rn k p ℓ t hn0 hn0R hKk hxa hxb hLℓ hTt,
    remParEta_bits s0 n0 L K xa xb j T0 hT hK hxab hL (2 ^ ((bB * Rn + a + Rn + 3) + p + 4))
      (termBands_sched B hB s0 hrat n0 L hL xa xb hxab Rn bB a p hn0R hBb hα hxa hxb)
      (tau_pos_of_lens s0 n0 L hL) Rn k p ((bB * Rn + a + Rn + 3) + p + 4) (ℓ + k * (j + 1) + p + Rn + t + 5) ℓ t hn0 hn0R hKk hxa hxb
      le_rfl hLℓ hTt hd1 (remParDelta_bits s0 n0 L K xa xb j T0 hT hK hxab hL Rn k p ℓ t hn0 hn0R hKk hxa hxb hLℓ hTt),
    e.1, e.2,
    schedOps_polylog_bits s0 n0 L W N Nd nr K xa xb j T0 P hT hK hxab hL Rn k p ℓ t hn0 hn0R hKk hxa hxb
      hLℓ hTt hd1 hP hD hR⟩

end ThreeTen
end DirichletDivisor

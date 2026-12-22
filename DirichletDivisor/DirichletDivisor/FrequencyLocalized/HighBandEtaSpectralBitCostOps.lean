module

import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- Audited word-operation envelope for one signed fixed-point phase.

The initial exponential is expI at precision p0+k+2, hence it has
p0+k+6 Horner stages. Each stage performs one rounded Gaussian product and
one exact Gaussian addition. The expIpow4 wrapper performs three rounded
products, and squareN performs k more. The numerator/rounding bundle is
charged eight operations: two integer products, up to two sign changes, and
the four arithmetic operations in rdivG. -/
def highBandEtaSpectralPhaseWordOperations
    (p0 k : ℕ) : ℕ :=
  2 * (p0 + k + 6) + 3 + k + 8

/-- Word operations for one dyadic bump evaluation plus its normalization
by the precomputed bump-mass reciprocal. -/
def highBandEtaSpectralBumpSampleWordOperations
    (pArg q : ℕ) : ℕ :=
  q + 2 * pArg + 6

/-- Word-operation charge for the fixed work at one generated
trapezoid node, apart from its retained Fourier modes. The components are:
six clamp/negation operations; six endpoint-affine numerator operations;
twelve operations for the two rational offsets (including both
four-operation rdivG calls); two zero-mode products; four primitive-assembly
additions; seven reciprocal-square operations; six operations for constructing
the rational grid numerator/denominator; and the final subtraction/product. -/
def highBandEtaSpectralNodeFixedOverheadOperations : ℕ :=
  6 + 6 + 12 + 2 + 4 + 7 + 6 + 2

theorem highBandEtaSpectralNodeFixedOverheadOperations_eq :
    highBandEtaSpectralNodeFixedOverheadOperations = 45 := by
  norm_num [highBandEtaSpectralNodeFixedOverheadOperations]

/-- Four mode lists are evaluated at the two primitive endpoints:
positive and negative modes at each endpoint. Per mode we charge two table
reads (coefficient and integration scalar), the j+1 index, two rounded
products, and one phase subtraction. The four component accumulators add at
most 4L more. -/
def highBandEtaSpectralNodeModeAndAccumulatorOperations (L : ℕ) : ℕ :=
  6 * (4 * L) + 4 * (L - 1)

theorem highBandEtaSpectralNodeModeAndAccumulatorOperations_le
    (L : ℕ) :
    highBandEtaSpectralNodeModeAndAccumulatorOperations L ≤ 28 * L := by
  dsimp [highBandEtaSpectralNodeModeAndAccumulatorOperations]
  omega

/-- One-time cache materialization charge. The stored entries are the M
eta samples, 2L signed DFT coefficients, 2L signed integration scalars, J
rational-node weights, and three scalar cache values (mass reciprocal, grid
reciprocal, and zero-mode coefficient). -/
def highBandEtaSpectralCacheMaterializationOperations
    (M L J : ℕ) : ℕ :=
  M + 4 * L + J + 3

/-- Cached setup work for the eta sample table, the signed DFT
coefficient/scalar tables, and all J rational-node Poisson weights. Each DFT
summand charges one phase, one eta-table read, one rounded sample product,
and one accumulator addition. The per-mode fixed +3 charge covers coefficient
normalization and the fixed reciprocal/scaling operations used to construct
the integration scalar under the word-operation convention. Each node has
8L endpoint/anchor phases, 28L mode/lookup/index/accumulator operations, and
45 fixed arithmetic operations. The final term charges materialization of
every stored cache entry. -/
def highBandEtaSpectralSetupWordOperations
    (M L J pArg p0 k q : ℕ) : ℕ :=
  M * (2 * highBandEtaSpectralBumpSampleWordOperations pArg q + 4) +
    (2 * L + 1) *
      (M * (highBandEtaSpectralPhaseWordOperations p0 k + 3) + 3) +
    J * (8 * L * highBandEtaSpectralPhaseWordOperations p0 k +
      highBandEtaSpectralNodeModeAndAccumulatorOperations L +
      highBandEtaSpectralNodeFixedOverheadOperations) +
    highBandEtaSpectralCacheMaterializationOperations M L J

/-- After setup tables are cached, one new real frequency costs J outer
phase evaluations, J node-weight array reads, and J rounded node
products/accumulations. -/
def highBandEtaSpectralQueryWordOperations
    (J p0 k : ℕ) : ℕ :=
  J * (highBandEtaSpectralPhaseWordOperations p0 k + 3)

/-- Under the dimension and precision contracts, cached setup takes at most
(251B+2006B^2) s^5 fixed-point word operations. This is the explicit
polylogarithmic accounting behind the O(log^5 N) setup claim. -/
theorem highBandEtaSpectralSetupWordOperations_le
    (M L J pArg p0 k q S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q ≤
      (251 * B + 2006 * B ^ 2) * S ^ 5 := by
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow 2 S hS
  have hS3 : 1 ≤ S ^ 3 := Nat.one_le_pow 3 S hS
  have hS35 : S ^ 3 ≤ S ^ 5 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hphase :
      highBandEtaSpectralPhaseWordOperations p0 k ≤ 179 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations]
    omega
  have hphase3 :
      highBandEtaSpectralPhaseWordOperations p0 k + 3 ≤ 182 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations] at hphase ⊢
    omega
  have hsample :
      highBandEtaSpectralBumpSampleWordOperations pArg q ≤ 92 * S := by
    dsimp [highBandEtaSpectralBumpSampleWordOperations]
    omega
  have hsample2 :
      2 * highBandEtaSpectralBumpSampleWordOperations pArg q + 4 ≤
        188 * S := by
    dsimp [highBandEtaSpectralBumpSampleWordOperations] at hsample ⊢
    omega
  have hBS2 : 1 ≤ B * S ^ 2 := by
    nlinarith [hB, hS2]
  have h2L : 2 * L + 1 ≤ 3 * B * S ^ 2 := by
    calc
      2 * L + 1 ≤ 2 * (B * S ^ 2) + 1 :=
        Nat.add_le_add_right (Nat.mul_le_mul_left 2 hL) 1
      _ ≤ 3 * (B * S ^ 2) := by omega
      _ = 3 * B * S ^ 2 := by ring
  have hterm1 :
      M * (2 * highBandEtaSpectralBumpSampleWordOperations pArg q + 4) ≤
        188 * B * S ^ 5 := by
    calc
      _ ≤ (B * S ^ 2) * (188 * S) :=
        Nat.mul_le_mul hM hsample2
      _ = (188 * B) * S ^ 3 := by ring
      _ ≤ (188 * B) * S ^ 5 :=
        Nat.mul_le_mul_left (188 * B) hS35
      _ = 188 * B * S ^ 5 := by ring
  have hinnerDft :
      M * (highBandEtaSpectralPhaseWordOperations p0 k + 3) + 3 ≤
        (182 * B + 3) * S ^ 3 := by
    calc
      _ ≤ (B * S ^ 2) * (182 * S) + 3 := by
        exact Nat.add_le_add_right (Nat.mul_le_mul hM hphase3) 3
      _ = (182 * B) * S ^ 3 + 3 := by ring
      _ ≤ (182 * B) * S ^ 3 + 3 * S ^ 3 :=
        Nat.add_le_add_left (Nat.mul_le_mul_left 3 hS3) _
      _ = (182 * B + 3) * S ^ 3 := by ring
  have hterm2 :
      (2 * L + 1) *
          (M * (highBandEtaSpectralPhaseWordOperations p0 k + 3) + 3) ≤
        (546 * B ^ 2 + 9 * B) * S ^ 5 := by
    calc
      _ ≤ (3 * B * S ^ 2) * ((182 * B + 3) * S ^ 3) :=
        Nat.mul_le_mul h2L hinnerDft
      _ = (3 * B * (182 * B + 3)) * S ^ 5 := by ring
      _ = (546 * B ^ 2 + 9 * B) * S ^ 5 := by ring
  have hinnerNode :
      8 * L * highBandEtaSpectralPhaseWordOperations p0 k +
          highBandEtaSpectralNodeModeAndAccumulatorOperations L +
          highBandEtaSpectralNodeFixedOverheadOperations ≤
        (1460 * B + 45) * S ^ 3 := by
    have hphaseProduct :
        8 * L * highBandEtaSpectralPhaseWordOperations p0 k ≤
          1432 * B * S ^ 3 := by
      calc
        _ ≤ (8 * B * S ^ 2) * (179 * S) :=
          Nat.mul_le_mul
            (le_of_le_of_eq (Nat.mul_le_mul_left 8 hL) (by ring)) hphase
        _ = 1432 * B * S ^ 3 := by ring
    have hLterm :
        highBandEtaSpectralNodeModeAndAccumulatorOperations L ≤
          28 * B * S ^ 3 := by
      calc
        _ ≤ 28 * L :=
          highBandEtaSpectralNodeModeAndAccumulatorOperations_le L
        _ ≤ 28 * B * S ^ 2 :=
          le_of_le_of_eq (Nat.mul_le_mul_left 28 hL) (by ring)
        _ ≤ 28 * B * S ^ 3 := by
          have hpow : S ^ 2 ≤ S ^ 3 :=
            Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
          exact Nat.mul_le_mul_left (28 * B) hpow
    have hconst :
        highBandEtaSpectralNodeFixedOverheadOperations ≤ 45 * S ^ 3 := by
      rw [highBandEtaSpectralNodeFixedOverheadOperations_eq]
      exact Nat.mul_le_mul_left 45 hS3
    calc
      _ ≤ 1432 * B * S ^ 3 + 28 * B * S ^ 3 +
          highBandEtaSpectralNodeFixedOverheadOperations :=
        Nat.add_le_add (Nat.add_le_add hphaseProduct hLterm) le_rfl
      _ ≤ 1432 * B * S ^ 3 + 28 * B * S ^ 3 + 45 * S ^ 3 :=
        Nat.add_le_add_left hconst _
      _ = (1460 * B + 45) * S ^ 3 := by ring
  have hterm3 :
      J * (8 * L * highBandEtaSpectralPhaseWordOperations p0 k +
          highBandEtaSpectralNodeModeAndAccumulatorOperations L +
          highBandEtaSpectralNodeFixedOverheadOperations) ≤
        (1460 * B ^ 2 + 45 * B) * S ^ 5 := by
    calc
      _ ≤ (B * S ^ 2) * ((1460 * B + 45) * S ^ 3) :=
        Nat.mul_le_mul hJ hinnerNode
      _ = (1460 * B ^ 2 + 45 * B) * S ^ 5 := by ring
  have hS25 : S ^ 2 ≤ S ^ 5 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hBS2 : 1 ≤ B * S ^ 2 := by nlinarith [hB, hS2]
  have hthree : 3 ≤ 3 * (B * S ^ 2) := by
    simpa using Nat.mul_le_mul_left 3 hBS2
  have hcache :
      highBandEtaSpectralCacheMaterializationOperations M L J ≤
        9 * B * S ^ 5 := by
    dsimp [highBandEtaSpectralCacheMaterializationOperations]
    calc
      M + 4 * L + J + 3
          ≤ B * S ^ 2 + 4 * (B * S ^ 2) +
              B * S ^ 2 + 3 * (B * S ^ 2) := by
                exact Nat.add_le_add
                  (Nat.add_le_add
                    (Nat.add_le_add hM
                      (Nat.mul_le_mul_left 4 hL)) hJ) hthree
      _ = 9 * B * S ^ 2 := by ring
      _ = (9 * B) * S ^ 2 := by ring
      _ ≤ (9 * B) * S ^ 5 :=
        Nat.mul_le_mul_left (9 * B) hS25
      _ = 9 * B * S ^ 5 := by ring
  unfold highBandEtaSpectralSetupWordOperations
  calc
    _ ≤ 188 * B * S ^ 5 +
        (546 * B ^ 2 + 9 * B) * S ^ 5 +
        (1460 * B ^ 2 + 45 * B) * S ^ 5 +
        9 * B * S ^ 5 :=
      Nat.add_le_add
        (Nat.add_le_add (Nat.add_le_add hterm1 hterm2) hterm3)
        hcache
    _ = (251 * B + 2006 * B ^ 2) * S ^ 5 := by ring

/-- Per-query word-operation cost after the reusable spectral tables have
been constructed. -/
theorem highBandEtaSpectralQueryWordOperations_le
    (J p0 k S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hJ : J ≤ B * S ^ 2)
    (hp0 : p0 ≤ 36 * S) (hk : k ≤ 28 * S) :
    highBandEtaSpectralQueryWordOperations J p0 k ≤
      182 * B * S ^ 3 := by
  have hphase :
      highBandEtaSpectralPhaseWordOperations p0 k + 3 ≤ 182 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations]
    omega
  unfold highBandEtaSpectralQueryWordOperations
  calc
    _ ≤ (B * S ^ 2) * (182 * S) :=
      Nat.mul_le_mul hJ hphase
    _ = 182 * B * S ^ 3 := by ring


/-- Total word operations for one materialized setup followed by Q
independent frequency queries.  The shared setup is charged once; each
frequency then pays only the cached-query cost. -/
def highBandEtaSpectralMultiQueryWordOperations
    (Q M L J pArg p0 k q : ℕ) : ℕ :=
  highBandEtaSpectralSetupWordOperations M L J pArg p0 k q +
    Q * highBandEtaSpectralQueryWordOperations J p0 k

/-- Amortized setup-plus-query envelope for an arbitrary number Q of
frequencies.  The setup is paid once and the Q-dependent term remains
linear in the batch size. -/
theorem highBandEtaSpectralMultiQueryWordOperations_le
    (Q M L J pArg p0 k q S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralMultiQueryWordOperations
      Q M L J pArg p0 k q ≤
      (251 * B + 2006 * B ^ 2) * S ^ 5 +
        182 * Q * B * S ^ 3 := by
  have hsetup :=
    highBandEtaSpectralSetupWordOperations_le
      M L J pArg p0 k q S B hS hB
      hM hL hJ hpArg hp0 hk hq
  have hquery :=
    highBandEtaSpectralQueryWordOperations_le
      J p0 k S B hS hB hJ hp0 hk
  unfold highBandEtaSpectralMultiQueryWordOperations
  calc
    _ ≤ (251 * B + 2006 * B ^ 2) * S ^ 5 +
        Q * (182 * B * S ^ 3) :=
      Nat.add_le_add hsetup (Nat.mul_le_mul_left Q hquery)
    _ = (251 * B + 2006 * B ^ 2) * S ^ 5 +
        182 * Q * B * S ^ 3 := by ring

/-- If the batch contains at most B*S^2 frequencies, setup plus all
queries remains within one O(B^2*S^5) word-operation envelope. -/
theorem highBandEtaSpectralMultiQueryWordOperations_le_of_batch_bound
    (Q M L J pArg p0 k q S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2) (hQ : Q ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralMultiQueryWordOperations
      Q M L J pArg p0 k q ≤
      (251 * B + 2188 * B ^ 2) * S ^ 5 := by
  have hmulti :=
    highBandEtaSpectralMultiQueryWordOperations_le
      Q M L J pArg p0 k q S B hS hB
      hM hL hJ hpArg hp0 hk hq
  calc
    _ ≤ (251 * B + 2006 * B ^ 2) * S ^ 5 +
        182 * (B * S ^ 2) * B * S ^ 3 :=
      le_trans hmulti (Nat.add_le_add_left (by
        calc
          182 * Q * B * S ^ 3 =
              (182 * Q) * (B * S ^ 3) := by ring
          _ ≤ (182 * (B * S ^ 2)) * (B * S ^ 3) :=
            Nat.mul_le_mul_right (B * S ^ 3)
              (Nat.mul_le_mul_left 182 hQ)
          _ = 182 * (B * S ^ 2) * B * S ^ 3 := by ring
      ) _)
    _ = (251 * B + 2188 * B ^ 2) * S ^ 5 := by ring


/-- Combine two Nat cost bounds while keeping the large cost expressions
opaque to arithmetic automation. -/
theorem highBandEtaSpectral_add_rearrange_le
    (a t q x y z : ℕ) (h₁ : a + t ≤ x + y) (h₂ : q ≤ z) :
    a + q + t ≤ x + z + y := by
  calc
    a + q + t = (a + t) + q := by ac_rfl
    _ ≤ (x + y) + z := Nat.add_le_add h₁ h₂
    _ = x + z + y := by ac_rfl


end ThreeTen
end DirichletDivisor

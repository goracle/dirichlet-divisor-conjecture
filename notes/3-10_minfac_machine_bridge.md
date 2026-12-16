# 3/10 roadmap: minimum-factor bit-time bridge

**Status (2026-12-16).** The user has confirmed a green full-repository build through source commit de4decf, which includes the ceil/floor cubic half-block coefficient lemmas. The next source layer was added in commits f08dc2d and aed0c88; these two commits have **not yet** been included in a user-confirmed green build.

## External machine statement

The external repository is IsaacRudich/SubexponentialDeterministicFactoring. Its statement file is Challenge.lean and its theorem is:

\[
\exists M,\ \forall k\ge1,\ \exists C_k,\ \forall n,\quad
M.\mathrm{time}(n)\le C_k\,2^{\lfloor n/k\rfloor}.
\]

More precisely, Factoring.subexponentialRate returns one fixed FactoringMachine and, for every natural k with 1 ≤ k, a natural constant C such that FactorsWithin M (fun n => C * 2 ^ (n / k)). FactorsWithin includes M.time n ≤ C * 2 ^ (n / k) for every input length n. The machine computes Nat.minFac using Mathlib's binary Computability.encodeNat input and output encoding.

The external README explicitly says that full factorization by repeated application is not formalized in that project. Its theorem is a single minimum-factor call, not a full-factorization machine. The project is machine-checked but AI-generated and not human-audited, so the local use remains conditional on accepting that external theorem.

## Local Lean interface and bridge

The local interface in HighBandWindowCost.lean is:

\[
\mathrm{HighBandSubexponentialBitTime}(t)
:\Longleftrightarrow
\forall k\ge1,\ \exists C_k,\ \forall n,\quad
t(n)\le C_k\,2^{\lfloor n/k\rfloor}.
\]

It is deliberately stated abstractly. The external theorem supplies this property with t := M.time; the local project does not copy the roughly 36k-line external proof or add it as a Lake dependency.

The following source lemmas identify Mathlib's encoding length and natural bit size:

- highBand_encodeNat_length_eq_size:
  \[
  |\mathrm{Computability.encodeNat}(m)|=\mathrm{Nat.size}(m).
  \]
- highBand_nat_size_eq_log_two_add_one, for m>0:
  \[
  \mathrm{Nat.size}(m)=\mathrm{Nat.log}\ 2\ m+1.
  \]
- highBand_two_pow_size_le_two_mul:
  \[
  2^{\mathrm{Nat.size}(m)}\le2m.
  \]

The core theorem highBand_subexponential_bit_time_rpow_envelope proves that, for every ε>0, there is C_time≥0 such that

\[
(t(\mathrm{Nat.size}(m)):\mathbb R)\le C_{\epsilon}\,m^\epsilon
\qquad(m>0).
\]

The proof chooses k with 1/k≤ε, casts the natural time bound to ℝ, uses Nat.cast_div_le to compare the integer quotient n/k with n/k in ℝ, and uses 2^Nat.size(m)≤2m. The one-bit slack is absorbed in the leading constant 2C_k.

The definition highBandEncodedMinFacTime packages the left side as the per-call cost function. The theorem highBand_encoded_minFac_time_rpow_envelope exposes its exact pointwise envelope.

Finally, highBand_factorization_work_eventually_balanced_log_count_of_subexponential_minFac_bit_time plugs that envelope directly into the existing high-band arithmetic ledger. Its result includes the repeated-extraction count, per-call quotient update, divisor-generation schoolbook bit-cost, and band-filter charges already present in the ledger. The source commits are f08dc2d (single-call bridge) and aed0c88 (direct ledger instantiation).

## What this still does not prove

The bridge bounds one invocation of the external minimum-factor machine on one cofactor. It does **not** construct a TM that repeatedly:
- runs the fixed Nat.minFac machine on the current cofactor;
- records the factor and updates the cofactor by exact division;
- terminates and emits the complete prime-factor list and divisor outputs;
- applies the band filters.

The arithmetic costs of these wrapper operations are already modeled in the high-band ledger. What remains is a TM2-level construction and a time-composition theorem charging re-encoding, stack reset/head motion, loop control, and the repeated invocations. Do not describe full factorization as formalized until that construction is proved.

## Next checkpoint

Run git pull && lake build. If the source commits f08dc2d and aed0c88 build, the remaining high-band task is no longer the conversion from subexponential bit-time to m^ε: it is the actual repeated-call TM composition.
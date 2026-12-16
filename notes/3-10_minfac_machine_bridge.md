# 3/10 roadmap: minimum-factor bit-time bridge

**Status (2026-12-16):** research specification only; no local Lean bridge theorem has been added yet. The high-band arithmetic cost ledger is build-validated through commit 33111e3. The new ceil/floor cubic half-block arithmetic code at de4decf is separate and still awaits a local build.

## External machine statement

The external repository is IsaacRudich/SubexponentialDeterministicFactoring. Its statement file is Challenge.lean and the theorem is:

\[
\exists M,\ \forall k\ge1,\ \exists C_k,\ \forall n,\quad
M.\mathrm{time}(n)\le C_k\,2^{\lfloor n/k\rfloor}.
\]

More precisely, Factoring.subexponentialRate returns one fixed FactoringMachine and, for every natural k with 1 ≤ k, a natural constant C such that FactorsWithin M (fun n => C * 2 ^ (n / k)). FactorsWithin includes M.time n ≤ C * 2 ^ (n / k) for every input length n. The machine computes Nat.minFac using Mathlib's binary Computability.encodeNat input and output encoding.

The external README explicitly says that full factorization by repeated application is not formalized in that project. Its theorem is a single minimum-factor call, not a full-factorization machine. The project is machine-checked but AI-generated and not human-audited, so the local use remains conditional on accepting that external theorem.

## Bit length of an encoded natural

Mathlib defines:

- Computability.encodePosNum recursively by emitting one bit for each PosNum constructor;
- Computability.encodeNum as [] for zero and encodePosNum for a positive Num;
- Computability.encodeNat n := encodeNum n.

Mathlib's PosNum.natSize and Num.natSize count those same binary constructors, and Num.natSize_to_nat identifies the latter with Nat.size. The local bridge should prove the transparent helper:

\[
(\mathrm{Computability.encodeNat}(m)).\mathrm{length}
 = \mathrm{Nat.size}(m).
\]

For positive m, Mathlib's Nat.Size and Nat.Log facts give:

\[
\mathrm{Nat.size}(m)=\mathrm{Nat.log}\ 2\ m+1.
\]

A short proof route is:
1. Nat.pow_log_le_self 2 hm gives \(2^{\mathrm{Nat.log}\ 2\ m}\le m\), hence Nat.lt_size gives \(\mathrm{Nat.log}\ 2\ m<\mathrm{Nat.size}(m)\).
2. Nat.lt_pow_succ_log_self (by decide) m gives \(m<2^{\mathrm{Nat.log}\ 2\ m+1}\), hence Nat.size_le gives \(\mathrm{Nat.size}(m)\le\mathrm{Nat.log}\ 2\ m+1\).
3. Finish by omega.

## The per-call \(m^\epsilon\) conversion

Let \(\epsilon>0\). Choose an integer \(k\ge1\) with \(1/k\le\epsilon\). For \(m\ge1\), put \(n=\mathrm{Nat.size}(m)=\lfloor\log_2m\rfloor+1\). The external theorem gives:

\[
M.\mathrm{time}(n)
 \le C_k\,2^{\lfloor n/k\rfloor}
 \le C_k\,2^{n/k}
 \le C_k\,2^{(\log_2m+1)/k}
 = C_k\,2^{1/k}m^{1/k}
 \le 2C_k\,m^\epsilon.
\]

Thus the machine's single-call cost on the binary encoding of m has a pointwise \(C_\epsilon m^\epsilon\) envelope. The natural constant can be chosen as \(C_\epsilon=2C_k\), after casting to reals. The Lean theorem should first be stated abstractly for time : ℕ → ℕ and the property

\[
\forall k\ge1,\ \exists C_k,\ \forall n,\quad
time(n)\le C_k2^{n/k},
\]

then specialized to time := M.time using FactorsWithin.

## Proposed Lean units

1. Prove encodeNat_length_eq_size.
2. Prove nat_size_eq_log2_add_one for positive naturals.
3. Define or state a SubexponentialBitTime predicate matching the external FactorsWithin inequality.
4. Prove subexponentialBitTime_rpow_envelope: for every \(\epsilon>0\), there is \(C_\epsilon\ge0\) such that
   \[
   (time(\mathrm{Nat.size}(m)):\mathbb R)\le C_\epsilon(m:\mathbb R)^\epsilon
   \]
   for all \(m>0\).
5. Define the local single-call cost used by HighBandWindowCost from the encoded input length and instantiate the existing repeated-extraction work theorem with the resulting per-call envelope. Keep the external machine theorem as an explicit hypothesis/interface unless its project is deliberately added as a Lake dependency.

The final arithmetic ledger already has separate epsilon parameters for repeated-call count and per-call time, and it already charges quotient updates and divisor-output bit costs. Choose each exponent smaller than the requested final exponent before combining them.

## What this does not prove

This bridge only bounds one invocation of the external machine on one cofactor. A separate Lean result is still needed to construct a TM that repeatedly:
- runs the fixed Nat.minFac machine on the current cofactor;
- records the factor and updates the cofactor by exact division;
- terminates and emits the complete prime-factor list (and any needed divisor outputs);
- performs the band filters.

The arithmetic cost of these steps is now present in the local ledger. What remains is a TM2-level implementation and a time-composition theorem that charges the wrapper, re-encoding, stack reset/head motion, and loop control. Do not call the full factoring machine formalized until this composition is proved.

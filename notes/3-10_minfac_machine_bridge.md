# 3/10 roadmap: minimum-factor bit-time bridge

## Current live checkpoint (2026-12-20; user-confirmed build-green)

The fixed combined TM2 is now complete at the public-input, correctness, and
time-output levels. The user's latest full-repository build confirms the
December 20 batch, including the new quantitative and terminal-stack lemmas.

The central quantitative output theorem is
`HighBandBinaryQuotientTM2TimedCorrectness.quotientInitialFactorization_TM2OutputsInTime`.
Under the conditional single-call premise
`HighBandSubexponentialBitTime M.machine.time`, it gives, for every
positive input n, a genuine `Turing.TM2OutputsInTime` witness for the fixed
combined machine, with a bound `C_epsilon * n^(2*epsilon)`. The output
stack decodes to `quotientMinFacFactorSequence n`; its product is n. For
n>1 this is the reverse of Mathlib's `Nat.primeFactorsList n`, matching
the machine's newest-factor-first stack layout; the terminal input n=1
emits the factor 1.

The time proof includes the actual public `Turing.initList` prelude,
initial minFac invocation, factor capture and divisor setup, compiled
restoring-division quotient, terminal/even/odd dispatch, repeated restart
loading, all work-stack cleanup, and the strong-induction restart sum. The
uniform round allowance is a single-call minFac time plus a quadratic
bitlength/controller term. The output endpoint is proved equal to Mathlib's
canonical `Turing.haltList` configuration, not merely a configuration
whose label is halted.

The source-level quotient stack-growth theorem and the five-stack cleanup
length theorem are also build-green. Their common cleanup envelope is
`B(w)=14*w^2+29*w+7`; streaming and cofactor restoration preserve the five
stacks charged by the cleanup suffix.

**External-premise status:** the only algorithmic machine premise remains the
single-call `Nat.minFac` subexponential-time theorem from
IsaacRudich/SubexponentialDeterministicFactoring. Its `FactoringMachine`
type has Mathlib's binary `encodeNat` TM2 interface and finite stack
alphabets, and its `subexponentialRate` statement supplies exactly the
local `HighBandMinFacMachine` plus
`HighBandSubexponentialBitTime` contract. We do not import the external
36k-line proof into this repository; that result remains an explicit
conditional input and is AI-generated/not human-audited.

**Machine-to-window bridge (user-confirmed build-green 2026-12-20):**
`HighBandFactorizationMachineBridge.lean` takes the actual
repeated-factorization TM2 time envelope and feeds it into the once-per-
product high-band window ledger. The per-product factorization charge is
`C_machine * m^epsilon`, with the divisor-expansion schoolbook bit-cost
charged separately and active-band divisor enumeration handled by the
divisor-function envelope. The theorem also carries the genuine timed
factorization output, canonical decode, and product correctness. This is a
direct whole-factorization-machine bridge, rather than rebuilding repeated-
call cost from a per-call arithmetic proxy. The user has confirmed the
full repository build green with this module imported.

**Green high-mode work theorem (user-confirmed build-green):**
`highBand_tm2_factorization_work_rpow_envelope` packages the balanced-window
estimate as a clean `C_eta * N^(3/10+eta)` bound for the repeated
factorization runtime proxy plus divisor-generation bit cost and active-band
bookkeeping. This is conditional on the external single-call minFac premise.

**Green high-band kernel regularity and complex transform decay:**
`HighBandKernelRegularity.lean` proves
`|highBandKernel(xi)-highBandKernel(zeta)| <= 12*pi*|xi-zeta|`, evenness,
and the uniform magnitude bound `|highBandKernel(xi)| <= 3`.
`HighBandKernelGridApproximation.lean` propagates that modulus through
actual Poisson-weighted divisor-pair contributions. For the actual band
interiors the prefactor is at most `Y/H`; the dyadic family reuses the
same common once-per-product pair set. The rational floor-grid interface
bounds all actual interior frequency indices in a finite interval and
transfers entrywise table error to the full sum.
`HighBandKernelComplexDecay.lean` proves the full complex Fourier bound
`norm(K_complex(xi)) <= (3/5)*2^20 *
exp(-(2/sqrt 6)*sqrt(abs xi))`. The user has confirmed that these
foundations are included in the green build.

**Periodic trapezoidal evaluation (user-confirmed build-green,
2026-12-20):** `HighBandKernelFourierCoefficients.lean` proves the exact
periodized coefficient formula
`c_n(xi)=(3/4)*K_complex(xi-3*n/4)`. The finite-sample identity in
`HighBandKernelTrapezoid.lean` shows that averaging M equally spaced
samples selects exactly the Fourier modes divisible by M.
`HighBandKernelFourierSummability.lean` proves absolute summability from
the complex stretched-exponential decay, while
`HighBandKernelAliasTail.lean` bounds the noncentral aliases by a
square-root exponential times a reciprocal-square series.
`HighBandKernelTrapezoidError.lean` combines these into a normalized real
quadrature error and propagates it through the actual dyadic interiors with
the shared once-per-product pair-set multiplier
`J*|P_common|*(Y/H)`.

**Shared pair budget and total quadrature error (user-confirmed
build-green, 2026-12-20):** `HighBandKernelQuadraturePairBudget.lean`
uses the balanced common-window count, `Y/H <= N^(3/10)`, the divisor
function `N^(1/20)` envelope, and logarithmic absorption to prove
`J*|P_common|*(Y/H) <= N` for sufficiently large balanced inputs.
Combining this with the source-defined node count
`M=ceil(64*(log N)^2)` gives the complete dyadic interior
discretization error `<=1/N`. The final theorem takes the maximum of the
pair-budget threshold and the trapezoid numerical threshold, so neither is
silently assumed.

**Certified fixed-point primitive building blocks (user-confirmed
build-green through source HEAD `41301721`, 2026-12-20):**
`FixedPointRealExp.lean` provides the real exponential on nonpositive
dyadic arguments using rounded Horner evaluation and repeated squaring;
`FixedPointBump.lean` reduces an interior dyadic bump value to one rounded
integer division and this real-exponential evaluator, with an explicit
error budget. `HighBandKernelFixedPointSamples.lean` combines this with
the fixed-point arithmetic layer to certify normalized dyadic `eta`
samples, fixed-point phase and real-exponential wrappers, and transfer
entrywise errors through the normalized finite mean without an extra
sample-count factor.

The same module records the exact primitive
`P(x)=∫[-1,x] eta(u) du`, proves
`highThetaBand(v)=P(6v-5)-P(3v-5)`, and transfers a uniform primitive
error `eps` to the complete weighted cutoff
`highThetaBand(v)*v^(-2)` with error at most `9*eps/2` on the active
support.

**Source-added composition layer (after the last user-confirmed green source
baseline `41301721`; build status not yet reconfirmed):**
`highBandKernelFixedPointTrapezoid_total_error_of_primitive` now composes
the abstract primitive certificate with nodewise fixed-point weight and
phase certificates and the normalized finite-mean error theorem. Its
conclusion is the analytic alias tail plus the explicit numerical sample
error. Follow-up commits `ec38fca9` and `4eeaf71c` repair the weight
cast/import and expose the required dyadic precision hypothesis. This is a
useful end-to-end *conditional* theorem, but `primitiveApprox`, the
nodewise weight approximations, and the phase approximations are still
inputs; these commits should be kept marked build-pending until a newer
full build is reported.

**Next high-mode implementation checkpoint:** construct the actual uniform,
algorithmically evaluable approximation to `P(x)), including endpoint
clamping, and construct the fixed-point reciprocal of `bumpMass` rather
than treating the `massInv` certificate as an oracle. The proposed
period-2 Fourier/DFT implementation, with coefficient decay inherited from
`Fs_norm_le_exp`, is specified in
`notes/3-10_high_band_primitive_evaluator.md`. Its proof obligations are
Fourier truncation, dyadic DFT aliasing, the unnormalized bump-mass
quadrature and reciprocal, fixed-point sample/phase/reciprocal-`π` errors,
endpoint rounding, and the final uniform primitive error. Then instantiate
the source-added composition theorem, combine it with the already-green
kernel sample mean and pair-set multiplier, and make the uniform kernel
approximation error at most `N^(-2)` so the aggregate remains at most
`1/N`. Finally prove the polylogarithmic bit-operation cost for
coefficient construction and per-node primitive evaluation. The analytic
kernel trapezoid/alias theorem and pair budget are closed; do not reopen
them.

The aggregate signed tail bound `<=1/N` and repeated-factorization
machine-to-window theorem are already build-green. The only factoring
hypothesis remains the external one-call `Nat.minFac` subexponential
machine bound; it is explicitly conditional and AI-generated/not
human-audited.

---

## Live single-table checkpoint (2026-12-19; user-build-green)

The user has confirmed a green build through
`HighBandBinaryQuotientTM2Halting.lean`, imported from
`FrequencyLocalized.lean`. The fixed combined TM2 now has a complete
configuration-level execution/termination proof from its real public input.

The green machine path includes:

- the external single-call `Nat.minFac` TM2 contract and its exact halted
  configuration;
- finite stack/label/state composition, the compiled quotient syntax tree,
  source execution simulation, and the base-preserving quotient trace;
- minFac input copy/restore, dividend preparation, actual minFac execution
  over the live wrapper stacks, factor-save, divisor alignment, width
  restoration, and divisor transfer;
- exact arithmetic dispatch into quotient-one, even-restart, and odd-restart
  branches;
- full reset of all sixteen quotient stacks and every original minFac stack
  at either nonterminal port;
- exact next-input and persistent-cofactor words, followed by the
  next-input reload trace to dividend preparation;
- strong-induction termination from every clean restart port, and therefore
  from the actual public finite-machine `initList` state for every positive
  input.

The central theorem is
`HighBandBinaryQuotientTM2Halting.highBandMinFacQuotient_halts`: for every
`n > 0`, the single fixed combined program reaches a configuration with
`final.l = none`. The nonterminal induction is on the pending cofactor
`q`; each nonterminal factor round changes it to
`q / Nat.minFac q < q`.

The restart-state theorem does more than show that control returns to a
restart label. It proves that all 16 quotient stacks and all original minFac
stacks are empty, that the next-input buffer contains the next quotient in
the controller's load order, and that the persistent cofactor contains the
same quotient in canonical LSB-first `encodeNat` form. The true/true
controller phase can therefore reconstruct the next actual minFac input.

## Accumulator correctness (user-confirmed green)

`HighBandBinaryQuotientTM2AccumulatorCorrectness.lean` defines a concrete
parser for the actual nested-Option stack alphabet. It scans outer `none`
delimiters, recovers each payload bit through `M.machine.outputAlphabet`,
reverses the MSB-first chunk, and evaluates the resulting LSB-first binary
word.

Parsing `quotientFactorAccumulatorEncoding M factors` recovers exactly
`factors`. The halted accumulator decodes to
`quotientMinFacFactorSequence n`: for (n=1), this is `[1]` (the machine
records its terminal minFac output); for (n>1), this is
`(Nat.primeFactorsList n).reverse`, matching newest-factor-first stack
order. The product theorem gives
`(quotientMinFacFactorSequence n).prod = n`. The packaged end-to-end
result is `highBandMinFacQuotient_halts_with_decoded_factors`. The user has
confirmed the full repository build green through the parser fixes in commit
`3240131`.

## Exact compiled quotient time (user-confirmed green)

`HighBandBinaryQuotientTM2CompileTime.lean` upgrades the untimed quotient
compiler simulation to an exact `StateTransition.EvalsTo` witness. The
new `compiledCost` counts every actual TM2 transition, including the
compiler's extra finite-control jump for each source `seq` and the
transition for a source `skip`. The user has confirmed this exact timed
source-to-TM2 theorem green.

## Timed wrapper lift and numerical quotient bound (user-confirmed green)

`HighBandBinaryQuotientTM2CompileTimeLift.lean` lifts the exact timed trace
into the combined minFac/quotient table over an arbitrary live wrapper stack
family. The transition count is unchanged, while the persistent cofactor,
factor accumulator, and embedded minFac stacks are preserved.

`HighBandBinaryQuotientTM2CompileTimeBound.lean` and
`HighBandBinaryQuotientTM2CompileTimeCost.lean` establish the generic
majorant
`compiledCost(p,S) ≤ syntaxSize(p) * (Prog.cost(p,S) + 1)`.
For the fixed quotient syntax tree, this gives
`C_syntax * (n * (14*w + 21) + 7*w + 8)`, with
`C_syntax = syntaxSize(binaryQuotientProgram)`. The Cost module packages
the bound as an actual timed subroutine over the live combined-machine stack
family. The user has confirmed the full repository build green with these timed declarations and their aggregator imports.

## Controller-loop transition counts (user-confirmed green)

`HighBandBinaryQuotientTM2ControllerTime.lean` applies the generic
`bits.length + 1` timed-loop lemma to factor capture, dividend preparation,
factor-to-divisor transfer, quotient-output streaming, cofactor restoration,
and generic quotient-stack cleanup. The cleanup result is parameterized by
the selected stack and statement table, so the same theorem covers all
ordinary and terminal cleanup phases.

The same module counts two additional setup loops:
- divisor alignment takes exactly `w + 1` transitions for `w` width
  markers, including the final empty-width test;
- width restoration takes exactly `w + 1` transitions for its `w`
  stashed markers, including the final handoff to divisor transfer.

These declarations and the aggregator import were added after the latest
user-confirmed green build and remain build-pending.

**Remaining single-table complexity obligation:** count public-input
copy/restore and initial/restart input loading, then compose the actual
per-round minFac time, factor-save/setup, quotient execution, streaming,
cofactor restoration, cleanup, and restart costs over the complete repeated
factorization trace. The final step is a single public-input
`TM2OutputsInTime` witness.

The external single-call `Nat.minFac` theorem remains a conditional input:
machine-checked, AI-generated, and not human-audited. The end-to-end analytic
blockers (actual Hiary evaluator, cubic precomputation cost, certified
arithmetic-to-bit complexity, final regime assembly, and axiom audit) remain
open.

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

## Explicit local single-call machine interface (2026-12-16)

HighBandMachineContract.lean now defines HighBandMinFacMachine as a structure
containing a Turing.TM2ComputableInTime encodeNat encodeNat Nat.minFac object
plus the external project's all-stack finite-alphabet condition
∀ k, Finite (M.tm.Γ k). The correctness field is inherited from
TM2ComputableInTime.outputsFun: for each natural input, the machine reaches
the exact halted output configuration for the encoded value of Nat.minFac.

The module proves that the machine's time on encodeNat m is its time at
Nat.size m, then derives the pointwise C_epsilon * m^epsilon envelope and
re-instantiates the existing high-band arithmetic work theorem directly
from this concrete machine object.

The follow-up addition exposes the exact terminal configuration prescribed by
`TM2ComputableInTime.outputsFun`: the local control label is `none`, the finite
internal state is reset to `tm.initialState`, the designated output stack holds
exactly `encodeNat (Nat.minFac m)`, and every other stack is empty. This is the
clean restart boundary for a wrapper. If the output stack also serves as the
next input stack (the external SProg compiler uses that convention), the
wrapper still has to save/copy the factor before clearing and reloading that
stack. The new terminal-state lemmas are in `HighBandMachineContract.lean`.

This is only a local contract matching the external theorem's machine type. It
does not import or re-prove the external subexponential theorem, and it does not
compose repeated calls. The user confirmed the machine-contract module builds
as part of the green checkpoint at `71be68b`.

## Certified restarted-call trace (2026-12-16)

HighBandRestartTrace.lean now makes repeated use of the fixed single-call
TM2 machine an explicit Lean object.

HighBandMinFacRestartTrace M n is indexed by the current positive cofactor.
Its terminal constructor is at cofactor 1. Its step constructor at n > 1
stores the actual witness

\[
\texttt{TM2OutputsInTime}\bigl(M.tm,\operatorname{encodeNat}(n),
  \operatorname{encodeNat}(\minFac(n)), M.time(|\operatorname{encodeNat}(n)|)\bigr)
\]

(with the input/output alphabet equivalences inserted exactly as in
M.machine.outputsFun), and its tail is indexed by n/minFac(n). Thus each
recorded call really starts from initList and reaches the specified haltList;
it is not merely a natural-number cost proxy.

The file proves:
- every positive input admits such a restarted trace;
- its factor list is exactly highBandRepeatedMinFacOutput n, i.e.
  Nat.primeFactorsList n;
- every emitted factor is prime and the product of the emitted factors is n;
 - the sum elapsed of the actual EvalsToInTime.steps values is at most
  C_F n^epsilon * calls;
- using the existing divisor-cardinality bound on primeFactorsList.length,
  for any epsilon, delta > 0 there is C such that
  \[
  \mathrm{elapsed}\le C\,n^\epsilon n^\delta.
  \]
  The corollary highBand_restart_trace_elapsed_rpow chooses
  epsilon = delta = eta/2 and proves the clean statement elapsed ≤ C_eta n^eta
  for every eta > 0. In the follow-on source commit `8e6e4a`,
  `calls_le_nat_log_two` uses the prime-factor product to prove
  `calls ≤ Nat.log 2 n`, and `calls_lt_input_size` upgrades this to
  `calls < Nat.size n`. The user confirmed these call-count lemmas in the
  green build through `180514c`.
- The existing `encodedFactorStorageCells_le_size_mul_size_add_one` theorem charges
  each binary factor encoding plus one delimiter and gives the quadratic bound
  `Nat.size n * (Nat.size n + 1) ≤ 2 * Nat.size n ^ 2`. The user confirmed
  this theorem in the green build through `bf4822f`.
- New source commit `fc96c14` adds
  `encodedFactorStorageCells_le_three_mul_size`. Its sharper linear bound uses
  `2^(sum floor(log₂ p)) ≤ ∏p = n`, so the sum of factor bit-lengths is at
  most `Nat.log 2 n + calls`; adding delimiters costs at most another
  `Nat.log 2 n`. Thus the complete buffer is at most `3 * Nat.size n`.
  This new theorem awaits local build validation.

This is a useful machine-level milestone: it certifies every individual
minimum-factor invocation and the total cost of the restarted protocol, with
the exact output and quotient chain fixed. But it remains a sequence of
separately initialized TM2 executions. It is not a single compiled TM2
program. The outstanding implementation task is still to compile the restart,
save/transfer, quotient update, and loop control into one fixed finite TM2
machine and prove its combined transition trace and overhead bound.

The module is imported by FrequencyLocalized.lean. The user has now confirmed
the full build through `bf4822f`, including the trace existence, product and
prime-factor correctness, elapsed-time envelope, call count, and quadratic
output-buffer bound. The only new source addition after that green checkpoint
is the linear output-buffer strengthening in `fc96c14`.


## Implemented table-lift layer (2026-12-16)

`DirichletDivisor.FrequencyLocalized.HighBandMinFacLift` now contains:
- `HighBandLiftStackIndex`, `highBandLiftAlphabet`, `HighBandLiftLabel`, and `HighBandLiftState`: the finite disjoint-sum stack, alphabet, label, and internal-state types;
- `highBandLiftStmt`: a recursive translation of every original TM2 statement. Original `halt` becomes a `goto` to a wrapper continuation label;
- `highBandLiftProgram`: original labels run the translated minFac statement, while right-summand labels run a fixed wrapper program;
- `highBandLiftFinTM2`: a bundled finite TM2 machine with wrapper-owned input/output stacks;
- `highBandLift_finiteAlphabets`: preservation of finite alphabets when wrapper stack alphabets are finite;
- `highBandLiftStacks` and `highBandLiftCfg`: the embedding of original stack/configuration data;
- `highBandLiftStmt_stepAux`: the proposed exact one-statement correspondence between the old subroutine transition and the lifted transition.

This is an important structural reduction: one fixed table can host a reusable copy of the minFac control table, and every halt transfers to the continuation. It is not yet a complete wrapper. The next proof step is to validate/fix `highBandLiftStmt_stepAux`, then lift an entire `EvalsToInTime` run to the continuation with the original step count plus the single halt-redirection step. After that, implement wrapper statements for binary input transfer, factor preservation, quotient update, output append, terminal test, and restart. Finally prove the global loop invariant and total time bound.

**Build status:** the user-confirmed green base is `23fa241`; all source commits adding `HighBandMinFacLift.lean` and its umbrella import are after that checkpoint. Do not treat these new declarations as build-validated until the user runs the project build.

## TM2 composition audit (2026-12-16)

A search of Mathlib’s separate `Wanted/Computability/TuringMachine/Computable.lean`
also surfaces a `proof_wanted TM2ComputableInPolyTime.comp`; its docstring
describes exactly the sequential composition operation needed in principle:
run one TM2 program, transfer its output to the next program’s input, then
run the second. This is a wanted theorem, not an available result, and does
not provide the repeated-loop wrapper. It reinforces that we need to supply
our own machine-level composition proof rather than expect a ready-made
core combinator.

The repository pins Mathlib 4.37.0-rc1. In that Mathlib version, FinTM2 carries:
- a finite stack-index type K;
- a finite label/state type Λ;
- a finite internal-state type σ;
- a finite input-stack alphabet (the external FactoringMachine.FiniteAlphabets condition strengthens this to every stack alphabet).

Thus the external theorem is not using an unbounded arithmetic register in one TM step. TM2 instructions are push, peek, pop, load, branch, goto, and halt; all control and internal state are finite.

I inspected Mathlib.Computability.TuringMachine.Computable and Mathlib.Computability.TuringMachine.StackTuringMachine. The core definitions provide finite TM2 machines, execution relations, and a TM2-to-TM1 emulator (namespace TM2to1). I did not find a generic TM2ComputableInTime sequential-composition theorem in those core files. The emulator is a simulation of one TM2 program; it is not by itself a repeated-subroutine composition theorem with the required time bound. This is a scoped audit, not a claim that no such lemma exists anywhere in Mathlib.

A plausible construction is a new finite TM2 program whose control states are the disjoint sum of the wrapper phases and the minFac machine's labels, and whose stacks include the minFac machine's stack family plus finite wrapper stacks for the current cofactor and accumulated output. The wrapper must:
1. move the current cofactor's binary word onto the minFac input stack and restore the machine's initial state;
2. run the fixed minFac program until it halts;
3. read the binary factor output, update the cofactor by binary division, and append the factor;
4. repeat until the cofactor is one, then emit the required output.

This design still needs an explicit TM2 transition construction, invariants relating the combined configuration to the wrapper/minFac phases, and a time theorem charging reset, transfer, binary quotient update, and control overhead. The high-band operation ledger already models arithmetic output/quotient charges, but those are not yet translated into TM2 steps.
**Concrete control-table construction to try next.** Use the disjoint-sum stack index `Sum K WrapperStack`, label type `Sum Λ WrapperLabel`, and internal-state type `Sum σ WrapperState`. Inject each original stack alphabet unchanged on the `Sum.inl` side and use `Bool` on the finite wrapper stacks. Define a recursive statement lift on `TM2.Stmt`: preserve `push`/`peek`/`pop`/`load`/`branch`, map original `goto` targets through `Sum.inl`, and replace every original `halt` leaf by a `goto` to the wrapper continuation label. The wrapper continuation can then save the returned factor while the original machine’s halt contract guarantees all other original stacks are empty and its internal state is the initial state. After the cofactor update, the wrapper seeds the original input stack, loads `Sum.inl initialState`, and jumps to `Sum.inl main`. This is a fixed finite transition table: it does not instantiate a new machine at runtime. The remaining proof obligations are (i) the lifted-statement execution correspondence, including the one-step halt-to-continuation overhead; (ii) finite wrapper statements for output append, quotient computation, and the terminal test; and (iii) a global invariant and additive time bound over all calls.

The design makes the TM2 call boundary more concrete, but it is only a construction plan until the lifted statement and wrapper program are actually defined and proved.

## Claude branch audit (2026-12-16)

The five outstanding branch refs were compared with current main:
- claude/fix-repeated-minfac-order: its declaration reordering and Nat.support_factorization rename are already present in the current HighBandWindowCost.lean, so the patch is incorporated.
- claude/low-mid-contract-on-main and claude/low-mid-evaluator-contract: OracleContract.lean is byte-for-byte identical to main. Their import/note changes are superseded by the later main versions.
- claude/three-ten-lean: an old start-of-route snapshot. The Costs, Exponents, and LowSide compatibility modules now re-export their FrequencyLocalized counterparts; Conditional, Cone, SmoothDefect, and the README have evolved on main. Do not replace the current main files with this older snapshot.
- claude/wp2-tail-corners: the terminal-only wrapper and T3 arithmetic source files already exist on main in newer versions (WeightedTailTerminal.lean and WeightedTailTopLeftArith.lean); WeightedTailCorners.lean is also newer on main.

No merge commit was necessary: each branch's useful changes are already present or superseded. The branch refs were left intact; no stale branch history was merged over main.

## Lifted finite-machine restart trace (2026-12-16)

After the one-call lift passed the user's local build, `HighBandLiftedRestartTrace.lean`
was added. Its step constructor records an actual `TM2OutputsInTime` witness
for `highBandMinFacLiftOneCallFinTM2 M`, with the explicit lifted input stack,
lifted output stack, and the original minFac time plus the single wrapper
return transition. The same finite TM2 object is used at every trace node.

The module transfers the canonical factor-list and call-count identities to
this lifted trace, proves actual elapsed transitions are bounded by the sum
of the lifted one-call time guarantees, and derives an (O(n^\eta)) bound
for every `eta > 0` under the same single-call subexponential hypothesis.
This closes the *restart-trace-on-the-lifted-machine* layer, subject to local
build validation of the new module.

It still records separate invocations. It does **not** prove that a single
configuration of one running TM2 transitions through the whole sequence.
The next genuine machine obligation is to implement the wrapper's state
transfer: preserve the current cofactor, collect the output factor, compute
the quotient in binary, reset the minFac input/output stacks, and jump back
to the embedded minFac main label. The quotient and buffer arithmetic
charges already exist in the high-band cost ledger; the missing link is
their realization as finite TM2 statements with a global configuration
invariant.

## Fixed restart controller and factor accumulator (2026-12-16)

After the user confirmed the one-call finite lift and the lifted restart trace
were build-green, `HighBandMinFacRestartController.lean` was added. It
defines one finite TM2 table on the disjoint-sum stack/label/state space,
with two wrapper labels:

- The factor-save label pops the minFac output stack and pushes each popped
  symbol, wrapped once more, onto a dedicated accumulator stack. When the
  output stack is empty it pushes a `none` delimiter and switches labels.
  Each saved segment is the reverse of the minFac output word, exactly as
  dictated by the stack-head convention; no output symbol is discarded.
- The input-load label pops a precomputed next-cofactor buffer and pushes each
  symbol onto the embedded minFac input stack. The buffer must therefore hold
  the desired binary input word in reverse order. Once the buffer is empty,
  the controller resets the original internal state and jumps to the original
  minFac main label.

The controller is written as a fixed program, not as a runtime-generated
sequence of instructions. Its outer FinTM2 uses the embedded minFac input
stack and the factor accumulator as its designated output stack. The
construction allows the original minFac machine to have either distinct or
coincident input/output stack indices: the returned output is drained before
the next cofactor is loaded.

The module contains one-step transition equations for a saved output symbol,
the output delimiter/phase switch, one loaded input symbol, and the final
jump back to the minFac main label. It is imported by
`FrequencyLocalized.lean` and awaits local build validation.

**Still open:** this controller assumes the next-cofactor buffer is already
filled. There is not yet a binary quotient-output program that computes
`n / Nat.minFac n` and writes its encoding in reverse order to that buffer.
Because the external minFac machine may have (k_0=k_1), its input can be
overwritten by its output; the original cofactor must therefore be copied to
persistent wrapper storage before the first minFac call, and the quotient
routine must read that preserved copy. Neither the initial cofactor-copy
phase nor the binary quotient-output routine is constructed yet. The
(1)-terminal test, a full configuration invariant linking the factor
accumulator to `primeFactorsList`, and the single-run time theorem are also
still required. The current transition lemmas establish the fixed control
table and its local stack actions only.

## Restoring-division quotient-bit invariant (2026-12-17)

New module `HighBandBinaryQuotientSpec.lean` defines the exact arithmetic
specification for the next wrapper subroutine. Its single-digit state is
[
x=2r+b,qquad q_b=[d\le x],qquad r'=x\bmod d.
]
For (d>0) and (r<d), the digit theorem proves
[
2r+b=dq_b+r',qquad 0\le r'<d,
]
and the stream theorem proves that processing an MSB-first input word
produces an equally long MSB-first quotient word and a final remainder (R)
with
[
\operatorname{value}(N)=d\operatorname{value}(Q)+R,qquad 0\le R<d.
]
Thus the Boolean decision already computed by the subtract/borrow pass is
exactly the quotient bit. If the final remainder is zero, the quotient word
satisfies the exact product identity. This is the arithmetic invariant the
TM2 routine must realize.

The module is imported by `FrequencyLocalized.lean` and awaits local build
validation. It is a pure specification/proof, not yet a TM2 program. The
follow-on lemmas identify the final remainder with the ordinary (n\bmod d);
when (d\mid n), the quotient-bit value is exactly (n/d). The
`highBandStripAux_encodeNat` theorem proves that discarding the high-order
padding zeroes while reversing the MSB-first stream yields Mathlib's exact
canonical `encodeNat` word. Consequently,
`highBandBinaryDivStream_encodeNat_of_dvd` is the full arithmetic
input/output contract for the intended routine. Still required is the
compiled fixed-table implementation: adapt the subtract/borrow stack routine
to emit each decision bit, run the proven trim/reversal pass, preserve the
factor accumulator, and replace the persistent cofactor with the produced
quotient before restarting minFac.
 
## Persistent-cofactor setup (2026-12-17)

New module `HighBandMinFacPersistentRestart.lean` adds a fixed controller
with four wrapper phases and four auxiliary stacks. Before the first minFac
call, the copy phase drains the external input stack onto scratch. The restore
phase drains scratch while pushing each symbol both back to the embedded
minFac input stack and onto a dedicated persistent-cofactor stack. The two
passes therefore restore the exact input word while creating an independent
copy of the original dividend.

The remaining two phases carry forward the already established factor-save
and buffered-next-input-load actions. In particular, the original input/output
stack coincidence (k_0=k_1) no longer destroys the dividend needed by
quotient computation: the persistent copy is on a wrapper-owned stack that
the minFac subroutine does not touch.

The source includes one-step configuration equations for each of the four
phases and a list-level reverse/reverse identity. The user has confirmed the
module green in the full repository build. It does not yet implement the
quotient-output routine; that routine must read the persistent dividend and
the current factor, write the quotient encoding in reverse order to the
next-input buffer, and preserve the factor accumulator. The terminal test and
global invariant are also still open.

## Source-level composition lead (2026-12-16)

A second route is visible in the external repository's lower-level compiler, and is
worth pursuing before writing a direct TM2 wrapper from scratch.

The external source language Cmd in FactoringAux/Copied/PlibCore.lean
already has:
- `.call (M : Program) a`, which runs a compiled Program on array `a` and charges
  the Program's own step count plus one source step;
- sequential composition and a bounded `.loop` with explicit invariant and cost
  semantics;
- unbounded scalar registers and arrays, with proved source semantics and cost.

The companion expression language in `FactoringAux/Ex.lean` includes `.div` and
`.mod`; its `Ex.comp` compiler has semantic and cost theorems. Division is charged
linearly in the left operand's unary value (`7 * eval e + 16` in the local
source-cost model), so this is not by itself a bit-cost implementation on
binary arrays.

The external factoring driver drvC is itself a source Cmd; drvC_spec proves
that it computes Nat.minFac and bounds its source cost. timeComp_wrapFn compiles
a source command once to Program, with a quadratic overhead in input length and
source cost, and Sim.factoringInTime_of_timeComp then compiles/simulates that
Program through SProg into FinTM2. The helper PlibFn.compCmd demonstrates
how already-compiled Programs are called from a source command, and proves
the resulting source semantics and cost.

This suggests a repeated-call construction at the Cmd layer: retain the original
cofactor in one array, pass a copy to the fixed minFac Program, save its output
factor, update the cofactor with a binary-division routine, append the factor, and
loop until the cofactor is one; only then compile the complete wrapper once. The
outer compiler and simulator each impose a fixed polynomial overhead, which is
compatible in principle with a subexponential time envelope after choosing the
input exponent sufficiently small.

There are three concrete blockers before this becomes a local proof:
1. The public external theorem returns the final `TM2ComputableInTime` object,
   not the intermediate `Program` together with its `TimeComp` proof. The
   external construction would need to expose that program witness, or the
   relevant source/compiler layer would need to be ported.
2. Although `Ex.div` exists, its source cost is proportional to the unary value
   of its dividend. The wrapper needs a verified *binary* quotient-update
   routine, with a cost bound polynomial in the encoded bit length.
3. The wrapper needs verified bit-array copy/append routines, plus an invariant
   connecting those arrays to the current natural-number cofactor and the
   accumulated factor list. The arithmetic ledger gives intended costs, but is
   not itself a source program.

The direct TM2 terminal-state lemmas in HighBandMachineContract.lean are
complementary: they make the one-call stack-reset boundary explicit, while the
Cmd route would avoid repeatedly interpreting a hand-built finite-state
subroutine. Neither route currently proves complete factorization.

## Binary-quotient routine lead (2026-12-16)

The external factoring repository also contains a verified *bit-serial remainder*
routine in `FactoringAux/Trial/Prog.lean` and `FactoringAux/Trial/Div.lean`.
This is part of its slower trial-division machine, not its subexponential
`Nat.minFac` machine, so it cannot be used as the factor finder. It is still
useful as a design/proof template for the missing cofactor update:

- `divstep_spec` proves one bit step
  `R := (2*R+b) % d` in at most `14*w+8` SProg steps.
- `nrLoop` composes those updates over the input bits.
- `modD_spec` proves the complete remainder routine costs at most
  `14*w^2 + 20*w + 6`, while restoring the dividend bit stack.

The crucial observation is that the division step already branches on the
borrow bit after subtracting `d` from `2*R+b`. That branch determines the
corresponding quotient bit: no borrow means quotient bit one, borrow means
zero. A quotient-producing variant can preserve that bit on a dedicated stack
instead of discarding the branch result, while retaining the same quadratic
bit-time shape. The output bits are naturally accumulated least-significant
bit first because each new quotient bit is pushed on top while the dividend is
read most-significant bit first.

This is not yet a proved quotient routine, nor is the external SProg library
imported locally. The next concrete arithmetic subgoal is to formalize this
quotient-output variant and prove both:
`val(quotientBits) = N / d` when `d > 0`, and a quadratic bound in the common
width `w`. The local arithmetic ledger already has the intended quotient
bit-cost charge; this would connect that charge to a real stack program.

## Quotient-emitting stack source program (2026-12-17)

`HighBandBinaryQuotientProgram.lean` now defines the next executable
source layer in a small structured stack language over 16 Boolean stacks. It
adapts the upstream bit-serial subtract/borrow routine, but changes the final
borrow branch so that every restoring-division digit also pushes its quotient
bit:

- borrow (`2R+b<d`) pushes zero;
- no borrow (`2R+b≥d`) pushes one.

The dividend is read MSB-first. Each emitted bit is pushed onto `sQ`, so the
stack contains the reversed quotient stream (LSB-first). The second pass moves
that stream to `sQMSB`, scans MSB-first, drops leading zeroes, and pushes the
remaining bits onto `sOUT`. Thus the intended output orientation matches
Mathlib's canonical `encodeNat`. The source program preserves its input
dividend stack and restores the divisor stack; its final remainder is on
`sR`. The setup contract supplies a common width, an MSB-first padded dividend,
and an equally wide LSB-first divisor.

The user confirmed the carry-corrected source program through commit
`d431afc`. The subsequent `HighBandBinaryQuotientPass.lean` module (commit
`a42db6c`) formalizes the LSB-first fixed-width representation and recursive
subtract pass. It proves the exact shifted-input identity, the
difference-plus-borrow identity, and `highBandBinaryPassSpec_step`: under
`r<d≤2^(w-1)`, the shifted-out bit is false, the borrow branch leaves
`2r+b), and the no-borrow branch leaves `2r+b-d`. Consequently
`finishDiv` only clears its temporary and preserves the borrow stack under
the actual width invariant. This new pass-spec module is awaiting local build
validation.

The next semantic layer is still open: prove that the concrete `Prog.exec`
loop implements `highBandBinaryPassSpec`, then prove a whole digit and stream
against `HighBandBinaryQuotientSpec`. The new `HighBandBinaryQuotientExec.lean` defines the borrow-flag stack
and attempts to prove the exact six-stack update equation for one execution
of `bodyDiv`; it is imported by `FrequencyLocalized.lean` and awaits local
build validation. Once this base step is green, recurse over the remainder
word to prove that the actual `loop` realizes `highBandBinaryPassSpec`.
The quadratic source-cost theorem and finite-TM2 compilation also remain
open.
The source adapts code from the Apache-2.0 upstream repository; its license is
included at `licenses/Apache-2.0-SubexponentialDeterministicFactoring.txt`.

## What this still does not prove

The bridge bounds one invocation of the external minimum-factor machine on one cofactor. It does **not** construct a TM that repeatedly:
- runs the fixed Nat.minFac machine on the current cofactor;
- records the factor and updates the cofactor by exact division;
- terminates and emits the complete prime-factor list and divisor outputs;
- applies the band filters.

The arithmetic costs of these wrapper operations are already modeled in the high-band ledger. What remains is a TM2-level construction and a time-composition theorem charging re-encoding, stack reset/head motion, loop control, and the repeated invocations. Do not describe full factorization as formalized until that construction is proved.

## Next checkpoint

First run `git pull && lake build` to validate commit `583e028`'s
high-carry correction. Once green, prove the source stack primitives
(`move`, `copy`, and the bit-subtraction loop) against explicit list
invariants, then prove the digit and stream semantics against
`HighBandBinaryQuotientSpec`, including the final remainder, zero high
difference bit, and canonical quotient stack. Establish the quadratic source
cost in the common width. Next compile the fixed source program to a finite
TM2 and embed its table in the persistent minFac controller; after quotient
transfer, add the cofactor-one terminal branch and prove the global
factor-accumulator invariant. The one-call lift, lifted restart trace, and
persistent controller proofs are already build-green; do not re-prove them.

## Execution-layer refresh (2026-12-16)

The user has confirmed the local build is green through commit `8e06b0e`.
In `HighBandBinaryQuotientExec.lean`, the exact `bodyDiv` execution
equation, the recursive pass-loop theorem, and the `move`/ `clear`
stack semantics are therefore build-validated.

Commit `8b0c4f1` adds the borrow-controlled final selector theorem. It
states that the program moves the shifted-input word to the remainder
stack on borrow, or the subtracted difference word when there is no
borrow; it clears the unused candidate and pushes the quotient bit.
This addition awaits the next local build.

Next: compose the selector with the pass loop, the high-carry
`finishDiv` phase, and divisor restoration to prove the complete
`divstepWithQuotient` semantics. The arithmetic target is remainder
((2r+b)\bmod d) and quotient bit ([d\le 2r+b]), under
(0<d\le2^{w-1}) and (r<d). Then prove the MSB-first stream,
canonical `encodeNat` output, quadratic source cost, and finite-TM2
compilation. The minFac restart controller remains a separate
composition layer; do not call repeated factorization a single TM2 until
that composition is proved.



## Current quotient source and cost checkpoint (2026-12-16)

The user confirmed the full build green through commit `ecb35e6`, which
validates the stream source-cost theorem
\[
\operatorname{cost}(\text{stream loop})\le n(14w+12)+1.
\]
The validated semantic chain now includes the pass loop, complete quotient
digit, MSB-first stream, full long-division phase (including dividend
restoration), and composition with the quotient trimming/reversal pass.
Under the divisibility hypothesis, the final stack is exactly Mathlib's
canonical `encodeNat (n/d)`.

The next source-cost module, `HighBandBinaryQuotientLongDivisionCost.lean`,
was added in commit `1c8a27d`; the aggregator and module inventory were
updated in commits `3f2f3fb` and `21d2150`. It aims to prove
\[
\operatorname{cost}(\text{binaryLongDivision})
 \le n(14w+14)+7w+5.
\]
It is not yet locally build-validated. The bound accounts for copying the
width markers through scratch, initializing the width-`w` zero remainder,
processing all dividend bits, and restoring the dividend.

After this validates, prove a source-cost bound for `stripQuotient` and
combine it with the long-division theorem for the complete
`binaryQuotientProgram`. Only then is the source-level quotient routine
ready to be inserted into the persistent restart controller. The actual
fixed-TM2 compilation, cofactor-one terminal test, global factor-accumulator
invariant, and single-run time theorem remain open. Do not confuse the
source-level `Prog.cost` ledger with TM2 transition time.

## Combined fixed-table integration (2026-12-17)
The user confirmed a green local build through `e1c0b84`, which closes
`liftQuotientStmt_stepAux`: each quotient source statement constructor is
simulated by one lifted TM2 `stepAux` transition on the disjoint sixteen-stack
region.

The new `HighBandBinaryQuotientTM2ControllerLift.lean` embeds the
persistent four-phase minFac controller into the same stack alphabet,
label type, and finite internal-state type as the quotient routine. The
combined statement table dispatches among the original minFac labels,
controller phases, and quotient syntax-tree labels. The two continuation
ports are deliberately distinct:
- minFac halt returns to factor-save, `(true,false)`;
- quotient halt returns to next-input-load, `(true,true)`.

The latest commits also add a `FinTM2` package for this combined table,
prove its stack alphabets finite from the existing machine/layout contracts,
designate the embedded minFac input as its public input stack and the
persistent factor accumulator as its output stack, and define the embedding
of an existing persistent-controller configuration into the enlarged
configuration space. These latest additions are **not yet user-build-validated**.

The quotient table is present but remains uncalled. The concrete next step
is a finite setup/transfer routine: reverse the persistent dividend into
MSB-first `sNR` while writing `sW`; extract the latest factor delimited on
the factor accumulator into LSB-first width-padded `sD`, preserving the
accumulator by temporarily using the otherwise-empty embedded minFac output
stack; restore `sW`; launch the quotient root; and transfer `sOUT` into
the next-input buffer in reverse order for the existing loader. Then prove
the cofactor-one branch, global factor-list invariant, and the single-run
time theorem. The arithmetic ledger already charges quotient updates, but
that charge is not a substitute for the TM2 transition proof.

## Quotient dividend/width preparation statement (2026-12-17)
The combined wrapper label now includes one extra finite setup state.
`persistentControllerTargetLabel` intercepts controller gotos to the
minFac main label from the initial restore and next-input-load phases and
sends them to `quotientPrepareDividendLabel`.

The new `quotientPrepareDividendStmt` consumes the persistent cofactor
stack. For every stored `some x`, it maps `x) back through the input
alphabet equivalence, pushes the resulting Bool onto quotient stack `sNR`,
and pushes `true) onto `sW`. The source cofactor is LSB-first, so the
stack pushes produce the required MSB-first dividend word. When the cofactor
stack is empty, the statement adds a leading zero bit and one corresponding
width marker, then explicitly reloads `M.machine.tm.initialState` before
jumping to the embedded minFac main label. The extra zero is intended to
ensure a width `w = |encodeNat(cofactor)|+1), hence every factor is
strictly below `2^(w-1)).

The latest additions are awaiting local build validation. No one-step
simulation theorem or whole-loop cost theorem has been added for this setup
phase yet. It consumes the persistent cofactor, so the upcoming quotient
return routine must recreate that stack from the quotient output, while also
filling the reversed next-input buffer. The quotient routine is still not
entered by the factor-save path; divisor `sD` preparation and quotient
dispatch remain the next controller work.



## Combined quotient/restart table: current green checkpoint (2026-12-17)

The user confirmed the full repository build green through commit
`52df7c4`. The current table is in
`HighBandBinaryQuotientTM2ControllerLift.lean`; the underlying wrapper label
type is
`Sum (Bool × Bool) (Sum (Fin 19) (ProgNode binaryQuotientProgram))`.

The current finite control flow is:

- **minFac return / factor capture.** The minFac output stack is popped
  LSB-first. Each embedded output symbol is converted through
  `M.machine.outputAlphabet`, appended to the delimited factor accumulator,
  copied as a Boolean into `sQ`, and counted on `sCNT`.
- **Dividend and divisor setup.** The persistent cofactor is streamed into
  MSB-first `sNR`,  with one width marker per bit and an additional leading
  zero/marker. The captured factor is aligned to that width: excess high
  positions become zero padding on `sD`,  width markers are stashed/restored
  through `sNT`,  and the factor is transferred to `sD` in LSB-first order.
- **Quotient call.** The setup enters the `binaryQuotientProgram` syntax
  root through the existing TM2 statement-lift simulation. Its halt return
  targets quotient-output preparation.
- **Output and terminal dispatch.** The canonical quotient output is
  inspected at its low bit. The one-symbol word `[true]` enters terminal
  cleanup; every other positive canonical quotient is copied into both the
  persistent cofactor (reversed back to LSB-first) and the next-input buffer
  (MSB-first for the existing loader). The ordinary path clears
  `sNR,sW,sD,sR,sSEEN` before re-entering the persistent loader. The
  terminal path additionally clears `sQ` and the next-input buffer, restores
  the wrapper-local initial state, and halts with the factor accumulator as
  the designated output.

This design uses distinct persistent-cofactor and next-input stacks because
the minFac machine's input/output stack indices are not assumed distinct.
The output accumulator stores factor chunks separated by `none`; the
exact external encoding of a completed factor list still needs to be stated
and proved before claiming a `TM2ComputableInTime` function theorem.

**Important separation of obligations.** The source quotient arithmetic
correctness theorem and source `Prog.cost` bound are already proved.
`HighBandBinaryQuotientTM2Lift.liftQuotientStmt_stepAux` relates one lifted
quotient statement to one source statement step. The newly written wrapper
setup/transfer/cleanup statements are only typechecked as part of the combined
finite table; their multi-step stack semantics are not yet proved. Thus the
following work remains:
1. Prove one-step configuration equations for each custom wrapper helper,
   including output dispatch's quotient-one and nonterminal branches.
2. Prove a multi-step simulation of one complete factor-extraction/division
   round, preserving the product invariant
   `original input = product(accumulated factors) * current cofactor`.
3. Prove the terminal cofactor-one state yields the intended encoded factor
   list, with every non-output stack empty and the finite state at the
   required terminal value.
4. Charge the combined TM2 transitions: minFac's external call bound, all
   bit-transfer/cleanup passes, quotient TM2 compilation overhead, and
   accumulated factor-buffer growth. Keep source `Prog.cost` separate from
   compiled TM2 transition time.

The external single-call minFac theorem remains a conditional input. The
external repository's complete repeated-factorization wrapper is still not
formalized there; this repository's combined table is the intended local
composition, but its correctness/time theorem is still open.


## Quotient-one dispatch proof in progress (2026-12-17; awaits local build)

Two declarations now make the terminal controller test precise:

- `highBand_encodeNat_one` proves `encodeNat 1 = [true]`.
- `highBand_encodeNat_eq_true_singleton_iff` proves the converse using
  injectivity of Mathlib's bundled binary natural encoding.

In `HighBandBinaryQuotientTM2ControllerLift.lean`,
`quotientPrepareNextInputStmt_one_step` states the exact `TM2.stepAux`
transition when `sOUT=[true]`, with the next-input and `sQ` buffers
initially empty. It shows the dispatcher consumes the singleton output,
writes the temporary bit copies, observes the second pop as empty, and
jumps to `quotientTerminalClearDividendLabel`. The theorem is source-added
but has not yet been validated by the user's local `lake build`.

This is the first configuration-level semantic lemma for the custom wrapper
rather than another table-construction declaration. Next prove the even
(low-bit false) and odd nonterminal (low bit true, at least one further bit)
dispatch transitions, then the per-stack cleanup and cofactor restoration
loops. A complete round trace and global invariant remain separate tasks.

## Factor-round trace and global-state extension (2026-12-18; user-confirmed green)

Added HighBandBinaryQuotientTM2FactorRound.lean, imported by the
FrequencyLocalized.lean aggregator.

- quotientControllerSourceStackView_lift proves that restricting the
  natural-index source view to the finite quotient stack indices and installing
  it over the same wrapper base recovers the entire live wrapper stack family.
- quotientSetupAtDivision_reaches_quotientRoot composes
  quotientSaveFactor_reaches, quotientAlignDivisor_reaches,
  quotientRestoreWidth_reaches, and quotientTransferDivisor_factor_reaches
  into one TM2 reachability trace. The endpoint is the compiled quotient root,
  not merely a recursive stack snapshot.
- quotientFactorRound_reaches_postdivision_of_dvd applies
  binaryQuotientTM2Program_reaches_postdivision_of_dvd and carries the full
  trace from the minFac-return label to either halt (quotient one) or the exact
  even/odd restart configurations.

The initial factor-round proof was generalized to accept the actual embedded
minFac global return state. The user has confirmed the build green through
this global-state version.

## Actual minFac execution over the live quotient wrapper (2026-12-18; user-confirmed green)

Added HighBandBinaryQuotientTM2MinFacCall.lean, imported by the
FrequencyLocalized.lean aggregator.

- quotientMinFacStacksOver embeds arbitrary original minFac stacks while
  retaining the complete auxiliary wrapper family.
- quotientMinFacStmt_stepAux_over proves structural statement simulation over
  nonempty wrapper stacks.
- quotientMinFac_step_original_over and quotientMinFac_iterate_minFac_over
  lift each actual minFac execution step and the complete contract-provided
  finite run into the combined table.
- quotientMinFacCall_evals_in_time_over preserves the exact original
  M.machine.time budget while running over arbitrary live wrapper stacks.
- quotientPrepareDividendRunStacks_preserves_minFac proves that dividend
  preparation does not alter the embedded minFac input; companion lemmas
  preserve non-target quotient stacks.
- quotientPrepareDividend_reaches_from_global_state handles the genuine
  embedded minFac state at the persistent-controller handoff.
- quotientMinFacCall_reaches_setupStart derives the exact
  HighBandBinaryQuotientSetupStart contract from an actual minFac run, given
  the explicit pre-call contract QuotientMinFacCallStart.
- quotientMinFacCall_reaches_factorRound composes the minFac execution with
  the factor-round theorem.

The user has confirmed the build green through this live-wrapper minFac-call
layer.

## Public-input first round and restart input load (2026-12-18; build pending)

Added HighBandBinaryQuotientTM2InitialInput.lean, imported by the
FrequencyLocalized.lean aggregator.

Initial public-input copy/restore:
- persistentCopyInput_reaches and persistentRestoreInput_reaches iterate the
  actual initial controller's step equations.
- quotientInitialRestore_reaches starts at the actual finite-machine
  Turing.initList configuration, copies the public input to scratch, restores
  it byte-for-byte on the minFac input stack, creates a separate persistent
  cofactor copy, and reaches dividend preparation.
- It certifies that the scratch and next-input buffers are empty, and that
  every non-input original minFac stack is empty.
- highBandMinFacQuotient_reaches_firstFactorRound constructs
  QuotientMinFacCallStart from this execution and invokes the complete
  minFac/quotient factor-round theorem. This removes the externally prepared
  cofactor assumption for the first round.

Restart-side next-input reload:
- persistentLoadInput_reaches proves the existing true/true controller phase
  drains the next-input buffer and pushes its word onto the embedded minFac
  input stack in reverse order.
- persistentLoadInput_reaches_in_combined_table lifts that trace into the
  combined finite table and routes the returned main label directly into
  quotient dividend preparation.

The remaining repeated-round boundary is now precise: prove the nonterminal
restart snapshot resets all sixteen quotient work stacks to the exact
QuotientMinFacCallStart preconditions; then compose that snapshot with the
next-input load and the next minFac-call/factor-round trace. The accumulated
factor/current-cofactor product invariant, canonical factor-list output, and
combined TM2 time theorem are still open.

Build status: this module and the restart-load extension were added after the
latest user-confirmed green build. They have not been compiled in the current
environment, so the complete InitialInput module remains build-pending. Do
not count it as green until a fresh local lake build passes.

## Persistent input-transfer timings (user-confirmed green)

`HighBandBinaryQuotientTM2InitialInputTime.lean` proves exact combined-table
`EvalsTo` counts for the initial public-input copy, scratch-to-input/cofactor
restore, and repeated next-input reload. Each loop takes exactly
`bits.length + 1` transitions: one transition per transferred symbol and
one final empty-stack handoff. The user confirmed a green full build with
these declarations and the umbrella import.

## Exact public-input prelude (source-added; build pending)

`HighBandBinaryQuotientTM2InitialPreludeTime.lean` composes the public
copy and restore loops into a single exact `EvalsTo` witness beginning at
the real finite-machine `Turing.initList` configuration. For public input
word length L, the composed prelude costs exactly `2*L + 2` transitions.
The endpoint has the original minFac input and persistent cofactor restored,
with copy scratch and next-input buffers empty and the other minFac stacks
untouched. The module is imported by the umbrella file but has not yet been
user-build-validated.



`HighBandBinaryQuotientTM2InitialInputTime.lean` adds exact combined-table
`EvalsTo` witnesses for the initial input copy, scratch-to-input/cofactor
restore, and the repeated next-input reload phase. Each phase takes exactly
`bits.length + 1` transitions: one transition per transferred symbol and
one final empty-stack handoff. These use the real persistent-controller step
lemmas lifted into the fixed quotient/minFac table. The module is imported by
the umbrella file, but remains build-pending until the next user-confirmed
full build.


## 2026-12-22 correction: the subexponential theorem is already proved

The single-call Nat.minFac subexponential result is **not an open mathematical conjecture or an unproved premise**. The companion repository
https://github.com/IsaacRudich/SubexponentialDeterministicFactoring
contains the fully proved theorem `Factoring.subexponentialRate`:

```lean
theorem subexponentialRate :
    ∃ M : FactoringMachine, ∀ k : ℕ, 1 ≤ k → ∃ C : ℕ,
      FactorsWithin M (fun n => C * 2 ^ (n / k))
```

`Solution.lean` proves this by `Factoring.Aux.subexponentialRate`, whose construction is in
`FactoringAux/UniMain.lean`: `subexp_of_poly UniReq uniC_cost uniReq_exp`. The companion README reports that the proof checks using only `propext`, `Classical.choice`, and `Quot.sound`, with no `sorry` in the proof files. The intentionally unproved `sorry` is only in the separate Challenge statement file.

This is exactly the single-call theorem needed here: one fixed finite-alphabet binary TM2 computes `Nat.minFac` in time `C_k 2^(n/k)` for every `k ≥ 1`. Its `FactoringMachine` is the same Mathlib type as the local `HighBandMinFacMachine.machine`, and its `FactorsWithin` result supplies both finite alphabets and the local `HighBandSubexponentialBitTime` property.

**What remains is integration, not proving subexponential factoring again.** The companion project is on Lean/Mathlib v4.35.0; this project is on Lean v4.37.0 with Mathlib commit `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`. The companion proof has not yet been added to this project's Lake dependency graph or ported to this toolchain. Once available compatibly, the conversion is direct: choose its existential machine, package its finite-alphabet proof as `HighBandMinFacMachine`, and project each `FactorsWithin` bound to obtain `HighBandSubexponentialBitTime`.

Crucially, the companion repository proves only one `Nat.minFac` call; its README explicitly leaves repeated full factorization unformalized. This repository supplies that missing repeated-call/full-factorization TM2 wrapper, including termination, decoded output, product correctness, and timed composition. The two formal developments therefore cover complementary halves of the factoring construction.

Do not describe the subexponential theorem as unproved. Describe the local high-band theorem as awaiting a compatible import/port of an already-proved companion theorem.
## Update 2026-12-22: external factoring proof added as a Lake dependency

`SubexponentialDeterministicFactoring` (IsaacRudich, pinned at
c91cc3f4947caca8977e81a5d14244f73b5ae2b1) is now a `[[require]]` in
`DirichletDivisor/lakefile.toml`; nothing is copied into this repo. The new
`HighBandMinFacFromFactoring.lean` proves
`highBand_minFac_machine_subexponential : ∃ M : HighBandMinFacMachine,
HighBandSubexponentialBitTime M.machine.time` from `Factoring.subexponentialRate`.
Run `lake update SubexponentialDeterministicFactoring` to refresh the manifest.
The dependency was written against Mathlib v4.35.0, ours is newer, so it may
need compatibility fixes. The proof is AI-generated and not human-audited.

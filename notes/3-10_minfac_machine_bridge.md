# 3/10 roadmap: minimum-factor bit-time bridge

## Live controller checkpoint (2026-12-17; refreshed after source-invariant validation)

The user has confirmed a green build through
`HighBandBinaryQuotientTM2PostDivision`. The green
configuration-level controller chain now includes:

- combined finite TM2 table and one-call minFac lift;
- source quotient semantics, canonical output under divisibility, source
  cost bound, finite syntax-tree compiler, and one-statement lift;
- quotient-one terminal dispatch, six-stack terminal cleanup, and halt;
- arbitrary-length quotient-output streaming, persistent-cofactor restoration,
  five-stack nonterminal cleanup, and even/odd nonterminal restart branches;
- arbitrary-length dividend preparation, including leading-zero and width
  markers;
- arbitrary-length factor-save, including accumulator delimiter, MSB-first
  divisor copy on sQ, and factor-width markers on sCNT;
- the base-preserving complete quotient trace and its terminal/even/odd
  post-division controller compositions.

The user has build-validated `HighBandBinaryQuotientFactorFit`, which proves
the encoded factor fits within the cofactor's dividend width after the extra
leading-zero cell is added.

The user confirmed the original `HighBandBinaryQuotientTM2ControllerAlignRun`
proof green. It has since been split into `...AlignStacks` (stack snapshots
and disjointness), `...AlignSteps` (one-step transition equations), and
`...AlignTrace` (recursive invariants and reachability), with the original
module path retained as an import facade. The user has confirmed the refactored import chain green. Its theorem states
that, under `e ≤ w`, alignment consumes all `w` width markers and `e`
factor-length markers, zero-pads exactly `w-e` positions on sD, stashes all
`w` width markers on sNT, and reaches width restoration. This does not
charge the loop's transition count.

The setup path is now build-validated through the quotient root.
`HighBandBinaryQuotientTM2ControllerRestoreWidthSteps` and
`...RestoreWidthTrace` empty sNT, rebuild the exact width-marker word on
sW, and reach divisor transfer. The user has now also confirmed
`HighBandBinaryQuotientTM2ControllerTransferDivisorSteps` and
`...TransferDivisorTrace` green: they empty sQ, reverse its MSB-first word
onto sD, and reach the quotient syntax-tree root. For factor-save's
`factorBits.reverse` buffer, this reconstructs canonical LSB-first
`factorBits` ahead of the alignment zero padding.

The recursive source execution theorem is now user-build-green:
`HighBandBinaryQuotientTM2CompileTrace` carries the actual quotient-table
simulation through every source constructor and specializes it to the full
`binaryQuotientProgram`.

The user has now confirmed `HighBandBinaryQuotientTM2LiftTrace`
green. It proves the quotient edge map and lifts reflexive-transitive
reachability into the combined table, ending at the wrapper's division-return
port. This first embedding sets non-quotient stacks to empty, so it validates
the isolated quotient-table correspondence but does not preserve a live
factor accumulator or persistent cofactor.

The user has now build-validated the base-preserving modules
`HighBandBinaryQuotientTM2LiftOver` and
`HighBandBinaryQuotientTM2LiftTraceOver`. They retain all minFac/controller
stacks while replacing only the sixteen quotient stacks, and lift the full
source `Reaches` trace over an arbitrary live wrapper stack family.

The user has now confirmed `HighBandBinaryQuotientTM2PostDivision`
green. It composes the base-preserving complete quotient trace with the
terminal, even-restart, and odd-restart controller traces, retaining the
live wrapper base stacks and real quotient return state.

The core `HighBandBinaryQuotientTM2PostDivisionArithmetic`
dispatcher theorem is user-build-green. Under
`HighBandBinaryQuotientInput`, divisibility, positive quotient, and an empty
next-input buffer, it derives the exact `encodeNat` output cases, proves
the quotient scratch stack `sQ` empty, and composes all three controller
branches.

The newest source additions (awaiting local build validation) prove
the prepared word arithmetic and construct a synthetic sixteen-stack state
satisfying `HighBandBinaryQuotientInput`. The new
`HighBandBinaryQuotientTM2SetupSourceInput` goes further: it composes the
actual factor-save, alignment, width-restoration, and divisor-transfer
recursive stack snapshots and proves that their final source-stack view
satisfies `HighBandBinaryQuotientInput`, assuming the prepared dividend,
width markers, minFac output word, and initially empty work buffers at the
minFac-return boundary. It also proves that the next-input buffer remains
empty through these stack transformations. This is still a stack-snapshot
theorem, not yet the composed TM2 reachability trace from factor-save entry
to quotient root.

The remaining global obligations are the single combined-run
factor-product/cofactor invariant, canonical `Nat.primeFactorsList` output,
and the full `TM2OutputsInTime` bound with wrapper transition overhead.
These remain distinct from the source `Prog.cost` bound and the separate
restarted-call trace.

The source stack invariant in
`HighBandBinaryQuotientTM2SourceInvariant` is now user-build-green. It proves
that source execution preserves every stack absent from the subtree's
syntactic `uses` footprint and derives the loop-body non-use condition from
`Prog.WF`.

`HighBandBinaryQuotientTM2CompileContext` is now user-build-green. It
records the structural embeddings and static exits of every subtree in the
global quotient syntax tree, identifies each recorded global table entry
with the corresponding local `compileAt` statement, and lifts the one-step
source-operation theorem to the actual global table.

`HighBandBinaryQuotientTM2CompileLoopTrace` is now user-build-green.
It composes a loop's controller pop with the recursive true/false body
traces, consumes arbitrary finite controller words, and agrees exactly
with `Prog.loopExec`. The source WF invariant proves each body preserves
the unconsumed controller suffix.

The `HighBandBinaryQuotientTM2CompileTrace` module is now
user-build-green. It carries the recursive simulation through every source
constructor: for every valid compile context and well-formed subtree, the
actual global quotient TM2 table reaches the configuration specified by
`Prog.exec` at the static exit. Its root corollary applies this to
`binaryQuotientProgram`. This is still an untimed control-flow simulation;
it is not yet a bit-time or factor-round theorem.

The `HighBandBinaryQuotientTM2LiftTrace` module is user-build-green.
It transports every edge of this source trace through the quotient
stack/state/label embedding into the combined minFac/quotient table. Its root
theorem ends at the wrapper's division-return label, with the source halt
redirected there. The isolated-run embedding fills non-quotient stacks with
empty words, so it is not sufficient by itself to preserve accumulated
factors and the persistent cofactor across a real quotient call.

The `HighBandBinaryQuotientTM2LiftOver` and
`HighBandBinaryQuotientTM2LiftTraceOver` modules are user-build-green. They
generalize the statement and Reaches simulations over an arbitrary base
stack family. The sixteen quotient stacks are replaced by the source
execution state, while every other minFac/controller stack is retained.
This is the correct interface for the live one-table factor-round invariant.
The post-division terminal/even/odd dispatcher branch theorems have also
been generalized to arbitrary incoming wrapper-local state: the first output
pop overwrites that state before dispatch, matching the actual quotient
return state.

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

## Factor-round trace and global-state extension (2026-12-18; current extension pending build)

Added `HighBandBinaryQuotientTM2FactorRound.lean`, imported by the
`FrequencyLocalized.lean` aggregator.

- `quotientControllerSourceStackView_lift` proves that restricting the
  natural-index source view to the finite quotient stack indices and installing
  it over the same wrapper base recovers the entire live wrapper stack family.
- `quotientSetupAtDivision_reaches_quotientRoot` composes
  `quotientSaveFactor_reaches`,
  `quotientAlignDivisor_reaches`,
  `quotientRestoreWidth_reaches`, and
  `quotientTransferDivisor_factor_reaches` into one TM2 reachability trace.
  The endpoint is the compiled quotient root, not merely a recursive stack
  snapshot.
- `quotientFactorRound_reaches_postdivision_of_dvd` then applies
  `binaryQuotientTM2Program_reaches_postdivision_of_dvd` and carries the
  entire trace from the minFac-return label to either halt (quotient one) or
  the exact even/odd restart configurations.

The start contract remains explicit:
`HighBandBinaryQuotientSetupStart` supplies prepared dividend/width stacks,
the buffered minFac output, empty quotient scratch stacks, and an empty
next-input buffer. The arithmetic hypotheses supply factor divisibility and
positive quotient. Thus this is a complete **conditional untimed round trace**,
not yet the repeated-factorization theorem.

Remaining factoring obligations:
1. Derive the pre-call `QuotientMinFacCallStart` contract from the public
   machine input and the initial persistent copy/restore controller.
2. Prove the product invariant
   `original input = product(accumulated factors) * current cofactor`
   across the restart loop, and derive the terminal encoded factor list.
3. Prove/charge the combined TM2 transition count, including the minFac call,
   all copying/cleanup passes, quotient compilation overhead, and accumulator
   growth.

## Actual minFac execution over the live quotient wrapper (2026-12-18; build pending)

Added \`HighBandBinaryQuotientTM2MinFacCall.lean\`, imported by the
\`FrequencyLocalized.lean\` aggregator.

The new generic lift is the main technical addition:

- \`quotientMinFacStacksOver\` embeds arbitrary original minFac stacks while
  retaining the complete auxiliary wrapper family.
- \`quotientMinFacStmt_stepAux_over\` proves the structural statement
  simulation over nonempty wrapper stacks.
- \`quotientMinFac_step_original_over\` and
  \`quotientMinFac_iterate_minFac_over\` lift each actual minFac execution
  step and the complete contract-provided finite run into the combined table.
- \`quotientMinFacCall_evals_in_time_over\` preserves the exact original
  \`M.machine.time\` budget while running over arbitrary live wrapper stacks.
- \`quotientPrepareDividendRunStacks_preserves_minFac\` proves that the
  dividend-preparation loop does not alter the embedded minFac input.
  Companion lemmas preserve non-target quotient stacks.
- \`quotientPrepareDividend_reaches_from_global_state\` handles the genuine
  global state at the persistent controller's handoff; the first pop resets
  to the quotient-local state.
- \`quotientMinFacCall_reaches_setupStart\` composes preparation with the
  actual minFac call and constructs the factor-save/alignment setup contract.
- \`quotientMinFacCall_reaches_factorRound\` then composes the exact factor
  round and proves reachability from the dividend-preparation entry to either
  halt or the persistent restart phase.

The explicit pre-call contract is
\`QuotientMinFacCallStart M n base\`: the embedded minFac input is installed
from \`Turing.initList\`, the persistent cofactor contains the canonical
encoding of \`n\`, the next-input buffer is empty, and every quotient work
stack is empty. The factor accumulator and persistent copy scratch are
allowed to contain arbitrary prior data.

**Still not proved:** deriving \`QuotientMinFacCallStart\` from the combined
machine's public input and the initial copy/restore phases; the repeated-call
product invariant; canonical encoded factor-list output; and the global
combined TM2 time bound. This is a single-call factor-round bridge, not yet the
full repeated-factorization theorem.

**Build status:** added after the user-confirmed green factor-round checkpoint.
It has not yet been compiled, so every declaration in this module is pending
the next local \`lake build\`. Do not count it as green until that run passes.

Validation: the user confirmed the original factor-round composition and
aggregator import green. The later generalization from quotient-local
`Option Bool` to the actual embedded minFac global state, together with
Claude's follow-up edits, was committed after that checkpoint and has not yet
been covered by a new build. The separate `MinFacCall` module below is also
post-checkpoint and build-pending.

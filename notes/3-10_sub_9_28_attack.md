# Attacking sub-9/28 for the balanced dual

This note corrects `3-10_lens_direct_poisson.md` and then attacks the real target,
\(\theta<9/28\).

## 0. Three corrections, conceded

**(a) The two products were conflated, in the direction I claimed not to be conflating them.**
Write \(m_{\rm tree}=\min(a_1b_1,a_2b_2)\) for the Farey product at a lens node,
\(r_{\rm dual}=hm\) for the Poisson frequency product, and \(M=N/L^2\) for the smoothing cutoff.
§3 of the previous note exhibited a stationary point with \(r_{\rm dual}=M\) and concluded
"the cap is false". That is not established. What was shown is that **the dual representation of
the *full* \(\mathrm{Mid}\) has support at \(r_{\rm dual}\asymp M\)**. §10.4's cap is about the
dual range needed for the **high lens cut residual, after the low-forest contribution is
removed**, and nothing above relates the two. The missing link is exactly R2. The claim is
withdrawn: the cap is neither proved nor disproved here.

**(b) Term magnitude is not a runtime lower bound.** I argued the diagonal terms "cannot be
dropped" from their size \(N^{17/56}\) and treated that as forcing the cost. But
\(17/56=0.3036<9/28=0.3214\): the terms are *smaller* than the budget they were supposed to
force. Their size shows only that they cannot be discarded under a \(1/N\) ledger, not that
evaluating them costs anything in particular. Withdrawn.

**(c) The optimization answered the wrong question.** I imposed \(L\le N^{3/10}\) as a
constraint and derived \(10\alpha+4\beta\le3\). The low forest is a separate additive charge, not
a cap on \(L\) — §10.3 itself takes \(L=N^{9/28}\) with an \(N^{3/10}\) low-forest term. So the
criterion \(10\alpha+4\beta\le3\) is the condition for reaching \(3/10\), not for beating
\(9/28\), and the "\(\beta\le3/4\), rising with degree, hence a wall" conclusion is about the
wrong objective. Withdrawn. The correct optimization is §2 below, and it is much more
favourable.

What survives from that note is §1 only: the exact elementary reduction, and the observation
that the ramp weight supplies \(1/h^2\) Fourier decay.

## 1. The Euler–Maclaurin identity, and exactly what it is

With \(T_a=N/a\), \(\theta_a=\{T_a\}\), and \(\sum_{Y<b\le T}(T-b)\) evaluated exactly
(verified in rational arithmetic, `lens_direct_reduction.py`):

\[
\mathrm{Mid}=\sum_{Y<a<N/Y}a\left[\frac{(T_a-Y)^2}2-\frac{T_a-Y}2+\frac1{12}
-\frac1{2\pi^2}\sum_{h\ge1}\frac{\cos(2\pi hN/a)}{h^2}\right].
\tag{1.1}
\]

The first three terms are explicit smooth functions of \(a\) and sum by Euler–Maclaurin at
polylog cost. The Fourier coefficients are \(1/h^2\), from \(B_2\), because the ramp weight is
already a first Riesz mean.

**Which of the three possible accomplishments this is.** Of the task's list, (1.1) is **(3): a
representation of the original lens sum**, exact and complete, but of the *whole* of
\(\mathrm{Mid}\). It is not (2): it says nothing about the high cut residual after the
low-forest subtraction, because no subtraction has been performed — the low forest is defined by
\(m_{\rm tree}\le P\), a condition on tree nodes, and (1.1) has no tree in it. Turning (1.1)
into (2) is the R2 obstruction, unchanged. I did not compare (1.1) term-by-term against
`3-10_lens_bespoke_audit.md` or `BoxSplineFourier.oscS_boxSpline`; that comparison is the
natural next step and is listed as open in §5.

Applying the B-process to the inner sum does give the balanced-dual shape — saddle
\(a=\sqrt{hN/m}\), dual phase \(2\sqrt{hNm}\), support \(m/h\in(1/Q,Q)\) from the saddle lying in
\((Y,N/Y)\), and after regrouping by \(r=hm\) a one-dimensional sum
\(\sum_r d_Q(r)\,w(r)\,e(2\sqrt{Nr})\) with \(d_Q\) the restricted divisor weight. That matches
the balanced dual's form, which is a consistency check on (1.1) but not an identification of the
residual.

## 2. The corrected parameter optimization

Cost model, with \(L=N^\lambda\) and the low forest as a separate charge:

\[
E(\lambda)=\max\Big\{\lambda,\;\tfrac3{10},\;\alpha+\beta(1-2\lambda)\Big\}.
\]

The table term falls in \(\lambda\), the \(L\) term rises, so the optimum is at the balance
\(\lambda^*=\dfrac{\alpha+\beta}{1+2\beta}\) whenever that exceeds \(3/10\), giving
\(E=\lambda^*\). Sub-\(9/28\) therefore means

\[
\frac{\alpha+\beta}{1+2\beta}<\frac9{28}
\quad\Longleftrightarrow\quad
\alpha+\frac{5\beta}{14}<\frac9{28}.
\tag{2.1}
\]

## 3. Why both existing tables attain equality: \((d-4)(d-5)<0\)

The degree-\(d\) Li table generalises §10.2 directly. Coordinates \(1,\dots,d-1\) contribute
\(K,K^2,\dots,K^{d-1}\) choices and the top coefficient contributes \(A_d\), with
\(A_j\ll\sqrt N\,K^jX^{-(j-1)/2}\); balancing the block count \(X/K\) against
\(K^{d(d-1)/2}A_d\) gives \(X^{(d+1)/2}=\sqrt N K^{e_d}\) with

\[
e_d=\frac{d(d+1)}2+1,\qquad
\alpha_d=\frac1{2e_d},\qquad
\beta_d=1-\frac{d+1}{2e_d}.
\]

This reproduces both tabulated cases exactly: \(d=4\mapsto(1/22,17/22)\),
\(d=5\mapsto(1/32,13/16)\). Substituting into (2.1):

\[
\alpha_d+\frac{5\beta_d}{14}<\frac9{28}
\iff e_d<5d-9
\iff d^2-9d+20<0
\iff (d-4)(d-5)<0 .
\]

**No integer \(d\) satisfies it, and \(d=4,5\) are exactly the roots** — which is why both
tables sit at equality rather than by coincidence:

| \(d\) | 2 | 3 | **4** | **5** | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| \(\alpha_d+\tfrac5{14}\beta_d\) | 0.3482 | 0.3265 | **9/28** | **9/28** | 0.3230 | 0.3251 | 0.3272 |

So raising the degree does not help, and the two known tables are the family's joint optimum.
This is the correct version of the previous note's "wall" claim: it is a statement about *this
family*, with equality — not a lower bound, and in particular **any** improvement in \(\alpha\)
or \(\beta\) at fixed degree breaks \(9/28\).

**How much is on the table.** At \(d=5\), (2.1) requires \(\alpha<1/32\) — strictly below the
current value, with no margin needed. And the best conceivable table-cost improvement, \(\alpha\to0\)
at \(\beta=13/16\), gives \(\lambda^*=13/42\). So

\[
\text{the entire table-cost lever is worth }\ \frac9{28}-\frac{13}{42}=\frac1{84}\approx0.0119,
\]

landing at \(13/42=0.3095\). Sub-\(9/28\) is reachable this way; \(3/10\) is not.

## 4. The identified lever, and why I am not claiming it

The promising direction is the task's "nonuniform phase-coordinate precision". §10.2 counts
coordinate \(j\le d-1\) as having \(K^j\) choices but counts the *top* coordinate as \(A_d\) —
i.e. it already uses, for one coordinate, the smaller of a range count and a precision count. If
that applies to every coordinate, the count becomes \(\prod_j\min(K^j,A_j)\).

Whether it bites depends on when \(A_j<K^j\), i.e. \(X^{j-1}>N\), i.e. \(j>1+\log_XN\). At
\(X=M=N^{5/14}\) that is \(j>3.8\), so coordinate 4 would be counted by \(A_4\) rather than
\(K^4\) in the \(d=5\) table. Carrying that through gives \(\alpha'=1/32\), \(\beta'=23/32\),
hence

\[
\lambda^*=\frac{1/32+23/32}{1+46/32}=\frac{24}{78}=\frac4{13}=0.3077\;<\;\frac9{28},
\]

with the degree-six residual \(A_6=N^{-0.19}\ll1\) at the new operating point, so the
construction is self-consistent. That would be a genuine sub-\(9/28\) cost.

**I am not claiming it, because the premise is not verified.** Identifying \(A_j\) with the
\(j\)-th Taylor coefficient of the phase over a block does not survive a dimensional check:
for \(f(r)=2\sqrt{Nr}\) and blocks of length \(K\) in \(r\),
\(f^{(j)}K^j\asymp\sqrt N X^{1/2-j}K^j\), whereas \(A_j=\sqrt N K^jX^{-(j-1)/2}\). The two agree
only at \(j=0\):
\[
X^{1/2-j}\ \text{vs}\ X^{-(j-1)/2}\quad\Longrightarrow\quad \tfrac12-j=\tfrac{1-j}2
\iff j=0 .
\]
So either the table's block variable is not \(r\), or \(X\) is not the range of that variable, or
the phase carries a different normalisation. Until that is pinned down, the \(\min(K^j,A_j)\)
count — and the \(4/13\) that follows from it — is unjustified. The right next step is to read the
coordinate count off the actual construction rather than reconstruct it from the two tabulated
\((\alpha,\beta)\) pairs.

## 5. Open items, in priority order

1. **Fix the table's variable and normalisation.** Recover \(A_j\ll\sqrt N K^jX^{-(j-1)/2}\) from
   an explicit phase and block variable. This is a prerequisite for §4 and is cheap.
2. **Then test \(\prod_j\min(K^j,A_j)\).** If the precision count replaces the range count for
   \(j\ge4\), §4's arithmetic gives \(4/13\). Any reduction in \(\alpha\) at all suffices for
   sub-\(9/28\); the ceiling is \(13/42\).
3. **Exploit \(d_Q(r)\).** The balanced dual is \(\sum_rd_Q(r)w(r)e(2\sqrt{Nr})\), and the shells
   are treated as generic. \(d_Q\) is \(\asymp\log\) on average but very unevenly distributed;
   whether a shell decomposition by \(d_Q\)-size beats the uniform table is untested. Note the
   obvious route is blocked: sieving \(d_Q(r)\) for \(r\asymp X\) costs \(X\), and \(X=M=N^{5/14}\)
   already exceeds \(9/28\).
4. **Compare (1.1) term-by-term with the balanced dual** of `3-10_lens_bespoke_audit.md` and
   `BoxSplineFourier.oscS_boxSpline`. This is what would upgrade §1 from accomplishment (3) to
   (2), and it is the R2 obstruction in concrete form.
5. **Variable block lengths.** \(f^{(j)}\) decreases in \(r\), so longer blocks are admissible at
   larger \(r\). Within a dyadic shell this is a constant; across shells the geometric sum is
   already dominated by the top. Likely worth little, listed for completeness.

## 6. Status

No improvement to the balanced-dual cost is established here. What is established: the corrected
optimization (2.1); the general degree-\(d\) family with \(\alpha_d,\beta_d\) verified against
both tabulated tables; the identity \((d-4)(d-5)<0\) explaining the double equality at \(d=4,5\)
and ruling out the whole degree family; and the quantification that the table-cost lever is worth
at most \(1/84\), reaching \(13/42\) but never \(3/10\). The one concrete candidate for
sub-\(9/28\), \(\lambda^*=4/13\), rests on an unverified reading of the coordinate count and is
labelled accordingly.

No Lean was modified; no axioms or `sorry`; the endpoint algebra is untouched.

---

## 7. Addendum: the key count, measured — the improvement is dead

Two corrections from review, both accepted, and then the decisive measurement.

**7.1 My dimensional objection was wrong; open item #1 is closed.** The blocks are in \(b\), not
in the product \(r\). With \(b=B+Kt\), \(aB\asymp X\), \(B\asymp\sqrt X\) and phase
\(\phi(t)=2\sqrt{Na(B+Kt)}\),

\[
\gamma_j=2\sqrt{NaB}\binom{1/2}{j}\Big(\frac KB\Big)^j,
\qquad |\gamma_j|\asymp\sqrt{NX}\,K^jX^{-j/2}=\sqrt N\,X^{(1-j)/2}K^j=A_j .
\]

So \(A_j\) *is* the \(j\)-th Taylor coefficient. The translation to \(r\) also agrees, because a
block of length \(K\) in \(b\) has length \(\Delta r=aK\asymp\sqrt X\,K\), and then
\(f^{(j)}(r)(\Delta r)^j\asymp\sqrt NX^{1/2-j}(\sqrt XK)^j=\sqrt NX^{(1-j)/2}K^j\). My §4
objection compared a length-\(K\) block in \(b\) with a length-\(K\) block in \(r\) — not the
same block. Verified: \(\binom{1/2}{4}=-5/128\) gives
\(|\gamma_4|=(5/64)\sqrt NK^4X^{-3/2}=(5/64)A_4\).

**7.2 A coefficient *range* below 1 is not a multiplicative factor.** The \(1+A_d\) in §10.2 is a
bound on a coefficient's range; the number of discrete keys it contributes is
\(\min(K^d,\,1+A_d)\), which is **1** when \(A_d<1\), not \(A_d\). My \(\beta'=23/32\) multiplied
the table by \(A_5=N^{-1/28}<1\), i.e. claimed a fractional number of fifth-coordinate keys. That
is not a cardinality. The \(4/13\) is withdrawn.

**7.3 Measured, at the actual operating point** (`lens_coordinate_key_count.py`; 160000 sampled
admissible blocks, \(aB\in[X,2X]\), \(B\in[\sqrt X,\sqrt{2X}]\), \(X=M=N^{5/14}\),
\(K=N^{1/28}\)):

| | \(N=10^{30}\) | \(N=10^{60}\) |
|---|---|---|
| \(K\) | 12 | 139 |
| \(A_4\) / \(K^4\) | \(1759\) / \(2.07\times10^4\) | \(2.69\times10^6\) / \(3.73\times10^8\) |
| \(\gamma_4\) width | 160 | \(2.44\times10^5\) |
| distinct \(\lfloor\gamma_4\rfloor\) | 161 | 105617 (sampling-limited) |
| \(A_5\) | 0.0928 | 0.00721 |
| distinct \(\lfloor\gamma_5\rfloor\) | **1** | **1** |

So:

* the **fifth coordinate contributes exactly one key**, at both scales, confirming §7.2;
* the **fourth coordinate's count is \(\Theta(A_4)\), not \(K^4\)** — the \(\gamma_4\) width is
  \(0.091A_4\) at \(10^{30}\) and \(0.0909A_4\) at \(10^{60}\), i.e. a *constant* fraction
  (the \(5/128\) times the shell's range factor), so no exponent is saved there either.

Therefore the degree-five table's size at the critical shell is

\[
K^6\cdot\Theta(A_4)\cdot1=\Theta\big(\sqrt N\,K^{10}X^{-3/2}\big),
\]

and balancing against the block count \(X/K\) gives \(X^{5/2}=\sqrt NK^{11}\),
\(K=X^{5/22}N^{-1/22}\), cost \(N^{1/22}X^{17/22}\) — **exactly the quartic table**. At
\(X=M=N^{5/14}\) that is \(N^{9/28}\). The measured numbers agree: table \(4.8\times10^8\)
against blocks \(4.3\times10^9\approx N^{9/28}=4.4\times10^9\) at \(10^{30}\), and
\(7.6\times10^{17}\) against \(1.93\times10^{19}=N^{9/28}\) at \(10^{60}\) — the table sits a
constant factor below the blocks, so the block count is the cost.

Incidentally \(K=N^{1/28}\) and the balanced quartic \(K=X^{5/22}N^{-1/22}\) coincide at
\(X=N^{5/14}\), since \(\tfrac5{22}\cdot\tfrac5{14}-\tfrac1{22}=\tfrac{11}{308}=\tfrac1{28}\) —
another instance of the \(d=4,5\) degeneracy of §3.

**7.4 §3 downgraded.** The degree-\(d\) identity \((d-4)(d-5)<0\) is correct *under the assumed
cost formula*, but that formula charges the top coefficient \(A_d\) choices, and at \(d=5\),
\(X=M\) the assumption already fails (\(A_5<1\)). So §3 establishes a property of the idealized
exponent formula, not a barrier for all-degree tables. Restated accordingly.

**7.5 Where this leaves the attack.** No improvement, and three specific levers are now closed:
raising the Taylor degree (§3, within the formula), counting the top coordinate by its range
(§7.2), and counting the fourth coordinate below \(\Theta(A_4)\) (§7.3). The repo's earlier
key-count experiments point the same way: at \(N=10^{14}\),
`out_keycount.txt` records 24000 distinct phase-vectors from 24000 blocks — a nominally
low-dimensional coefficient family filling its key grid completely, exactly the warning in
`3-10_lens_bespoke_phase.md`.

What remains, and is untouched by any of the above: correlations *between* coordinates (the
measurements here bound each coordinate's count separately and multiply, which is an upper
bound — the true joint count could be smaller, and §7.3's per-coordinate figures cannot see
that); the restricted divisor weight \(d_Q(r)\); and the R2 identity, which every one of these
costs remains conditional on regardless.

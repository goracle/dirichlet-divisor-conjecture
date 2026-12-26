# WP-B3 audit: second derivatives and the actual absolute-error budget

**Status: analytic audit, 2026-12-09.** This refines WP-B3 in 3-10_roadmap.md using the current AmpBounds.lean, RowNoSaddle.lean, and Oscillatory.lean interfaces. No new Lean source is added here: the pending ThreeTen modules still need a first build.

## 1. Exact second derivative of the amplitude

Write
\[
x(t)=\frac{2\pi n h}{t},\qquad
S(x)=\frac{\sin x}{x},\qquad
T(x)=\cos x-S(x),\qquad
A(t)=tS(x(t))^r.
\]
For \(t,h>0\) and \(n\geq1\), the existing ampD formula is
\[
A'(t)=S^r-rS^{r-1}T.
\]
Using \(x'=-x/t\), \(S'(t)=-T/t\), and
\(T'(t)=(x\sin x+T)/t\), differentiation gives
\[
\boxed{
A''(t)=\frac r t\left((r-1)S^{r-2}T^2
                 -2S^{r-1}T
                 -xS^{r-1}\sin x\right).
}
\tag{1.1}
\]

For \(r\geq2\), all three terms are uniformly bounded in \(x\):
\[
|S|\leq1,\qquad |T|\leq2,\qquad |x|\,|S|^{r-1}\leq1.
\]
For the last inequality, split into \(|x|\leq1\) and \(|x|\geq1\); in the second case
\(|S|\leq1/|x|\), hence
\(|x||S|^{r-1}\leq |x|^{2-r}\leq1\). Therefore
\[
\boxed{|A''(t)|\leq \frac{r(4r+1)}{t}\qquad(r\geq2).}
\tag{1.2}
\]
The restriction \(r\geq2\) matters. At \(r=1\), the last term in (1.1) is \(x\sin x/t\), which has no uniform \(O(1/t)\) bound. The algorithm uses \(r\asymp\log N\), so this is not a parameter obstruction; it must nevertheless appear in the Lean hypotheses.

## 2. The general two-step Lemma A remainder

Let \(F_1=F'\), \(F_2=F''\), \(F_3=F'''\), and \(c_0=2\pi i\). The first two endpoint coefficients from lemA/qA are
\[
q_0=\frac{\phi}{c_0F_1},\qquad
q_1=-\frac{q_0'}{c_0F_1}
   =\frac{\phi'F_1-\phi F_2}{4\pi^2F_1^3}.
\tag{2.1}
\]
The second remainder is \(h_2=-q_1'\), with
\[
\boxed{
|h_2|
\leq\frac1{4\pi^2}\left(
 \frac{|\phi''|}{|F_1|^2}
 +\frac{3|\phi'||F_2|}{|F_1|^3}
 +\frac{|\phi||F_3|}{|F_1|^3}
 +\frac{3|\phi||F_2|^2}{|F_1|^4}
\right).
}
\tag{2.2}
\]
This is the right generic inequality to formalize. It makes explicit why AmpBounds needs a genuine second derivative bound, rather than merely the existing bound on ampD.

## 3. What two integrations by parts actually buy on the non-stationary half

For the Fm(t)=kt-c/t half, c=nN≥0, we have
\[
F_1=k+\frac c{t^2},\qquad
F_2=-\frac{2c}{t^3},\qquad
F_3=\frac{6c}{t^4}.
\]
On \(1\leq t\leq Y\),
\[
F_1\geq k+\frac{nN}{Y^2}=k+nQ,
\quad
\frac{|F_2|}{F_1}\leq\frac2t,
\quad
\frac{|F_3|}{F_1}\leq\frac6{t^2}.
\]
Combining these with \(|A|\leq t\), \(|A'|\leq1+2r\), and (1.2) yields the explicit pointwise bound
\[
\boxed{
|h_2(t)|\leq
\frac{4r^2+13r+24}{4\pi^2\,t\,(k+nQ)^2}
\qquad(r\geq2).
}
\tag{3.1}
\]
Consequently,
\[
\sum_{k\geq1}\int_1^Y |h_2(t)|\,dt
\ll (r+1)^2\log Y\sum_{k\geq1}\frac1{(k+nQ)^2}
\ll \frac{(r+1)^2\log Y}{nQ}.
\tag{3.2}
\]
After the outer Fourier weight \(n^{-2}\), summing over \(n\geq1\) gives only
\[
\boxed{\widetilde O(Q^{-1})=N^{-4/15+o(1)},}
\tag{3.3}
\]
not the ledger's required \(N^{-1}\).

This does not say the true non-stationary contribution is that large. It says that the absolute-value estimate supplied by two integrations by parts is not enough to discard it within the current hS budget. The distinction matters: “the k-series converges” is weaker than “the total remainder is at most 1/N.”

If a J-fold estimate of the form
\[
|h_J(t)|\ll_J \frac{\operatorname{poly}(r,J)}{t(k+nQ)^J}
\tag{3.4}
\]
is proved uniformly, then
\[
\sum_{k\geq1}(k+nQ)^{-J}\ll_J(nQ)^{1-J},
\]
and the outer n^{-2} sum gives \(\widetilde O(Q^{1-J})\). Since \(Q=N^{4/15}\), J=5 gives \(Q^{-4}=N^{-16/15}\), which clears the 1/N budget with a small power margin. Thus J=2 is a convergence threshold; J=5, or an explicit evaluation/cancellation of the low-order remainder, is the natural absolute-error target for this half.

The second-order endpoint coefficient q1 has the same issue: absolute summability alone does not make its sum negligible. It must either be evaluated as part of cS or carried through enough further orders to meet the ledger.


There is a useful exact-evaluation route for the upper-endpoint q1 sum. At an integer endpoint T, put x=c/T², and assume x is not an integer (the upper endpoint band handles the resonant case). Since the two phases have derivatives F1+=x-k and F1-=x+k and share F2=-2c/T³, their q1 coefficients pair as
\[
q_1^+(T,k)+q_1^-(T,k)
=\frac{\phi'(T)}{4\pi^2}
 \left(\frac1{(x-k)^2}+\frac1{(x+k)^2}\right)
-\frac{\phi(T)F_2(T)}{4\pi^2}
 \left(\frac1{(x-k)^3}+\frac1{(x+k)^3}\right).
\]
Differentiating the already-used paired cotangent identity gives
\[
\sum_{k\geq1}\left(\frac1{(x-k)^2}+\frac1{(x+k)^2}\right)
=\pi^2\csc^2(\pi x)-\frac1{x^2},
\]
\[
\sum_{k\geq1}\left(\frac1{(x-k)^3}+\frac1{(x+k)^3}\right)
=\pi^3\csc^2(\pi x)\cot(\pi x)-\frac1{x^3}.
\]
Thus the q1 endpoint pair can itself be evaluated in closed form rather than thrown into the error. This is a natural follow-on to paired_first_endpoint. It applies at T=Y only away from the upper endpoint resonance band. At T=1, x=nN is an integer, so this cotangent formula is singular; the lower endpoint must instead be removed by the smoothing-damping estimate in 3-10_finite_interval_bprocess.md §3.

More generally, every fixed-order q_j(T) is a finite linear combination of powers
\((x\mp k)^{-m}\) with \(j+1\leq m\leq2j+1\), with coefficients independent of k. This follows by induction: q_0 has only power 1; differentiating a term \(C_m(F_1)^{-m}\) to form h_{j+1} raises the largest denominator power by at most one, and dividing by F_1 to form q_{j+1} raises all powers by one. The coefficients involve only φ and F_2,F_3,…, which are independent of k. Thus all paired q_j endpoints can be evaluated by derivatives of
\[
S_1(x)=\sum_{k\geq1}\left(\frac1{x-k}+\frac1{x+k}\right)
=\pi\cot(\pi x)-\frac1x.
\]
Precisely, for every integer \(m\geq1\) and \(x\notin\mathbb Z\),
\[
\sum_{k\geq1}\left(\frac1{(x-k)^m}+\frac1{(x+k)^m}\right)
=\frac{(-1)^{m-1}}{(m-1)!}\,S_1^{(m-1)}(x).
\]
So a five-step Lemma A expansion need not discard its first four endpoint corrections: pair them and evaluate them using cotangent derivatives. The only resonant endpoint is the lower endpoint \(T=1\), which is already assigned to the separate sinc-damping treatment.

The amplitude derivative side has a systematic route to all fixed orders. Let D=x·d/dx. For fixed j and r≥j, Leibniz expansion of D^j(S^r), together with |D^m S(x)|≤C_m max(1,|x|^{m−1}) for m≥1, gives |D^j(S^r)|≤C_j r^j: at |x|≥1 the r factors contribute total decay |x|^{−r}, while the j derivatives contribute at most |x|^j. Since A(t)=tS(C/t)^r, this implies |A^(j)(t)|≤C_j r^j t^{1−j}. On the F_m phase, |F_{m+1}|/F_1≤(m+1)!/t^m. These are the natural induction inputs for proving a uniform J-fold bound of the shape (3.4); the remaining task is to formalize the chain recurrence with constants.

In fact, the Lemma A recurrence suggests the stronger joint induction target
\[
|h_j^{(s)}(t)|\leq C_{j,s}r^{j+s}t^{1-j-s}F_1(t)^{-j},
\qquad
|q_j^{(s)}(t)|\leq C_{j,s}r^{j+s}t^{1-j-s}F_1(t)^{-j-1},
\tag{3.5}
\]
for \(j+s\leq J\), \(r\geq J\). For \(F_m\),
\[
F_1^{(m)}(t)=(-1)^m(m+1)!\frac c{t^{m+2}},
\qquad
|F_1^{(m)}(t)|\leq (m+1)!\frac{F_1(t)}{t^m}.
\]
Repeated differentiation of \(F_1^{-1}\) therefore gives
\(|(F_1^{-1})^{(m)}|\leq C_m F_1^{-1}t^{-m}\). Combining this with the amplitude bounds and Leibniz's rule proves (3.5) by induction on j, with s descending through the derivative budget. In particular,
\[
|h_J(t)|\leq C_Jr^J\frac{t^{1-J}}{(k+nQ)^J}.
\]
For \(J\geq3\), \(\int_1^Y t^{1-J}\,dt\leq1/(J-2)\), and
\[
\sum_{k\geq1}(k+nQ)^{-J}\leq\frac{(nQ)^{1-J}}{J-1}.
\]
Hence the fully summed non-stationary remainder is explicitly
\[
\ll_J r^J Q^{1-J}\sum_{n\geq1}n^{-J-1}
= r^J Q^{1-J}\zeta(J+1).
\]
At J=5 this is \(O(r^5N^{-16/15})\), comfortably below \(1/N\) after absorbing the logarithmic factor.

## 4. Do not use a uniform k-denominator for the stationary half

For F+(t)=-c/t-kt,
\[
F_1=\frac c{t^2}-k,\qquad F_2=-\frac{2c}{t^3},\qquad
F_3=\frac{6c}{t^4}.
\]
On a no-saddle interval, F1 has fixed sign, but its magnitude is controlled by the distance from
t to x0=sqrt(c/k), not by k alone. Near the edge of a stationary window,
\[
|F_1(t)|\asymp |F_2(x_0)|\,|t-x_0|.
\]
Therefore a claim that all stationary-half q1 endpoints and h2 remainders are O(k^{-2}) uniformly is not justified by row_nosaddle_left/right: those theorems only know that F1 is nonzero. Their quantitative versions must retain a lower bound kappa_gap for |F1|, supplied by the actual cutoff/window parameters. The flatness of the cutoff kills artificial endpoint terms at the window joins, but it does not remove the need to bound the remainders on the outer pieces or the terms at m,Y.

For the actual symmetric window \(p=x_0-\Delta/2\), \(r=x_0+\Delta/2\), if \(0<\Delta\leq x_0\), monotonicity of \(F_1\) gives a concrete gap on both outer pieces:
\[
|F_1(t)|\geq \frac{4}{9}\frac{k\Delta}{x_0}
\quad\text{for }t\in(0,p]\cup[r,\infty).
\tag{4.1}
\]
Indeed \(F_1(p)=k(x_0^2/p^2-1)\) and
\(|F_1(r)|=k(1-x_0^2/r^2)\); the two endpoint expressions are respectively at least \(3k\Delta/(4x_0)\) and \(4k\Delta/(9x_0)\). Since \(F_1'=-2c/t^3<0\), these are the minima on the left and right pieces. Thus one can take
\[
\kappa_{\rm gap}=\frac{4k\Delta}{9x_0}
\asymp \sqrt{|F''(x_0)|}\,\operatorname{polylog}N
\]
when \(\Delta\asymp\operatorname{polylog}N/\sqrt{|F''(x_0)|}\). This is the quantitative input missing from row_nosaddle_left/right; it does not by itself bound cutoff derivatives, which still have to be included in the outer-amplitude estimates.

## 5. Revised implementation order

1. Add ampDD and prove (1.1)–(1.2) for r≥2.
2. Prove the generic identity/bound (2.2) for qA and lemA.
3. For the Fm half, either prove a J=5 remainder estimate of the shape (3.4), or explicitly evaluate the q1 sum and the two-step remainder; do not mark J=2 as the final 1/N error bound.
4. For the F+ half, prove estimates in terms of the actual gap kappa_gap, and then sum them using the row classifier and the paired first-order endpoint identity.
5. Only after these estimates are in place should WP-B6 assign the B-process remainder to eBproc and claim the 1/N budget.

The order-K stationary-phase expansion is a separate error source. The K≥5 conclusion in 3-10_stationary_phase_order.md does not automatically supply the J-fold non-stationary bounds above.

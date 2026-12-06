# The initial-strip residual and its reciprocal-Weyl representation

## 0. Why this is the actual high-side problem

The existing top-level Sladkey decomposition gives an exact identification of the unresolved region when its cutoff is moved to
\[
X=\lfloor N^{2/5}\rfloor.
\]
The theorem weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion in WeightedTop.lean gives
\[
S_1(N,X)+S_2(N,X)+S_3(N,X)
=
\sum_{1\le x\le\lfloor\sqrt N\rfloor}
\sum_{1\le y\le\lfloor N/x\rfloor}(N+1-xy).
\tag{0.1}
\]
The terms are:
- \(S_1(N,X)\): all columns \(1\le x<X\), evaluated by weightedS1;
- \(S_2(N,X)\): an explicit diagonal strip, evaluated by a closed polynomial formula;
- \(S_3(N,X)\): the residual region, evaluated by the top Farey loop and weightedRun.

The root loop's active Farey parameter is \(a_2\), with
\[
x_4=\left\lfloor\sqrt{\frac{N}{a_2+1}}\right\rfloor.
\]
It continues exactly while \(x_4>X\). Thus its root indices satisfy
\[
a_2+1\lesssim \frac{N}{X^2}.
\]
For \(X\asymp N^{2/5}\), this is \(a_2=O(N^{1/5})\), precisely the low-\(m(F)\) forest covered by the branch-spine estimate.

Therefore the low-side \(N^{4/15+o(1)}\) argument controls \(S_3\), while \(S_2\) is closed-form. The remaining term is exactly
\[
\boxed{
S_1(N,X)=
\sum_{x=1}^{X-1}\sum_{y=1}^{\lfloor N/x\rfloor}(N+1-xy).
}
\tag{0.2}
\]
This is the concrete high-side residual. It is not an unspecified collection of Farey cells.

---

## 1. Exact reduction of \(S_1\) to Bernoulli and reciprocal-Weyl sums

Put \(H=X-1\), and define
\[
q_x=\left\lfloor\frac Nx\right\rfloor,\qquad
\theta_x=\left\{\frac Nx\right\},\qquad
\mathcal H_H=\sum_{x=1}^H\frac1x,\qquad
D_H(N)=\sum_{x=1}^H\left\lfloor\frac Nx\right\rfloor.
\]
The exact contribution of one column is
\[
\begin{aligned}
C_x
&=q_x(N+1)-\frac{xq_x(q_x+1)}2\\
&=\frac{N^2}{2x}+\frac Nx-\frac N2-\theta_x
+\frac x2\theta_x(1-\theta_x)\\
&=\frac{N^2}{2x}+\frac Nx-\frac N2-\theta_x
+\frac x{12}-\frac x2B_2(\theta_x),
\end{aligned}
\tag{1.1}
\]
where \(B_2(t)=t^2-t+\tfrac16\).

Since
\[
\sum_{x\le H}\theta_x=N\mathcal H_H-D_H(N),
\qquad
\sum_{x\le H}x=\frac{H(H+1)}2,
\]
summing (1.1) gives the exact identity
\[
\boxed{
S_1(N,X)
=
\frac{N^2}{2}\mathcal H_H
+D_H(N)-\frac{NH}{2}
+\frac{H(H+1)}{24}
-\frac12\sum_{x=1}^H xB_2\!\left(\left\{\frac Nx\right\}\right).
}
\tag{1.2}
\]

Use the absolutely convergent Fourier series
\[
B_2(\{u\})=\frac1{2\pi^2}
\sum_{a\in\mathbb Z\setminus\{0\}}\frac{e(au)}{a^2},
\qquad e(u)=e^{2\pi iu}.
\]
Define the reciprocal Weyl sum
\[
W_a(N;H)=\sum_{x=1}^H x\,e\!\left(\frac{aN}{x}\right).
\]
Then (1.2) becomes
\[
\boxed{
S_1(N,X)
=
\frac{N^2}{2}\mathcal H_H
+D_H(N)-\frac{NH}{2}
+\frac{H(H+1)}{24}
-\frac1{4\pi^2}
\sum_{a\ne0}\frac{W_a(N;H)}{a^2}.
}
\tag{1.3}
\]
The pairing \(W_{-a}=\overline{W_a}\) makes the total real. The series is absolutely convergent because
\[
|W_a(N;H)|\le\sum_{x\le H}x=\frac{H(H+1)}2.
\]

This is an exact formula for the initial strip, not an asymptotic approximation.

---

## 2. What direct Fourier truncation costs

Let
\[
S_1^{(A)}=
\frac{N^2}{2}\mathcal H_H+D_H(N)-\frac{NH}{2}
+\frac{H(H+1)}{24}
-\frac1{4\pi^2}
\sum_{0<|a|\le A}\frac{W_a(N;H)}{a^2}.
\]
Using \(\sum_{a>A}a^{-2}\le A^{-1}\),
\[
\boxed{
|S_1-S_1^{(A)}|
\le \frac{H(H+1)}{4\pi^2A}.
}
\tag{2.1}
\]
Thus absolute truncation to fixed error (for example, \(<1/10\)) requires
\[
A\gg H^2.
\]
At \(H\asymp N^{2/5}\), this means \(A\gg N^{4/5}\). Merely evaluating the first \(O(N^{1/5})\) Fourier modes does **not** approximate the Bernoulli term to constant absolute error.

This is the important distinction between the smooth-density dual modes in the compact-correction Fourier transform and the algebraic Bernoulli component: the former has Gevrey decay, while the latter has only \(a^{-2}\) Fourier decay. The smooth-mode count \(N^{1/5}\operatorname{polylog}N\) cannot simply be reused for (1.3).

The separate floor sum \(D_H(N)\) is also part of the exact residual. It has the reciprocal grouping identity
\[
D_H(N)
=
H\left\lfloor\frac NH\right\rfloor
+
\sum_{r=1}^{H-1}
r\left(
\left\lfloor\frac Nr\right\rfloor
-\left\lfloor\frac N{r+1}\right\rfloor
\right),
\tag{2.2}
\]
which follows by counting the pairs \((x,y)\) with \(x\le H\) and \(xy\le N\) by the value of \(\lfloor N/y\rfloor\). This is exact, but the displayed formula still has \(H\) terms; it does not by itself lower the complexity.

---

## 3. The B-process count, and why it is not yet a total-cost bound

On a dyadic block \(X_0\le x<2X_0\), the phase in \(W_a\) is
\[
\phi_a(x)=\frac{aN}{x},\qquad
\phi_a'(x)=-\frac{aN}{x^2}.
\]
After Poisson summation, a stationary dual integer \(\ell\) must satisfy
\[
\ell=-\frac{aN}{x^2}.
\]
Consequently the possible stationary integers lie in an interval of length at most
\[
1+\frac{3aN}{4X_0^2}.
\tag{3.1}
\]
This is an exact count of possible stationary modes on the dyadic block.

It is tempting to multiply (3.1) by the Fourier coefficient \(a^{-2}\) and infer an \(O((N/H^2)\log N)\) total. That is not justified: the coefficient \(a^{-2}\) controls the magnitude of a mode, not the cost of computing it. If every stationary integral is evaluated separately, summing their counts for \(1\le a\le A\) gives
\[
\sum_{a\le A}\left(1+\frac{aN}{X_0^2}\right)
\asymp A+\frac{N}{X_0^2}A^2,
\]
before accounting for amplitudes, endpoint terms, or the other dyadic blocks. With the absolute-error cutoff \(A\asymp H^2\), this count is much larger than \(N^{1/5}\).

A successful method must therefore do at least one of the following:

1. aggregate the \(a\)- and \(\ell\)-sums before evaluating individual stationary integrals;
2. prove that the weighted stationary tails can be discarded in blocks at a much shorter cutoff than the absolute Fourier tail (2.1), using cancellation with a certified error;
3. obtain a direct arithmetic formula for the combined Bernoulli/floor-sum expression in (1.2).

No such aggregation or cancellation theorem is established in the current notes.

---

## 4. Exact connection to the Farey low-side cutoff

For \(X=\lfloor N^{2/5}\rfloor\), the top-loop root parameter \(a_2\) is active only while
\[
\left\lfloor\sqrt{\frac N{a_2+1}}\right\rfloor>X.
\]
Hence \(a_2+1\le N/(X+1)^2\), so all active root indices are \(O(N/X^2)=O(N^{1/5})\). Their smaller Farey product is \(m(F)=a_2\). This is exactly the range to which the low-side branch-spine estimate applies.

The complete root-half decomposition therefore has the structurally exact form
\[
\boxed{
R_{\rm half}(N)
=
S_1(N,X)
+S_2(N,X)
+S_{3,\le P}(N,X),
}
\tag{4.1}
\]
where \(S_2\) is an explicit closed polynomial expression and \(S_{3,\le P}\) is the low-\(m(F)\) Farey forest, provided the low/high truncation does not omit any of the active top-loop states. The only asymptotically expensive part not already charged by the branch-spine argument is the initial strip \(S_1(N,X)\).

Thus the new high-side theorem can be stated cleanly:

> **Initial-strip theorem needed for \(4/15\).** Give an exact algorithm for \(S_1(N,\lfloor N^{2/5}\rfloor)\) with \(N^{4/15+o(1)}\) bit operations (or better), including the floor sum \(D_H(N)\) and the combined reciprocal-Weyl series in (1.3).

For the \(1/5\) target, the same initial-strip evaluator must run in \(N^{1/5+o(1)}\) bit operations.

---

## 5. Status

The following are exact and proved by finite algebra:

- the identity (1.1) for each column;
- the initial-strip formula (1.2);
- the reciprocal-Weyl representation (1.3);
- the absolute truncation error (2.1);
- the floor quotient grouping (2.2);
- the stationary dual-frequency interval (3.1);
- the fact that the top Farey loop with \(X\asymp N^{2/5}\) has root indices \(a_2=O(N^{1/5})\).

The unresolved part is not the algebraic decomposition. It is the algorithmic evaluation of the combined reciprocal-Weyl/floor-sum residual substantially faster than the \(H=N^{2/5}\) direct column count. In particular, an unweighted stationary-mode count cannot be converted into a weighted operation count just by inserting \(a^{-2}\).

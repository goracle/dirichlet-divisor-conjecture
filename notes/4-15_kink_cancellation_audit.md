# Exact cancellation audit for the compact-bump kink term

## Status and purpose

This note sharpens the warning in §8 of
\`4-15_polynomial_weight_extension.md\`. The algebraic/kink part of the complete-line Poisson formula is not merely a root-half Riesz mean that still needs separate attention: after the global hyperbola reflection, it contains the **entire target first Riesz mean with coefficient exactly one** (up to explicit elementary terms and, at most, one extra column).

Consequently, applying complete-line Poisson summation to the full compact-bump correction and then counting only the smooth-density stationary modes is circular. The target term cancels the target on the left side of the smoothing identity. This is a useful obstruction theorem: it tells us precisely what a valid high-side method must avoid or cancel differently.

## 1. The exact Bernoulli identity for a real threshold

For real \(v\geq 0\), put
\[
q_x=\lfloor v/x\rfloor,\qquad r_x=v-q_xx,
\qquad
\mathcal R_A(v)=\sum_{x=1}^{A}\sum_{y=1}^{q_x}(v-xy),
\]
and \(H_A=\sum_{x=1}^{A}1/x\). Since \(0\leq r_x<x\),
\[
xB_2(\{v/x\})
=\frac{r_x^2}{x}-r_x+\frac{x}{6}
=\frac{v^2}{x}-v+\frac{x}{6}
 -2\sum_{y=1}^{q_x}(v-xy).
\]
Summing gives the exact identity
\[
\boxed{\displaystyle
\sum_{x=1}^{A}xB_2(\{v/x\})
=v^2H_A-vA+\frac{A(A+1)}{12}-2\mathcal R_A(v).
}
\tag{1.1}
\]
No integrality assumption on \(v\) is used.

Let \(s=\lfloor\sqrt v\rfloor\). The root-half reflection is
\[
\mathcal R(v)=2\mathcal R_s(v)-Q_s(v),
\]
where
\[
\mathcal R(v)=\sum_{x,y\geq1}(v-xy)_+,
\qquad
Q_s(v)=\sum_{x,y\leq s}(v-xy)
=s^2v-\left(\frac{s(s+1)}2\right)^2.
\tag{1.2}
\]
The square formula is exact because \(xy\leq s^2\leq v\) throughout the square.

For the cutoff \(A\) used in the global Poisson reduction, the scale choice gives \(A\in\{s,s+1\}\). If \(A=s+1\), define the one extra column
\[
E_A(v)=\sum_{y=1}^{\lfloor v/A\rfloor}(v-Ay)
=vq_A-\frac{Aq_A(q_A+1)}2,
\quad q_A=\lfloor v/A\rfloor.
\]
Then
\[
\mathcal R_A(v)=\mathcal R_s(v)+
\mathbf 1_{A=s+1}E_A(v),
\]
and hence
\[
\boxed{\displaystyle
2\mathcal R_A(v)
=\mathcal R(v)+Q_s(v)
+2\mathbf 1_{A=s+1}E_A(v).
}
\tag{1.3}
\]
Both correction terms on the right are closed-form \(O(1)\)-arithmetic expressions.

## 2. What the compact-bump Poisson formula actually contains

Recall the compact correction
\[
c(k)=(\bar x-k)_+-\mathbb E[(X-k)_+],
\qquad X=(s_0+LU)^2,
\]
where \(U\) has the normalized bump density, and let \(f_X\) be the density of \(X\). Its distributional identity is
\[
c''=\delta_{\bar x}-f_X.
\]
With the Fourier convention in the polynomial-weight note,
\[
\widehat c(\xi)=
\frac{e^{-2\pi i\xi N}\widehat\rho(H\xi)
-e^{-2\pi i\xi\bar x}}{4\pi^2\xi^2}
\quad(\xi\ne0),
\qquad
\widehat c(0)=-\frac12\operatorname{Var}(X).
\]

For a complete \(y\)-line, Poisson summation gives
\[
\sum_{y\geq1}c(xy)
=-\frac{\operatorname{Var}(X)}{2x}
+\frac{x}{4\pi^2}\sum_{j\ne0}
\frac{e(-jN/x)\widehat\rho(Hj/x)-e(-j\bar x/x)}{j^2}.
\tag{2.1}
\]
The second numerator term is the kink. Since
\[
B_2(\{u\})=\frac1{2\pi^2}
\sum_{j\ne0}\frac{e(ju)}{j^2},
\]
its contribution to (2.1) is exactly
\[
-\frac{x}{2}B_2(\{\bar x/x\}).
\]
Thus, on summing \(1\leq x\leq A\), the kink contribution is
\[
-\frac12\sum_{x\leq A}xB_2(\{\bar x/x\})
=\mathcal R_A(\bar x)
-\frac12\left(
\bar x^2H_A-\bar x A+\frac{A(A+1)}{12}
\right).
\tag{2.2}
\]
By (1.3), this is one half of the full first Riesz target plus explicit elementary terms:
\[
\boxed{\displaystyle
-\frac12\sum_{x\leq A}xB_2(\{\bar x/x\})
=\frac12\mathcal R(\bar x)
+\frac12Q_s(\bar x)
+\mathbf 1_{A=s+1}E_A(\bar x)
-\frac12\left(
\bar x^2H_A-\bar x A+\frac{A(A+1)}{12}
\right).
}
\tag{2.3}
\]

Now use the global hyperbola identity for the compactly supported product weight \(c(xy)\). Choose \(A=\lfloor\sqrt{N+W}\rfloor\) with \(W\asymp H\sqrt{\log N}\), \(H\asymp N^{2/5}\). For sufficiently large \(N\), every pair in the support has at least one coordinate at most \(A\), and every point of the square \(x,y\leq A\), except possibly \((A,A)\), has product below the lower support endpoint. Therefore
\[
\boxed{\displaystyle
\mathcal C:=\sum_{x,y\geq1}c(xy)
=2\sum_{x\leq A}\sum_{y\in\mathbb Z}c(xy)-c(A^2).
}
\tag{2.4}
\]
The corner term is explicit and may be zero; it must be retained unless its location relative to the support is checked.

Combining (2.2)--(2.4), the algebraic part of \(\mathcal C\) contains
\[
2\mathcal R_A(\bar x)
=\mathcal R(\bar x)+Q_s(\bar x)
+2\mathbf 1_{A=s+1}E_A(\bar x).
\]
In particular, its coefficient of the full target \(\mathcal R(\bar x)\) is exactly \(+1\).

## 3. The cancellation is forced by the smoothing identity

The defining compact-bump identity is
\[
\mathcal R(\bar x)
=\int \eta(u)\mathcal R(X(u))\,du+\mathcal C.
\tag{3.1}
\]
But the complete-line Poisson expansion of \(\mathcal C\), after (2.4), has the form
\[
\mathcal C=\mathcal R(\bar x)
+\mathcal E_{\rm elem}
+\mathcal D_{\rm smooth},
\tag{3.2}
\]
where \(\mathcal E_{\rm elem}\) collects the explicit variance, harmonic, square, extra-column, and corner terms, and \(\mathcal D_{\rm smooth}\) is the Gevrey-damped Fourier sum.

Substitution into (3.1) cancels \(\mathcal R(\bar x)\) identically and leaves
\[
\boxed{\displaystyle
\int \eta(u)\mathcal R(X(u))\,du
=-\mathcal E_{\rm elem}-\mathcal D_{\rm smooth}.
}
\tag{3.3}
\]
This is a valid dual formula for the **smoothed** Riesz mean. It is not an algorithm for the unsmoothed target. The smooth-mode stationary count \(O(N^{1/5}\operatorname{polylog}N)\) therefore cannot, by itself, be combined with the low-side correction traversal to claim the \(4/15\) target.

## 4. Consequence for the \(4/15\) proof strategy

A proposed high-side routine based on the complete-line Poisson formula must do one of the following:

1. avoid introducing the full kink term (for example, by transforming only a genuinely truncated high-\(m(F)\) residual and proving the boundary terms exactly);
2. exhibit a different identity in which the target-bearing Bernoulli contribution cancels against a separately computed low-side term, with no target-sized quantity left over; or
3. evaluate the remaining target-bearing term by an independently proved \(N^{4/15+o(1)}\) method.

Simply dropping the \(-e(-j\bar x/x)\) term, replacing it by the Gaussian-damped stationary-mode count, or treating it as a negligible tail is invalid.

The most promising next object is therefore not the full correction \(\mathcal C\), but the **high-\(m(F)\) residual after the low-side forest has been removed**. Its exact product-domain boundary must be carried through Poisson/B-process before any Bernoulli term is simplified. This is the point at which a noncircular dual identity could still exist.

## 5. Status

The identities (1.1)--(1.3) and the target coefficient in (2.2)--(2.3) are exact. The global support/hyperbola reduction (2.4) requires the stated scale inequalities and explicit corner handling. Equation (3.3) is an algebraic consequence of the exact smoothing identity and the complete-line Poisson formula.

This note is an obstruction/cancellation audit, not a new complexity theorem. It rules out one tempting but circular route while sharpening the exact requirement on the high-\(m(F)\) dual transform.

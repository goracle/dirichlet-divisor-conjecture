# Proof ledger for the \(4/15\) and \(1/5\) program

This note records statements that can be proved from the present definitions, repairs an endpoint defect in the first reciprocal-sector formula, and separates those results from the still-open end-to-end complexity theorem.

**Status:** the lemmas below are proved on paper. They do **not** yet prove either \(N^{4/15+o(1)}\) or \(N^{1/5+o(1)}\) for the complete evaluator. In particular, the paired-tree traversal, the finite-cell B-process, and the cost of the non-Gaussian algebraic component remain to be supplied.

---

## 1. Global symmetry gives a square-root cutoff

The weighted target is the symmetric product-pair sum
\[
S_n=\sum_{\substack{x,y\geq1\\xy\leq n}}F_n(xy),
\qquad F_n(m)=n+1-m.
\]
The existing proof in
[WeightedTarget.lean](../DirichletDivisor/DirichletDivisor/Sladkey/WeightedTarget.lean)
establishes the exact reflection identity
\[
S_n=2\sum_{\substack{x\leq\lfloor\sqrt n\rfloor\\xy\leq n}}F_n(xy)
-\sum_{\substack{x,y\leq\lfloor\sqrt n\rfloor\\xy\leq n}}F_n(xy).
\tag{1.1}
\]
The proof is not specific to the affine weight \(F_n\). For any function \(F\) of the product alone, the same identity holds with \(F(xy)\) in place of \(F_n(xy)\): partition the product-pair set into the parts \(x\leq\sqrt n\) and \(y\leq\sqrt n\), and use the transposition \((x,y)\mapsto(y,x)\) to identify their sums. Their intersection is the square box.

Consequently, if a product-only correction is truncated to
\[
xy\leq M,\qquad M=N+W\leq2N,
\]
it can also be evaluated on the first-coordinate half
\[
x\leq\lfloor\sqrt M\rfloor\leq\sqrt{2N},
\tag{1.2}
\]
with a square-overlap correction. This is an exact global symmetry statement. It does not by itself imply that an individual Farey-cell rectangle is symmetric; the cell partition must first be shown to cover the product-pair region without gaps or multiplicity.

### 1.1 Consequence for the alleged \(O(1)\)-per-mode loss

On a dyadic block \(x\asymp X\), suppose the Gaussian Fourier cutoff is
\[
1\leq k\leq K_X,\qquad
K_X\leq C_1\frac{X}{J}\sqrt{\log N},
\tag{1.3}
\]
and suppose a B-process evaluates mode \(k\) with
\[
O\!\left(1+\frac{kN}{X^2}\right)
\tag{1.4}
\]
dual terms. These are hypotheses of the counting lemma, not yet a proof of the B-process itself.

The total number of dual terms in the block is bounded by
\[
\begin{aligned}
\sum_{k\leq K_X}\left(1+\frac{kN}{X^2}\right)
&\leq K_X+\frac{N}{X^2}K_X(K_X+1)\\
&\ll \frac{X}{J}\sqrt{\log N}
       +\frac{N}{J^2}\log N,
\end{aligned}
\tag{1.5}
\]
where, when \(K_X\geq1\), we use \(K_X+1\leq2K_X\); if \(K_X=0\), there are no nonzero modes in the block.

By (1.2), \(X\leq\sqrt{2N}\). If \(J\asymp N^{2/5}\), then
\[
\frac{X}{J}\sqrt{\log N}
\ll N^{1/10}\sqrt{\log N}
\leq N^{1/5}\log N,
\]
and
\[
\frac{N}{J^2}\log N\ll N^{1/5}\log N.
\]
There are \(O(\log N)\) dyadic blocks. Therefore the **frequency-counting part** of the Gaussian contribution is
\[
O\!\left(N^{1/5}(\log N)^2\right),
\tag{1.6}
\]
provided (1.3) and (1.4) hold uniformly and the global root-half reduction is compatible with the actual cell partition.

This resolves the earlier concern about an \(X/J\) term on large shells: after a valid global \(x\leq y\) reduction, \(X\) never exceeds \(O(\sqrt N)\), and the \(O(1)\)-per-mode term is smaller than the \(N/J^2\) term. It does **not** resolve the finite-cell endpoint terms, nor the algebraic Fourier component below.

---

## 2. The paired Gaussian kernel, with its zero mode

Fix \(J>0\), and define
\[
\boxed{\displaystyle
\Psi_J(s)=\pi^2|s|\,
  \operatorname{erfc}\!\left(\frac{\pi|s|}{J}\right)
  -J\sqrt\pi\,e^{-\pi^2s^2/J^2}.
}
\tag{2.1}
\]
Here
\[
\operatorname{erfc}(u)=\frac{2}{\sqrt\pi}\int_u^\infty e^{-v^2}\,dv.
\]
Use the Fourier convention
\[
\widehat f(\xi)=\int_{\mathbb R}f(s)e^{-2\pi i\xi s}\,ds.
\]

### Theorem 2.1 (exact kernel transform)

The function \(\Psi_J\) is even and integrable. Distributionally,
\[
\Psi_J''(s)
=2\pi^2\delta_0
-\frac{2\pi^{5/2}}{J}e^{-\pi^2s^2/J^2}.
\tag{2.2}
\]
Its Fourier transform is the continuous function
\[
\boxed{\displaystyle
\widehat{\Psi_J}(\xi)=
\begin{cases}
\dfrac{e^{-J^2\xi^2}-1}{2\xi^2},&\xi\ne0,\\[6pt]
-\dfrac{J^2}{2},&\xi=0.
\end{cases}}
\tag{2.3}
\]

#### Proof

For \(s>0\), differentiating (2.1) gives
\[
\Psi_J'(s)=\pi^2\operatorname{erfc}(\pi s/J),
\qquad
\Psi_J''(s)=-\frac{2\pi^{5/2}}J e^{-\pi^2s^2/J^2}.
\]
The even extension has right derivative \(\pi^2\) and left derivative \(-\pi^2\) at zero. Thus its first derivative has jump \(2\pi^2\), giving the delta mass in (2.2).

Also, since \(\Psi_J'(s)\to0\) and \(\Psi_J(s)\to0\) as \(s\to+\infty\),
\[
\Psi_J(s)=-\pi^2\int_{|s|}^\infty
                 \operatorname{erfc}(\pi u/J)\,du.
\tag{2.4}
\]
This proves integrability. Taking Fourier transforms in (2.2), and using
\[
\widehat{e^{-\pi^2s^2/J^2}}(\xi)
=\frac{J}{\sqrt\pi}e^{-J^2\xi^2},
\]
gives, for \(\xi\ne0\),
\[
-4\pi^2\xi^2\widehat{\Psi_J}(\xi)
=2\pi^2(1-e^{-J^2\xi^2}),
\]
which is the nonzero-frequency formula in (2.3).

Since \(\Psi_J\in L^1(\mathbb R)\), its Fourier transform is continuous at zero. Its value there is its integral. By (2.4) and Tonelli,
\[
\begin{aligned}
\widehat{\Psi_J}(0)
&=2\int_0^\infty\Psi_J(s)\,ds\\
&=-2\pi^2\int_0^\infty
           u\,\operatorname{erfc}(\pi u/J)\,du\\
&=-2\pi^2\cdot\frac{J^2}{4\pi^2}
=-\frac{J^2}{2}.
\end{aligned}
\]
In the penultimate step we used
\(\int_0^\infty u\,\operatorname{erfc}(au)\,du=1/(4a^2)\), obtained by exchanging the two nonnegative integrals in the definition of \(\operatorname{erfc}\). This proves (2.3). \(\square\)

### 2.1.1 Exact Gaussian-smoothing identity for the first Riesz mean

Define the normalized Gaussian
\[
G_J(u)=\frac{\sqrt\pi}{J}e^{-\pi^2u^2/J^2},
\qquad
\int_{\mathbb R}G_J(u)\,du=1,
\qquad
\int_{\mathbb R}uG_J(u)\,du=0,
\]
and the ramp \(r(s)=s_+=\max(s,0)\). Direct integration gives
\[
\int_{\mathbb R}|s-u|G_J(u)\,du
=
|s|\operatorname{erf}\!\left(\frac{\pi|s|}{J}\right)
+\frac{J}{\pi\sqrt\pi}e^{-\pi^2s^2/J^2}.
\tag{2.4}
\]
Since \(r(s)=(s+|s|)/2\), the normalization and zero first moment imply
\[
(G_J*r)(s)
=\frac12\left(s+\int_{\mathbb R}|s-u|G_J(u)\,du\right).
\]
Consequently,
\[
\boxed{\displaystyle
\Psi_J(s)=2\pi^2\bigl(r(s)-(G_J*r)(s)\bigr).
}
\tag{2.5}
\]
This is an exact identity, not an asymptotic approximation.

Now define the real-parameter first Riesz mean
\[
\mathscr R(t):=\sum_{x,y\geq1}(t-xy)_+.
\tag{2.6}
\]
For every fixed \(t\), this is a finite sum. In particular, for integer \(N\),
\[
\mathscr R(N)=\sum_{xy\leq N-1}(N-xy),
\]
the repository's first Riesz target at input \(N-1\).

### Theorem 2.2 (product kernel equals the Riesz heat-smoothing defect)

For every \(J>0\) and integer \(N\geq1\),
\[
\boxed{\displaystyle
\mathcal P_J(N)
=\sum_{x,y\geq1}\Psi_J(N-xy)
=2\pi^2\left(\mathscr R(N)-(G_J*\mathscr R)(N)\right).
}
\tag{2.7}
\]

#### Proof

Apply (2.5) with \(s=N-xy\) and sum over positive integers \(x,y\). The unsmoothed ramp sum is exactly \(\mathscr R(N)\). For the smoothed term, Tonelli's theorem applies because the integrand
\[
G_J(u)(N-u-xy)_+
\]
is nonnegative. Therefore
\[
\begin{aligned}
\sum_{x,y\geq1}(G_J*r)(N-xy)
&=\sum_{x,y\geq1}\int_{\mathbb R}
       G_J(u)(N-u-xy)_+\,du\\
&=\int_{\mathbb R}G_J(u)
       \sum_{x,y\geq1}(N-u-xy)_+\,du\\
&=(G_J*\mathscr R)(N).
\end{aligned}
\]
The integral is finite: using \(d(m)\leq m\),
\[
0\leq\mathscr R(t)
=\sum_{m\leq t}d(m)(t-m)
\leq t\sum_{m\leq t}m
\ll (1+t_+)^3,
\]
and a Gaussian has finite moments of every order. The defining series for \(\mathcal P_J(N)\) is absolutely convergent by (2.10) and \(d(m)\leq m\). Summing (2.5) now gives (2.7). \(\square\)

**Interpretation.** The high-side product kernel is exactly the difference between the first Riesz mean and its Gaussian smoothing. Thus the analytic correction itself is no longer an unidentified object. What remains algorithmically delicate is computing the defect without separately evaluating two quantities whose Fourier decomposition contains the large root-half Riesz term.

### 2.2 Exact nonzero-mode separation

For a complete \(y\)-line, Poisson summation gives, with the above convention and evenness of \(\Psi_J\),
\[
\sum_{y\in\mathbb Z}\Psi_J(N-xy)
=\frac1x\sum_{k\in\mathbb Z}
       \widehat{\Psi_J}(k/x)e(-kN/x),
\qquad e(u)=e^{2\pi i u}.
\tag{2.5}
\]
The zero mode is exactly \(-J^2/(2x)\). For \(k\ne0\),
\[
\frac1x\widehat{\Psi_J}(k/x)
=\frac{x}{2k^2}\left(e^{-J^2k^2/x^2}-1\right).
\tag{2.6}
\]
The algebraic part is not negligible and must be retained. Using the Fourier series
\[
B_2(\{u\})=\frac1{2\pi^2}
       \sum_{k\ne0}\frac{e(ku)}{k^2},
\qquad B_2(v)=v^2-v+\frac16,
\]
its exact contribution is
\[
-\pi^2x\,B_2(\{N/x\}).
\tag{2.7}
\]
The remaining nonzero-frequency part is the Gaussian-damped sum
\[
\frac{x}{2}\sum_{k\ne0}
       \frac{e^{-J^2k^2/x^2}}{k^2}e(-kN/x).
\tag{2.8}
\]
Equations (2.5)--(2.8) are for the complete \(y\)-line. For a finite Farey-cell interval \(L(x)\leq y\leq U(x)\), the endpoint correction must be included separately. In particular, (2.7) cannot simply be discarded or silently absorbed into the Gaussian-mode count.

---

### 2.3 Global complete-line reduction for a product-only kernel

For the global product correction
\[
\mathcal P_J(N):=\sum_{x,y\geq1}\Psi_J(N-xy),
\tag{2.9}
\]
there is a way to avoid finite Farey-cell endpoints altogether. The reduction uses product symmetry before introducing any Farey cells. It applies when the actual high-side correction is \(\mathcal P_J(N)\), or when its difference from \(\mathcal P_J(N)\) has already been evaluated separately.

First, for \(u\geq0\),
\[
\operatorname{erfc}(u)\leq e^{-u^2}.
\]
For example, the difference \(e^{-u^2}-\operatorname{erfc}(u)\) vanishes at zero and at infinity, increases up to \(u=1/\sqrt\pi\), and decreases thereafter. Using (2.4) and the Gaussian tail integral,
\[
\begin{aligned}
|\Psi_J(s)|
&=\pi^2\int_{|s|}^{\infty}
       \operatorname{erfc}(\pi u/J)\,du\\
&\leq \pi^2\int_{|s|}^{\infty}e^{-\pi^2u^2/J^2}\,du\\
&\leq \frac{J^2}{2|s|}e^{-\pi^2s^2/J^2}
\qquad(s\ne0).
\end{aligned}
\tag{2.10}
\]
In particular, \(\mathcal P_J(N)\) converges absolutely, since
\[
\mathcal P_J(N)=\sum_{m\geq1}d(m)\Psi_J(N-m)
\]
and \(d(m)\leq m\), while the tail in \(m-N\) is Gaussian.

Let
\[
W=\left\lceil2J\sqrt{\log N}\right\rceil,\qquad
M=N+W,\qquad A=\lfloor\sqrt M\rfloor,
\tag{2.11}
\]
and assume \(N\) is large enough that \(A\geq2W\). This holds for \(J=N^{2/5}\) for all sufficiently large \(N\).

For any function \(F\) of the product alone, the finite hyperbola identity is exact:
\[
\sum_{\substack{x,y\geq1\\xy\leq M}}F(xy)
=
2\sum_{\substack{1\leq x\leq A,\ y\geq1\\xy\leq M}}F(xy)
-\sum_{1\leq x,y\leq A}F(xy).
\tag{2.12}
\]
Indeed, every pair with \(xy\leq M\) has at least one coordinate at most \(A\), and the two half-regions are exchanged by \((x,y)\mapsto(y,x)\); their intersection is the square.

Take \(F(m)=\Psi_J(N-m)\). Every pair in the square \(1\leq x,y\leq A\), other than the corner \((A,A)\), has
\[
xy\leq A(A-1)=A^2-A\leq M-A\leq N-W.
\]
Thus (2.10) gives the explicit bound
\[
\left|
\sum_{1\leq x,y\leq A}\Psi_J(N-xy)-\Psi_J(N-A^2)
\right|
\leq
A^2\frac{J^2}{2W}e^{-\pi^2W^2/J^2}.
\tag{2.13}
\]

Write
\[
T(N,J):=\frac{J^2}{2}\sum_{q>W}
       \left(\frac Nq+1\right)e^{-\pi^2q^2/J^2}.
\tag{2.14}
\]
This bounds the absolute contribution of all products \(xy>M\), because for \(m=N+q\),
\[
d(m)|\Psi_J(N-m)|
\leq (N+q)\frac{J^2}{2q}e^{-\pi^2q^2/J^2}
=\frac{J^2}{2}\left(\frac Nq+1\right)e^{-\pi^2q^2/J^2}.
\]
It also bounds the tail added when the half-region sum in (2.12) is extended from \(xy\leq M\) to all \(y\geq1\), since that half-region is a subset of the full product-pair set.

Finally, extending \(y\geq1\) to \(y\in\mathbb Z\) adds only \(y\leq0\). With \(j=-y\geq0\), (2.10) bounds this contribution by
\[
\begin{aligned}
E_-(N,J)
&\leq \frac{AJ^2}{2N}
       \sum_{j\geq0}e^{-\pi^2(N+j)^2/J^2}\\
&\leq
\frac{AJ^2}{2N}
\left(1+\frac{J^2}{2\pi^2N}\right)
e^{-\pi^2N^2/J^2}.
\end{aligned}
\tag{2.15}
\]
The second inequality is the standard integral comparison for the decreasing Gaussian tail.

Combining (2.12)--(2.15), and accounting separately for the full tail \(xy>M\), the half-region tail added by extending \(y\) to infinity, the square remainder, and the nonpositive-\(y\) terms, gives
\[
\boxed{\displaystyle
\mathcal P_J(N)
=
2\sum_{x=1}^{A}\sum_{y\in\mathbb Z}\Psi_J(N-xy)
-\Psi_J(N-A^2)+\mathcal E(N,J),
}
\tag{2.16}
\]
where the error satisfies
\[
\boxed{\displaystyle
|\mathcal E(N,J)|
\leq
3T(N,J)
+A^2\frac{J^2}{2W}e^{-\pi^2W^2/J^2}
+2E_-(N,J).
}
\tag{2.17}
\]
The factor \(3\) is a safe accounting for the omitted global tail and the two copies of the half-region tail; it is harmless and avoids assuming any cancellation.

For \(J=N^{2/5}\) and the choice (2.11), (2.17) is \(O(N^{-20})\) for all sufficiently large \(N\). Indeed,
\[
e^{-\pi^2W^2/J^2}\leq N^{-4\pi^2},
\]
whereas all prefactors in the first two terms are \(N^{O(1)}\); the last term is smaller than every fixed negative power because \(N^2/J^2=N^{6/5}\). Increasing the constant \(2\) in (2.11) makes the first two errors smaller than any prescribed fixed power \(N^{-B}\).

Applying Poisson summation in \(y\), then Theorem 2.1, yields
\[
\boxed{\displaystyle
\mathcal P_J(N)
=
2\sum_{x=1}^{A}
\left[
-\frac{J^2}{2x}
+\frac{x}{2}\sum_{k\ne0}
\frac{e^{-J^2k^2/x^2}-1}{k^2}
e\!\left(-\frac{kN}{x}\right)
\right]
-\Psi_J(N-A^2)+\mathcal E(N,J).
}
\tag{2.18}
\]
The sign of the exponential is immaterial because the Fourier coefficients are even. Splitting the nonzero modes gives
\[
\boxed{\displaystyle
\mathcal P_J(N)
=
2\sum_{x=1}^{A}
\left[
-\frac{J^2}{2x}
-\pi^2xB_2\!\left(\left\{\frac Nx\right\}\right)
+\frac{x}{2}\sum_{k\ne0}
\frac{e^{-J^2k^2/x^2}}{k^2}
e\!\left(-\frac{kN}{x}\right)
\right]
-\Psi_J(N-A^2)+\mathcal E(N,J),
}
\tag{2.19}
\]
where \(B_2(v)=v^2-v+1/6\). Thus the finite-cell clipping disappears for this *global product-only kernel*: after the exact root-half reflection, each \(y\)-sum is over a complete integer line, up to the explicitly bounded error above.

**Important limitation:** (2.16)--(2.19) do not establish that the high-side term in the paired Sladkey/Riesz decomposition is exactly \(\mathcal P_J(N)\). That identification remains a separate exact-algebra obligation. They also do not yet provide the operation count for the remaining sums.

### 2.4 The algebraic component is a reciprocal Weyl sum

The algebraic part of the Fourier coefficient is not negligible. Define
\[
W_a(N;A):=\sum_{x=1}^{A}x\,e\!\left(-\frac{aN}{x}\right),
\qquad a\in\mathbb Z\setminus\{0\}.
\tag{2.20}
\]
The absolutely convergent Fourier series for \(B_2\) gives
\[
\boxed{\displaystyle
-\pi^2\sum_{x=1}^{A}xB_2\!\left(\left\{\frac Nx\right\}\right)
=-\frac12\sum_{a\ne0}\frac{W_a(N;A)}{a^2}.
}
\tag{2.21}
\]
Equivalently, for \(r_x=N\bmod x\),
\[
-\pi^2xB_2(\{N/x\})
=-\pi^2\left(\frac{r_x^2}{x}-r_x+\frac{x}{6}\right).
\tag{2.22}
\]
This identifies the non-Gaussian algebraic component precisely with a weighted reciprocal Weyl sum. It cannot be discarded or hidden in the Gaussian mode count.

### 2.4.1 The Bernoulli sum is a partial first Riesz mean

The reciprocal Weyl representation (2.21) has an exact position-side form that is more useful for the hybrid algorithm. Put
\[
q_x=\left\lfloor\frac Nx\right\rfloor,\qquad
r_x=N-q_xx,
\]
and define the partial first Riesz mean
\[
\mathcal R_A(N):=
\sum_{x=1}^{A}\sum_{y=1}^{q_x}(N-xy).
\tag{2.22}
\]
For each \(x\), \(0\leq r_x<x\), and
\[
\begin{aligned}
xB_2(r_x/x)
&=\frac{r_x^2}{x}-r_x+\frac{x}{6}\\
&=\frac{N^2}{x}-N(2q_x+1)
       +x\left(q_x^2+q_x+\frac16\right).
\end{aligned}
\tag{2.23}
\]
On the other hand,
\[
\sum_{y=1}^{q_x}(N-xy)
=Nq_x-\frac{xq_x(q_x+1)}2.
\]
Summing (2.23) and using this last identity gives the exact formula
\[
\boxed{\displaystyle
\sum_{x=1}^{A}xB_2\!\left(\left\{\frac Nx\right\}\right)
=
N^2H_A-NA+\frac{A(A+1)}{12}
-2\mathcal R_A(N),
}
\tag{2.24}
\]
where \(H_A=\sum_{x=1}^{A}1/x\). Consequently,
\[
\boxed{\displaystyle
-\frac12\sum_{a\ne0}\frac{W_a(N;A)}{a^2}
=
-\pi^2\left(N^2H_A-NA+\frac{A(A+1)}{12}\right)
+2\pi^2\mathcal R_A(N).
}
\tag{2.25}
\]
Because the summand vanishes when \(xy=N\),
\[
\mathcal R_A(N)
=\sum_{\substack{1\leq x\leq A\\xy\leq N-1}}(N-xy),
\]
which is the \(x\leq A\) partial region of the first Riesz mean at parameter \(N-1\).

The cutoff \(A=\lfloor\sqrt{N+W}\rfloor\) is only one integer beyond the natural root cutoff in the relevant parameter range. Put
\[
s_0=\lfloor\sqrt{N-1}\rfloor.
\]
If
\[
W<2\sqrt{N-1},
\tag{2.26}
\]
then
\[
s_0\leq A\leq s_0+1.
\tag{2.27}
\]
Indeed \(N+W>N-1\), while
\[
N+W<(\sqrt{N-1}+1)^2
\]
is exactly the hypothesis \(W<2\sqrt{N-1}\). For \(J=N^{2/5}\) and \(W=\lceil2J\sqrt{\log N}\rceil\), (2.26) holds for all sufficiently large \(N\), since \(W/\sqrt N\to0\).

Define the standard root-half first Riesz mean
\[
\mathcal R_{\rm half}(N-1)
=\sum_{x=1}^{s_0}\sum_{y=1}^{\lfloor(N-1)/x\rfloor}(N-xy).
\]
Since the term with \(xy=N\) is zero,
\[
\boxed{\displaystyle
\mathcal R_A(N)=\mathcal R_{\rm half}(N-1)
+\mathbf 1_{A=s_0+1}\,
\left(Nq_A-\frac{Aq_A(q_A+1)}2\right),
\quad
q_A=\left\lfloor\frac{N-1}{A}\right\rfloor.
}
\tag{2.27a}
\]
The first term is exactly the existing root-half target defined in Sladkey/WeightedTarget.lean; its full-target reflection is already proved there. The extra column has a closed-form \(O(1)\)-arithmetic evaluation. Thus the Bernoulli component is not a new partial-region algorithm: it is the existing root-half first Riesz mean plus at most one explicit column.

**Algorithmic implication.** The algebraic Fourier component need not be treated as a new Weyl-sum problem if it can be charged to the low-side evaluator: it is an elementary harmonic term plus \(2\pi^2\mathcal R_A(N)\). The identity does not by itself improve the complexity of \(\mathcal R_A(N)\); the required result is a paired/partial Sladkey bound for this truncated region, or an exact cancellation of \(\mathcal R_A(N)\) with the baseline term in the paired decomposition. It does, however, identify the exact object that must be accounted for and removes ambiguity about what the reciprocal Weyl sum represents.

### 2.5 Stationary-frequency count for the Gaussian component

On a dyadic block \(X\leq x\leq2X\), a positive Gaussian mode has reciprocal phase \(e(kN/x)\). After Poisson summation in \(x\), the dual integral has phase
\[
\phi(x)=\frac{kN}{x}-\ell x.
\]
A stationary point can occur only when
\[
\phi'(x)=-\frac{kN}{x^2}-\ell=0.
\]
Hence
\[
-\frac{kN}{X^2}\leq\ell\leq-\frac{kN}{4X^2},
\]
so the number of stationary dual integers for this \(k\) is at most
\[
1+\frac{3kN}{4X^2}.
\tag{2.23}
\]
This is an exact count of possible stationary frequencies, not yet an estimate for the total B-process cost: nonstationary integrals and their certified numerical evaluation remain to be bounded.

The Gaussian factor \(e^{-J^2k^2/x^2}\) permits a cutoff
\[
K_X=\left\lceil C\frac XJ\sqrt{\log N}\right\rceil
\tag{2.24}
\]
on active shells \(X\leq x\leq2X\). Here is the tail accounting. Fix \(B>0\), choose \(C_0\) large, and first omit \(x\leq X_0:=J/(C_0\sqrt{\log N})\); for these \(x\),
\[
\sum_{k\geq1}\frac{x}{k^2}e^{-J^2k^2/x^2}
\leq x\!\left(\sum_{k\geq1}k^{-2}\right)N^{-C_0^2},
\]
so their total is \(O(X_0^2N^{-C_0^2})\). For each remaining dyadic block \(X\leq x\leq2X\), with \(X\geq X_0\), take \(C\geq C_0\). If \(k>K_X\), then
\[
e^{-J^2k^2/x^2}\leq N^{-C^2/4},
\qquad
\sum_{k>K_X}k^{-2}\leq K_X^{-1}.
\]
Therefore the discarded tail on that block is
\[
\ll \frac{X^2}{K_X}N^{-C^2/4}
\ll \frac{XJ}{\sqrt{\log N}}N^{-C^2/4}.
\]
Summing the dyadic blocks up to \(A\ll\sqrt N\), and choosing \(C_0,C\) sufficiently large in terms of \(B\), makes the total omitted Gaussian tail \(O(N^{-B})\). Since \(X\geq X_0\), the ceiling in \(K_X\) is absorbed into \(K_X\ll (X/J)\sqrt{\log N}\). Summing (2.23) over \(k\leq K_X\) yields
\[
\sum_{k\leq K_X}\left(1+\frac{3kN}{4X^2}\right)
\ll \frac XJ\sqrt{\log N}+\frac N{J^2}\log N.
\tag{2.25}
\]
Since \(A\asymp\sqrt N\), the first term is \(O(N^{1/10}\sqrt{\log N})\) for \(J=N^{2/5}\). There are \(O(\log N)\) dyadic blocks, so the total number of stationary Gaussian dual terms is
\[
O\!\left(N^{1/5}(\log N)^2\right).
\tag{2.26}
\]

This isolates the remaining high-side bottleneck: the Gaussian-damped part has the desired stationary-frequency count, while the undamped algebraic part is the weighted reciprocal Weyl sum (2.21). A complete \(4/15\) proof must evaluate (2.21) within the low-side budget or prove a cancellation/reciprocity formula that merges it with the Gaussian contribution. Counting stationary frequencies alone is not an end-to-end operation bound.

## 3. Exact upper-root reciprocal identity with the discriminant cutoff

This section repairs the unqualified complete-sector ceiling sum in the roadmap. The missing lower domain endpoint is essential.

Assume \(a_1,b_1,a_2,b_2\) are positive integers with
\[
a_1b_2-a_2b_1=1,\qquad p=a_1b_1,
\]
and let \(1\leq n_0<n_1\) be integers. For integer
\[
t\geq T:=\left\lceil2\sqrt{pn_1}\right\rceil,
\]
put
\[
R_n(t)=\frac{t-\sqrt{t^2-4pn}}{2p},
\]
let \(r_t\) be the least nonnegative residue of \(t\bmod 2p\), and set
\[
E_t=
\left\lfloor\frac{b_2r_t}{b_1}-R_{n_0}(t)\right\rfloor
-
\left\lfloor\frac{b_2r_t}{b_1}-R_{n_1}(t)\right\rfloor.
\tag{3.1}
\]
All square roots in (3.1) are real by the definition of \(T\).

For each positive integer \(z\) satisfying \(a_1z^2<b_1n_1\), define
\[
L_z=
\begin{cases}
\displaystyle
\max\!\left\{
\left\lceil\frac{T-a_1z}{b_1}\right\rceil,
\left\lceil\frac{n_0}{z}\right\rceil
\right\},
& a_1z^2\leq b_1n_0,\\[12pt]
\displaystyle
\left\lceil\frac{T-a_1z}{b_1}\right\rceil,
& b_1n_0<a_1z^2<b_1n_1.
\end{cases}
\tag{3.2}
\]

### Theorem 3.1 (endpoint-complete reciprocal count)

With the above definitions,
\[
\boxed{\displaystyle
\sum_{t=T}^{\infty}E_t
=
\sum_{\substack{z\geq1\\a_1z^2<b_1n_1}}
\max\!\left(0,\left\lceil\frac{n_1}{z}\right\rceil-L_z\right).
}
\tag{3.3}
\]
Both sides are finite.

#### Proof

First, \(R_n(t)>0\), and for fixed \(t\), \(R_n(t)\) increases with \(n\). Hence \(E_t\geq0\), and the floor-difference identity gives
\[
E_t=\#\left\{m\in\mathbb Z:
R_{n_0}(t)\leq \frac{b_2r_t}{b_1}-m<R_{n_1}(t)
\right\}.
\tag{3.4}
\]
For such an \(m\), define
\[
z=b_2r_t-b_1m.
\]
Then \(z\) is a positive integer. The determinant condition gives
\(a_1b_2\equiv1\pmod{b_1}\), so
\[
t\equiv r_t\equiv a_1z\pmod{b_1}.
\]
Thus there is a unique integer \(\ell\) with
\[
t=a_1z+b_1\ell.
\tag{3.5}
\]

Conversely, given integers \(z\geq1\) and \(\ell\), define \(t\) by (3.5), take \(r_t\) to be its least residue modulo \(2p\), and put
\[
m=\frac{b_2r_t-z}{b_1}.
\]
This \(m\) is an integer because
\(r_t\equiv t\equiv a_1z\pmod{b_1}\) and
\(a_1b_2\equiv1\pmod{b_1}\). These constructions are inverse. Therefore (3.4), summed over \(t\geq T\), is exactly a count over pairs \((z,\ell)\).

It remains to translate the two root inequalities. For \(t\geq2\sqrt{pn}\), the small root satisfies
\[
0<R_n(t)\leq\sqrt{n/p},\qquad
t=pR_n(t)+\frac{n}{R_n(t)}.
\]
The function \(c\mapsto pc+n/c\) is decreasing on
\(0<c\leq\sqrt{n/p}\). Consequently,
\[
R_n(t)\leq c
\]
is automatic when \(c\geq\sqrt{n/p}\), and for
\(0<c\leq\sqrt{n/p}\) it is equivalent to
\[
t\geq pc+\frac nc.
\tag{3.6}
\]
Likewise,
\[
c<R_n(t)
\]
is impossible when \(c\geq\sqrt{n/p}\), and for
\(0<c<\sqrt{n/p}\) it is equivalent to
\[
t<pc+\frac nc.
\tag{3.7}
\]

Set \(c=z/b_1\). The condition
\(R_{n_0}(t)\leq c<R_{n_1}(t)\) therefore forces
\(a_1z^2<b_1n_1\). If \(a_1z^2\leq b_1n_0\), the lower root inequality also imposes
\[
t\geq a_1z+\frac{b_1n_0}{z};
\]
if \(a_1z^2>b_1n_0\), that lower inequality is automatic. The upper root inequality always imposes
\[
t<a_1z+\frac{b_1n_1}{z}.
\]
Combining these with the common-domain condition \(t\geq T\) and (3.5), we obtain
\[
\ell\geq L_z,\qquad \ell<\frac{n_1}{z},
\]
where \(L_z\) is exactly (3.2). The number of such integers \(\ell\) is
\[
\max\!\left(0,\left\lceil\frac{n_1}{z}\right\rceil-L_z\right).
\]
Summing over the finite range \(a_1z^2<b_1n_1\) proves (3.3). \(\square\)

### 3.2 Why the earlier simpler formula is not valid on this domain

The expression
\[
\sum_{\substack{z\geq1\\a_1z^2\leq b_1n_0}}
\left(\left\lceil\frac{n_1}{z}\right\rceil
-\left\lceil\frac{n_0}{z}\right\rceil\right)
\tag{3.8}
\]
omits the condition \(t\geq T\). It is not equal to (3.3) in general.

Take
\[
(a_1,b_1,a_2,b_2)=(2,1,1,1),\quad
p=2,\quad n_0=10000,\quad n_1=10400.
\]
For \(z=70\), the term in (3.8) is
\[
\left\lceil10400/70\right\rceil-
\left\lceil10000/70\right\rceil=149-143=6.
\]
But \(T=\lceil2\sqrt{20800}\rceil=289\), whereas
\[
a_1z+\frac{b_1n_1}{z}
=140+\frac{10400}{70}=288.571\ldots<289.
\]
There is no \(t\geq T\) in the reciprocal interval for this \(z\), and (3.2) gives \(L_{70}=149=\lceil10400/70\rceil\), hence zero contribution in (3.3).

**Conclusion:** any simpler complete-sector formula must state a different exact \(t\)-domain and prove that its additional endpoint restrictions eliminate this phenomenon. No lower-arm identity is asserted here; it must be derived from its own boundary formula and half-open conventions.

---

## 4. Paired split displacement is uniformly bounded

Let \(p,D,n_0,\Delta\) be positive integers with \(D\geq p\), and define
\[
u(n)=\operatorname{isqrt}\!\left(4pn+\left\lfloor\frac nD\right\rfloor\right).
\]
For \(n_1=n_0+\Delta\), the following inequality is unconditional:
\[
\boxed{\displaystyle
u(n_1)-u(n_0)
\leq
1+\Delta\sqrt{\frac p{n_0}}
+\frac{\Delta/D+1}{4\sqrt{pn_0}}.
}
\tag{4.1}
\]

#### Proof

Put \(A_i=4pn_i+\lfloor n_i/D\rfloor\). Since
\[
\lfloor n_1/D\rfloor-\lfloor n_0/D\rfloor
\leq\Delta/D+1,
\]
we have
\[
A_1-A_0\leq4p\Delta+\Delta/D+1.
\]
Also \(A_i\geq4pn_i\), so
\[
\sqrt{A_1}+\sqrt{A_0}\geq4\sqrt{pn_0}.
\]
The difference-of-squares identity gives
\[
\sqrt{A_1}-\sqrt{A_0}
\leq\Delta\sqrt{\frac p{n_0}}
+\frac{\Delta/D+1}{4\sqrt{pn_0}}.
\]
Finally, for \(A_1\geq A_0\),
\(\lfloor\sqrt{A_1}\rfloor-\lfloor\sqrt{A_0}\rfloor
\leq\sqrt{A_1}-\sqrt{A_0}+1\). This is (4.1). \(\square\)

For the paired window \(n_0=N-J\), \(n_1=N+J+1\), put
\(\Delta=2J+1\). If
\[
n_0\geq N/2,\quad D\geq p\geq1,\quad
p\leq N/J^2,\quad J\leq N^{2/5},
\]
then \(\Delta\leq3J\) and (4.1) yields
\[
u(n_1)-u(n_0)
\leq 1+3\sqrt2+\sqrt2\,N^{-1/10}<7
\]
for \(N\geq1\) whenever the stated integer hypotheses are consistent. In particular the displacement is \(O(1)\), uniformly in the node. The same proof applies to the transposed split when \(q\leq N/J^2\) and \(D\geq q\).

This proves bounded movement of this one split coordinate. It does not prove that the full paired recursion trees share all their descendants or that their strip transitions have bounded total cost.

---

## 5. The conservative divisor-pair envelope

For an integer \(P\geq1\), define
\[
S(P)=\sum_{\substack{a,b\geq1\\ab\leq P}}\frac1{\sqrt{ab}}.
\]
Then
\[
\boxed{\displaystyle
S(P)\leq2\sqrt P\,(1+\log P).
}
\tag{5.1}
\]

#### Proof

For every integer \(B\geq1\), integral comparison gives
\[
\sum_{b\leq B}b^{-1/2}
\leq1+\int_1^B x^{-1/2}\,dx
\leq2\sqrt B.
\]
Therefore
\[
\begin{aligned}
S(P)
&=\sum_{a\leq P}a^{-1/2}
       \sum_{b\leq P/a}b^{-1/2}\\
&\leq2\sqrt P\sum_{a\leq P}\frac1a\\
&\leq2\sqrt P(1+\log P),
\end{aligned}
\]
as required. \(\square\)

Hence, **conditional on** an injection of actual low-side fallback nodes into pairs \(ab\leq P_*\), with per-node work at most \(C N^{1/6}/\sqrt{ab}\), their total cost is
\[
T_{\rm low}
\leq 2C N^{1/6}\sqrt{P_*}(1+\log P_*)
=O\!\left(\frac{N^{2/3}}J\log N\right).
\tag{5.2}
\]
For \(J\asymp N^{2/5}\), this is \(O(N^{4/15}\log N)\). The injection and per-node charge are algorithmic hypotheses; (5.1) does not prove them.

---

## 6. Existing exact local Farey-cell geometry

The local node partition is not an unproved premise. The current Lean development already proves the relevant exact coordinate facts and one-node branch decomposition.

In Sladkey/WeightedAlgebra.lean, the definitions
\[
X_N(u,v)=b_2\,t_N(u)-b_1\,s_N(v),\qquad
Y_N(u,v)=a_1\,s_N(v)-a_2\,t_N(u)
\]
satisfy
\[
H_N(u,v)=X_N(u,v)Y_N(u,v).
\]
The determinant-one inverse identities are Node.weightedCoordinates_inverse, and injectivity is Node.weightedCoordinates_injective. The exact child shear identities are Node.child1_weightedX, Node.child1_weightedY, Node.child2_weightedX, and Node.child2_weightedY; the corresponding point-weight identities are Node.child1_weightedPoint and Node.child2_weightedPoint. Thus both children preserve the original product coordinates on their stated natural ranges.

In Sladkey/WeightedTangentGeometry.lean, weightedRegionSpec_branch_eq_children_of_shifted_tangent gives the exact one-node decomposition
\[
\operatorname{RegionSpec}(N)
=\operatorname{Polygon}(N;u_4,v_4,u_4+1,v_5)
+\operatorname{RegionSpec}(N_{\rm left})
+\operatorname{RegionSpec}(N_{\rm right}),
\]
under its listed offset-invariant, span-box, endpoint, and tangent hypotheses. The stronger weightedRegionSpec_branch_eq_children_of_treeSpines obtains the relevant span boxes from the two spine certificates and their branch lineage bounds. In Sladkey/WeightedRunCorrectness.lean, weightedRun_eq_regionSpec_of_certificate proves the exact evaluator identity for every WeightedRunCertificate; terminal and fallback leaves are discharged by exact boundary formulas, and branch nodes by the geometric partition.

This closes the **local exact geometry** needed by a certified single-endpoint recursion. It does not yet prove the desired paired-tree complexity: the two nearby thresholds can have different strip decisions, branch depths, and terminal frontiers. A paired evaluator still needs a theorem charging the symmetric difference of those two certified recursion trees, rather than charging both run.work values independently. The existing weightedRunOperationCount_eq_runWork identifies the single-tree operation count with its work tally, but does not itself provide that paired charge.

---

## 7. Compact-bump smoothing: the actual formalized hybrid interface

The Gaussian kernel above was useful for exposing the Fourier algebra, but the repository's actual smoothing program uses a compactly supported Gevrey bump. This is the more useful interface for the hybrid.

Let
\[
\eta(u)=\frac{\exp(-1/(1-u^2))}{\int_{-1}^1\exp(-1/(1-v^2))\,dv}
\quad (|u|<1),
\qquad \eta(u)=0\quad(|u|\geq1).
\]
It is nonnegative, even, continuous, and has integral \(1\). Write
\[
\etaVar=\int_{-1}^1u^2\eta(u)\,du.
\]
For \(s>0\), \(0\leq L\leq s\), define
\[
x(u)=(s+Lu)^2,\qquad
\bar x=\int_{-1}^1\eta(u)x(u)\,du=s^2+L^2\etaVar.
\]
For real \(k\), define the exact local correction
\[
c_{s,L}(k)
=(\bar x-k)_+
-\int_{-1}^1\eta(u)(x(u)-k)_+\,du,
\qquad t_+=\max(t,0).
\tag{7.1}
\]

### Theorem 7.1 (exact compact-bump smoothing identity)

For every integer \(K\geq(s+L)^2\),
\[
\boxed{\displaystyle
R(\bar x)
=
\int_{-1}^1\eta(u)R((s+Lu)^2)\,du
+
\sum_{\substack{1\leq k\leq K\\(s-L)^2<k<(s+L)^2}}
d(k)c_{s,L}(k),
}
\tag{7.2}
\]
where \(R(t)=\sum_{k\geq1}d(k)(t-k)_+\) is the first Riesz mean.

Moreover,
\[
c_{s,L}(k)=0
\quad\text{for }k\leq(s-L)^2
\quad\text{and for }k\geq(s+L)^2.
\tag{7.3}
\]

#### Proof

For each \(k\), the summand in (7.1) is precisely the correction defined in Smoothing.lean. Since \(\eta\geq0\), \(\int\eta=1\), and
\[
(s-L)^2\leq x(u)\leq(s+L)^2,
\]
the two support statements (7.3) follow by moving the positive-part operation outside the integral when \(k\) lies below or above the full range of \(x\). The identity
\[
R(\bar x)=\int_{-1}^1\eta(u)R(x(u))\,du
+\sum_{k\leq K}d(k)c_{s,L}(k)
\]
is R_smoothing_identity in Smoothing.lean; filtering the zero terms by (7.3) gives (7.2). The square-root specialization and support interval are exactly R_window_sqrt in Window.lean. \(\square\)

For the parameterization used in Parameters.lean,
\[
L=\frac{H}{4\sqrt N},\qquad
s^2=N-L^2\widehat\sigma^2,\qquad 0\leq\widehat\sigma^2\leq1,
\tag{7.4}
\]
we have
\[
(s+L)^2-(s-L)^2=4sL
=H\frac{s}{\sqrt N}
=H\left(1+O\!\left(\frac{H^2}{N^2}\right)\right).
\tag{7.5}
\]
Thus the exact local-correction window has \(H+O(1)\) integer indices. Crucially, this is not a truncation estimate: the correction is identically zero outside the window.

The centre discrepancy between \(\bar x\) and \(N\) is handled by the existing Lipschitz theorem R_main_decomp:
\[
|R(N)-R(\bar x)|
\leq
\frac{H^2}{8}\,
|\etaVar-\widehat\sigma^2|\,(1+\log(2N)).
\tag{7.6}
\]
For \(H=N^{2/5}\), choosing
\[
|\etaVar-\widehat\sigma^2|\leq N^{-5}
\tag{7.7}
\]
makes (7.6) at most
\[
\frac18N^{-21/5}(1+\log(2N))=o(N^{-4}).
\]

### 7.2 The high-side cutoff at \(H=N^{2/5}\)

The existing dual analysis already supplies the correct scaling. On substituting \(x(u)=(s+Lu)^2\), the order-two Voronoï main term at index \(m\) has exactly linear phase
\[
4\pi\sqrt{m}(s+Lu)-\frac{5\pi}{4}
=
\left(4\pi s\sqrt m-\frac{5\pi}{4}\right)
+2\pi(2L\sqrt m)u.
\]
There is no phase-curvature approximation here. The bump transform is evaluated at
\[
\xi_m=2L\sqrt m,
\]
and its Gevrey estimate gives the per-index bound already proved as dual_term_bound in DualFourier.lean:
\[
|I_m|
\leq
2^{16}N^{3/4}d(m)m^{-3/4}
\exp\!\left(-c_Hm^{1/4}\right),
\qquad
c_H=2\sqrt{2L}.
\tag{7.8}
\]
For \(L=H/(4\sqrt N)\),
\[
c_H^4=64L^2=\frac{4H^2}{N}.
\]
Therefore choose
\[
\boxed{\displaystyle
M_H=\left\lceil1024\,\frac{N}{H^2}(\log N)^4\right\rceil.
}
\tag{7.9}
\]
Then
\[
c_H M_H^{1/4}\geq8\log N.
\tag{7.10}
\]
The weighted divisor-tail argument in TailParam.lean is algebraic in \(c_H,M_H\) and gives
\[
\boxed{\displaystyle
2^{16}N^{3/4}
\sum_{m>M_H}d(m)m^{-3/4}e^{-c_Hm^{1/4}}
\leq
2^{34}(\log N)^4N^{-25/4}H^{-2}.
}
\tag{7.11}
\]
For \(H=N^{2/5}\),
\[
M_H=O(N^{1/5}(\log N)^4),\qquad
\text{dual tail}\leq
2^{34}(\log N)^4N^{-141/20}.
\tag{7.12}
\]
Thus the number of retained dual indices is \(N^{1/5+o(1)}\). The Bessel/Hankel remainder is separately bounded in VoronoiSplit.lean by
\[
4.8\cdot10^{-4}N^{-1/4}
+2N^{3/4}e^{-2\pi\sqrt{N/2}}
\]
on the relevant \(x\)-range. The quadrature error ledger DualQuad.lean gives a total contribution at most \(2^{58}N^{-4}\) when its per-index quadrature/phase error is at most \(N^{-5}\). These error bounds, together with (7.6)--(7.7), leave a valid rounding margin for sufficiently large \(N\).

This is a proved high-side index cutoff, not yet a complete high-side bit-complexity theorem: the actual quadrature/phase oracle must still be charged at polylogarithmic cost per retained index. The current FsQuadOracle states the per-index accuracy interface, while the Quad modules are the intended implementation.

### 7.3 A conditional local-fallback theorem at the complementary scale

The low-side correction in (7.2) is
\[
\mathcal C_{N,H}
=\sum_{(s-L)^2<k<(s+L)^2}d(k)c_{s,L}(k).
\tag{7.13}
\]
A direct factorization of all \(H+O(1)\) indices costs \(N^{2/5+o(1)}\), so it does not reach \(4/15\). The existing Sladkey fallback estimate can reach that exponent provided the active local frontier is cut off at the dual scale
\[
P_H:=\left\lceil\frac{N}{H^2}\right\rceil.
\tag{7.14}
\]

Here is the precise conditional statement, with no hidden divisor-pair estimate.

### Theorem 7.2 (prefix-antichain fallback cost)

Let \(S\) be a finite set of fallback nodes, represented by root/path pairs as in Chain.lean. Suppose:

1. \(S\) is a prefix-antichain (AntiCh S);
2. every root index is positive;
3. every node satisfies the existing span-law hypotheses \(11\leq k<m^\star(N,F)+1\) and work \(\leq1+k\);
4. every node satisfies the existing DL hypothesis \(cN^{1/3}<D(F)\), for some fixed \(c>0\);
5. every active frontier node satisfies \(m(F)\leq P\), for an integer \(P\geq1\).

Then
\[
\boxed{\displaystyle
\sum_{x\in S}\operatorname{work}(x)
\leq
\frac{4.8}{c}\,N^{1/6}\sqrt P
\left(1+\frac12\log P\right).
}
\tag{7.15}
\]

#### Proof

For each \(x\in S\), UpperSL.node_bound gives
\[
\operatorname{work}(x)
\leq
\frac{1.2}{c}\,
\frac{N^{1/6}}{\sqrt{m(F_x)}}.
\]
By Chain.spineIdx_injOn, the prefix-antichain condition makes the map \(x\mapsto\operatorname{spineIdx}(F_x)\) injective on \(S\). By Chain.spineIdx_m, the two coordinates of this index have product \(m(F_x)\); hence assumption 5 places its first coordinate in pairs(P). The index has one additional Boolean slot, so its image lies in pairs(P) × Bool. Summing the reciprocal-square-root weight over this image is bounded by
\[
2\sum_{(a,b)\in\operatorname{pairs}(P)}\frac1{\sqrt{ab}}
\leq4\sqrt P\left(1+\frac12\log P\right),
\]
where the last inequality is UpperSL.sum_pairs_inv_sqrt_le. Multiplying by \(1.2N^{1/6}/c\) proves (7.15). \(\square\)

At \(H=N^{2/5}\), \(P=P_H\asymp N^{1/5}\), so
\[
\boxed{\displaystyle
\sum_{x\in S}\operatorname{work}(x)
=O_c(N^{4/15}\log N).
}
\tag{7.16}
\]
This is the exact source of the \(4/15\) exponent: \(N^{1/6}\sqrt{N/H^2}=N^{1/6}N^{1/10}=N^{4/15}\).

What Theorem 7.2 does not assume away: the five hypotheses must be established for the actual correction evaluator. In particular, the new paired/local recursion must prove that its fallback frontier is a prefix-antichain and that every frontier node routed to Sladkey has \(m(F)\leq P_H\). The current single-threshold WeightedRunCertificate does not establish this cutoff for the local correction.

### 7.3.1 The Farey minimum is monotone, so the \(m\)-cutoff is a prefix frontier

This is an exact consequence of the existing Basic.lean identities; no asymptotic assumption is involved.

For a Farey node \(F\), write
\[
p=F.p,\quad q=F.q,\quad K=F.K,\quad D=F.D=p+q+K,
\quad m(F)=\min(p,q).
\]
If \(p,q>0\), then \(K>0\), and hence
\[
D>p,\qquad D>q.
\tag{7.17}
\]
The two children have the exact parameters
\[
(p,q)_{\mathrm L}=(p,D),\qquad
(p,q)_{\mathrm R}=(D,q).
\tag{7.18}
\]
Therefore
\[
m(F_{\mathrm L})=\min(p,D)=p\geq\min(p,q)=m(F),
\]
and
\[
m(F_{\mathrm R})=\min(D,q)=q\geq\min(p,q)=m(F).
\]
By induction, \(m(F)\) is nondecreasing along every root-to-descendant path.

Fix an integer \(P\geq1\), and modify the local traversal so that a node is cut before its ordinary step whenever \(m(F)>P\). Then:

1. every node on which the ordinary Sladkey step is actually run has \(m(F)\leq P\);
2. the set of first nodes on each path with \(m(F)>P\) is prefix-free;
3. the fallback leaves among the nodes on which the ordinary step is run form a prefix-antichain, since no fallback leaf has descendants in that modified traversal.

The second and third assertions are elementary path statements: once a node is cut, the traversal does not visit any strict descendant; once a fallback leaf is reached, the original recursion also has no descendants. Nodes in distinct roots are disjoint by the existing root_walk_inj theorem in Chain.lean.

Consequently, the hypotheses \(m(F)\leq P_H\) and prefix-antichain in Theorem 7.2 can be enforced by the traversal itself, rather than having to be deduced from the support of the correction coefficient. This is a genuine simplification of the low-side proof obligation.

It does not yet close the algorithm. The contribution of every cut subtree \(m(F)>P_H\) must be evaluated exactly once by the dual/high-side routine, and the total cost of branch nodes visited before the cut must be charged. Monotonicity alone gives neither a count for the cut frontier nor a bound for the work of the truncated tree.

### 7.4 The exact remaining hybrid theorem

Combining (7.2), (7.11), and (7.15), the intended \(4/15\) algorithm has the following rigorous cost decomposition:
\[
T(N)=T_{\rm dual}+T_{\rm local}+T_{\rm branch}
+T_{\rm moments}+T_{\rm rounding}.
\]
At \(H=N^{2/5}\), the established estimates are:
\[
T_{\rm dual\ indices}=N^{1/5+o(1)},\qquad
T_{\rm fallback}=O(N^{4/15}\log N)
\]
conditional on the frontier assumptions of Theorem 7.2. To conclude \(T(N)=N^{4/15+o(1)}\), it remains to prove all of the following:

1. Local frontier theorem: every non-negligible contribution to (7.13) is covered exactly by the proposed local recursion; its fallback leaves satisfy the prefix-antichain and \(m(F)\leq P_H\) hypotheses.
2. General-weight recursion: evaluate the smooth coefficient \(c_{s,L}(H(u,v))\) on branch polygons and terminal strips. A concrete route is a piecewise polynomial/Chebyshev approximation in the normalized variable \((k-N)/H\), with degree \(O((\log N)^2)\); the corresponding polygon moments and row/column power sums must be evaluated in polylogarithmic work per node, with a total uniform error below the rounding margin.
3. Tree overhead: bound branch, empty, and terminal-node bookkeeping by \(N^{4/15+o(1)}\), not merely the fallback leaf work.
4. Dual oracle cost: implement the FsQuadOracle values and phases at polylogarithmic bit cost per retained \(m\leq M_H\), using the existing quadrature modules.
5. Shared precision ledger: allocate the approximation error of the local weight, the dual quadrature error, the Hankel/K2 remainders, and the centre displacement so that the final real error is strictly below \(1/2\).

The former Gaussian/Poisson route in §§1--2.5 remains a useful independent check, but it should not be used to evaluate the compact-bump local correction: doing so introduces the Bernoulli term (2.21), which is itself a root-half first Riesz mean. The compact-bump identity (7.2) keeps the local work as a short, exact correction window and is the correct interface for the Sladkey hybrid.

## 6. Conditional exponent implication and remaining gap

The arithmetic balance is now explicit. With \(J\asymp N^{2/5}\) and \(P_*=N/J^2\asymp N^{1/5}\):

- the divisor-pair envelope gives \(T_{\rm low}=O(N^{4/15}\log N)\), **provided** the actual low fallback has the injection and local charge in §5;
- the symmetrized Gaussian mode count gives \(O(N^{1/5}\operatorname{polylog}N)\), **provided** the Gaussian cutoff (1.3), B-process term bound (1.4), and finite-cell implementation are proved;
- the root-half reflection removes the large-\(X\) obstacle to absorbing the \(O(1)\)-per-mode part;
- the exact kernel transform and zero mode are fixed by Theorem 2.1;
- the algebraic Bernoulli component (2.7), finite-cell boundary corrections, shared recursion traversal, preprocessing, and certified rounding still need end-to-end cost bounds.

Thus the currently justified statement is a **conditional** \(4/15\) implication:
\[
T(N)\ll N^{4/15}\operatorname{polylog}N
\]
if, in addition to the proved analytic and arithmetic lemmas above, the paired algorithm satisfies all of the following:

1. its low-side nodes admit the injection and local work charge specified in §5;
2. its common recursion traversal, strip transitions, root generation, and correction bookkeeping cost at most \(N^{4/15}\operatorname{polylog}N\);
3. its finite-cell Gaussian B-process satisfies (1.3)--(1.4), including uniform endpoint terms;
4. the algebraic component (2.7) and the incomplete-cell corrections fit the same budget;
5. all approximation and bit-rounding errors sum to less than the exact rounding margin.

None of items 1--5 is being assumed silently or marked proved here.

For \(1/5\), the low-side condition in item 1 must be strengthened to the paired-frontier/column bound \(O(P_*\operatorname{polylog}N)\). That frontier theorem is also still open.

### Immediate next theorem to attack

The most leveraged next target is a global partition theorem showing that the actual paired Farey cells, after the root-half reflection, give a disjoint cover of
\[
\{(x,y)\in\mathbb Z_{>0}^2: xy\leq N+W,\ x\leq y\}
\]
with no multiplicity and with finite-cell boundary corrections explicitly represented. This would connect the symmetry reduction in §1 to the unimodular node map and make the Gaussian mode count in §1.1 apply to the actual recursion rather than to an idealized product-pair region.


## 8. The cutoff-frontier counting trap

The monotonicity \(m(F_{\rm child})\geq m(F)\) proves that the first nodes with \(m(F)>P\) form a prefix-antichain. It does **not** bound their number by \(O(P\log P)\). A tempting parent-map argument is false: the parents of those cut nodes need not be a prefix-antichain, and many can lie on one surviving Farey spine.

Here is the exact abstract obstruction. Let a Farey node \(F_0\) have
\[
p_0=F_0.p>P,\qquad q_0=F_0.q\leq P.
\]
Its right child preserves the second vector, hence preserves \(q_0\), while its first product becomes
\[
p_1=F_0.D>p_0.
\]
Iterating the right child gives a chain \(F_j\) with \(q_j=q_0\leq P\) and strictly increasing \(p_j\). At every node \(F_j\), the left child has smaller product \(p_j>P\), so it is a first-crossing cut node, while the right child remains eligible because its smaller product is still \(q_0\leq P\).

Thus the abstract Farey tree with only the cutoff rule can generate many incomparable cut children:
\[
F_0\to L,\quad
F_0\to R\to L,\quad
F_0\to R\to R\to L,\quad\ldots
\]
Their parent paths are nested, and all their parents have the same small spine vector. This is an obstruction to a count based only on Farey monotonicity and the spine index; it is not a counterexample to the actual geometric recursion, because its rectangle dimensions may force termination much earlier. The cut children themselves are prefix-free, but their spineIdx values have products \(p_j>P\), so spineIdx_injOn gives no \(P\)-sized count. The parent indices do not solve this: they repeatedly reuse the same \(q_0\)-vector.

The companion note [4-15_spine_length_charge.md](4-15_spine_length_charge.md) supplies the relevant **conditional low-side bound**. It partitions low-side branch nodes into maximal smaller-product spines, charges each spine to its eventual fallback, and uses the certified determinant bound at that fallback to show its length is \(O(N^{1/6}/\sqrt m)\). Summing over the fallback prefix-antichain gives
\[
B_{\rm low}=O(N^{1/6}\sqrt P\log(2P)).
\]
Thus the repeated-spine phenomenon is not an additional low-side counting obstruction once the survival-to-fallback hypotheses are transferred to the actual correction forest.

The distinction matters: the spine-length charge bounds all **low-side branch nodes**, including the long same-direction portions that produce cut siblings. It does not count cut children by applying spineIdx to their parents. That parent-injection argument remains invalid. The valid charge is by the whole maximal low-side spine and its fallback endpoint.

What remains unresolved is the other side of the partition: prove that every non-spine child cut at \(m'>P\), with its entire weighted contribution, is represented exactly once by the high-side dual expression. The existing Voronoï cutoff \(M_H\asymp N/H^2\,\operatorname{polylog}N\) controls the tail of the **smoothed Riesz term**; it does not by itself identify this high-\(m\) Farey residual. The algebraic component of the reciprocal-kernel transform is a root-half Riesz mean, so silently identifying the two would be circular.

The structural total-work theorem in Sladkey/Total.lean gives the correct accounting once the low forest is certified: its terminal/fallback leaves and branch spines are charged as in 4-15_spine_length_charge.md, with fallback work separately bounded. The cut subtrees are not included in that low-side work; they belong to the still-to-be-proved high-side identity.

**Conclusion:** the low-side branch count has a conditional \(N^{4/15+o(1)}\) proof in the companion spine-length note. The central unresolved theorem is the exact low/high Farey partition identity connecting the omitted high-\(m\) subtrees to a noncircular dual computation.


## 9. Exact primal Farey-cell decomposition and the boundary/initial-strip interface

A new companion note, [4-15_boundary_spine_initial_strip.md](4-15_boundary_spine_initial_strip.md), records an exact decomposition of the product lattice by reduced rational slope.

For every finitely supported product weight \(w\),
\[
\sum_{x,y\ge1}w(xy)
=
\sum_{g\ge1}w(g^2)
+2\sum_{s\ge2}\sum_{g\ge1}w(g^2s)
+2\sum_{s\ge1}\sum_{F\in\mathcal T_s}\sum_{g\ge1}w(g^2D(F)),
\]
where \(\mathcal T_s\) is the rootS(s) subtree, whose mediants lie in \((s,s+1)\). The integer-slope boundary \(x=sy\) is the zero-product spine node \(B_s\), with \(D(B_s)=s\); nonintegral slopes belong to exactly one positive-root cell. This gives an exact primal high/low split by \(m(F)\), with the \(B_s\) contribution cut separately by \(s\).

There is also an exact index bijection in the positive-frequency Poisson formula. If \((j,\ell)=(gb,gc)\) with \((b,c)=1\), then its primal pair is \((x,y)=(\ell,j)\), and
\[
xy=j\ell=g^2bc=g^2D(F)
\]
for the corresponding nonintegral Farey node, or \(g^2s\) for the integer boundary \(B_s\). Thus the primal and positive-frequency index sets have identical Farey/dilation labels and products. **This is not yet a cellwise Poisson identity:** matching indices does not match transformed amplitudes or prove the local endpoint terms cancel.

For the integer boundary, the stationary point is \(t_s=\sqrt{N/s}\). With \(P=N/H^2\), \(s\ge P\) is exactly the range \(t_s\le H\), so the high integer-slope modes are the stationary dual range of the initial \(H\) columns. The enlarged \(P_*=CP(\log N)^4\) cutoff corresponds to \(t_s\le H/(\sqrt C\log^2N)\).

Finally, for the initial-strip term \(S_1(N,H+1)\), let \(D_H(N)=\sum_{x\le H}\lfloor N/x\rfloor\) and \(\mathcal R_H(N)=\sum_{x\le H}\sum_{y\le N/x}(N-xy)\). Then
\[
S_1(N,H+1)=\mathcal R_H(N)+D_H(N),
\]
and the exact truncated Bernoulli identity gives
\[
S_1(N,H+1)=
\frac{N^2}{2}\mathcal H_H+D_H(N)-\frac{NH}{2}
+\frac{H(H+1)}{24}
-\frac{1}{2\pi^2}\sum_{a\ge1}\frac{\operatorname{Re}W_a(N;H)}{a^2}.
\]
This is the noncircular finite-cutoff object; it is a truncated first Riesz mean, not the full target. It identifies the high-side arithmetic problem with accelerating the initial-strip/floor-sum/reciprocal-Weyl residual. The complete-line Poisson route with cutoff \(\asymp\sqrt N\) still inserts the full target and remains invalid as a shortcut.

**Updated status:** the exact primal cell decomposition and the primal/dual index correspondence are now established on paper. The analytic sector-local identity—primal cell contribution equals its Farey-indexed dual transform plus explicit edge terms—remains open, as does an \(N^{4/15+o(1)}\) evaluator for the truncated initial strip. No end-to-end complexity claim is promoted.


## 10. Exact quadratic and Bessel transforms; refined boundary status

The companion note [4-15_boundary_spine_initial_strip.md](4-15_boundary_spine_initial_strip.md) now contains two further exact transform identities.

### 10.1 Farey quadratic-form self-duality

For a determinant-one Farey pair, the unimodular node coordinates put the product into
\[
Q_F(t,s)=Kts-qt^2-ps^2=\frac12 z^TA_Fz,
\qquad
A_F=\begin{pmatrix}-2q&K\\K&-2p\end{pmatrix},
\qquad \det A_F=-1.
\]
Its dual quadratic form is
\[
Q_F^*(\alpha,\beta)
=p\alpha^2+K\alpha\beta+q\beta^2
=(a_1\alpha+a_2\beta)(b_1\alpha+b_2\beta),
\]
again the ordinary product in determinant-one integer coordinates. The two-dimensional Fresnel transform is
\[
\int_{\mathbb R^2}^{\rm osc}
e\!\left(\xi Q_F(z)-v\cdot z\right)\,dz
=\frac1{|\xi|}e\!\left(-Q_F^*(v)/\xi\right),
\qquad \xi\ne0.
\]
The Fourier transform of \(f\circ Q_F\) is obtained by integrating this identity against \(\widehat f(\xi)\), in tempered-distribution sense when \(\widehat f\) is supported away from zero. It is **not** an ordinary absolutely convergent plane integral: the form is indefinite and has null directions. The finite node is also a bounded rectangle/polygon, so its window contributes a convolution/edge term; the \(\xi=0\) component must be separated.

### 10.2 Exact positive-quadrant \(K_0\) transform

For \(h\) compactly supported in \((0,\infty)\) and \(j,\ell\ge1\), Abel regularization gives
\[
\lim_{\varepsilon\downarrow0}
\int_0^\infty\!\!\int_0^\infty
h(xy)e(-jx-\ell y)e^{-\varepsilon(x+y)}\,dx\,dy
=
2\int_0^\infty h(u)K_0(4\pi i\sqrt{u j\ell})\,du.
\]
In product/ratio coordinates \(x=\sqrt u e^{r/2}\), \(y=\sqrt u e^{-r/2}\), the saddle is
\[
r_0=\log(\ell/j),\qquad
je^{r/2}+\ell e^{-r/2}
=2\sqrt{j\ell}\cosh((r-r_0)/2).
\]
Thus an integer slope \(\ell/j=s\) is an ordinary interior saddle of the global ratio integral, exactly like any other rational slope. It is a special boundary only after choosing the tree's interval decomposition. Grouping all positive modes by \(R=j\ell\) gives divisor multiplicity \(d(R)\), but loses the parent-product label \(m(F)\), so it does not retain the low/high cutoff.

For a smooth partition of unity \(\{\chi_\nu(r)\}\) subordinate to a finite Farey frontier, the sector transforms
\[
\frac12\int h(u)\int\chi_\nu(r)
e\!\left(-\sqrt u(je^{r/2}+\ell e^{-r/2})\right)\,dr\,du
\]
sum **exactly** to the full Bessel transform. At a rational sector boundary, adjacent cutoffs share the saddle with weights summing to one. This removes the formal need for a separate integer-slope Bessel term.

### 10.3 Updated interpretation

The boundary-spine obstruction is now split cleanly:

- Combinatorially, \(B_s\) is a genuine primal ray and must be assigned once. The exact Farey arithmetic decomposition by reduced slopes is not the same object as the finite spatial rectangles/branch polygons in the Sladkey recursion.
- Analytically, the corresponding integer-frequency ratio is not exceptional. The \(K_0\) transform treats it like every other rational slope; a smooth sector partition apportions its saddle across adjacent cells exactly.
- Algorithmically, the sector partition must still be made compatible with the actual low/high recursion frontier. Its transition layers, finite-cell windows, \(\xi=0\) component, and outer boundary terms must be evaluated with a certified total \(N^{4/15+o(1)}\) cost.

**No telescope or end-to-end speedup is proved yet.** The sector partition identity is exact at the integral level, but we have not constructed the required frontier-adapted cutoffs or bounded their dual transition costs. The remaining main theorem is now: construct those cutoffs from the actual pruned Farey tree and prove the resulting window/zero-mode/edge ledger, while retaining the \(m(F)\le P_*\) versus \(m(F)>P_*\) split.


### 10.4 Exact \(K_2\) kink/density split

For the compact correction \(c(u)=(N-u)_+-\mathbb E[(X-u)_+]\), \(c''=\delta_N-f_X\). Two integrations by parts in the exact positive-quadrant \(K_0\) transform give, for \(R=j\ell\),
\[
\mathcal B_{j,\ell}(c)
=
\frac{1}{2\pi^2R}
\left[
\int_0^\infty u f_X(u)K_2(4\pi i\sqrt{Ru})\,du
-NK_2(4\pi i\sqrt{RN})
\right].
\]
The first term is the size-biased Gevrey smoothing density; the second is the point-mass kink. Its leading asymptotic is
\[
-\frac{N^{3/4}}{4\sqrt2\,\pi^2R^{5/4}}
e(-2\sqrt{RN}-1/8).
\]
The smoothing term has normalized frequency \(H\sqrt{R/N}=\sqrt{R/P}\), so its Gevrey-2 decay becomes power-saving past \(R/P\gg(\log N)^4\).

This is an exact per-positive-mode decomposition. It does not include \(j\ell=0\) axis terms, and grouping modes by \(R=j\ell\) loses the parent-product label \(m(F)\). It therefore sharpens the high-mode formula but does not yet give the truncated high-\(m(F)\) evaluator.


### 10.5 The Farey mediant ray is the shared edge of the child sectors

The exact definitions of leftChild and rightChild in Sladkey/Basic.lean give, for
\[
\theta_1=a_1/b_1,\quad \theta_2=a_2/b_2,\quad
\theta_3=(a_1+a_2)/(b_1+b_2),
\]
the interval split
\[
(\theta_2,\theta_1)
=(\theta_2,\theta_3)\ \dot\cup\ \{\theta_3\}\ \dot\cup\ (\theta_3,\theta_1).
\]
The primal ray \(x/y=\theta_3\) consists of \((x,y)=g(a_1+a_2,b_1+b_2)\), with product \(g^2D(F)\). The positive-frequency dual pair \((j,\ell)=g(b_1+b_2,a_1+a_2)\) has its ratio saddle at \(r_0=\log\theta_3\), exactly the common angular endpoint of the two child sectors.

For the integer boundary,
\[
B_s.\mathrm{leftChild}=B_{s+1},\qquad
B_s.\mathrm{rightChild}=\operatorname{rootS}(s-1).
\]
Thus its mediant ray \(x/y=s\) is the shared edge between adjacent unit root sectors after the boundary spine is expanded. This clarifies the telescope: the ray is a lattice edge term; its dual saddle is the pair of endpoint half-saddles in the two adjacent sector integrals. Summing a frontier should cancel internal *oriented edge terms*, leaving only root and cutoff-frontier terms.

This is the correct local theorem target: a rational-cone Poisson formula for each finite Farey sector, with exact edge weights and the finite rectangle clipping carried through. The full-plane Fresnel and positive-quadrant \(K_0/K_2\) kernels give the interior transform, but not the finite-cone edge formula. The slope-label decomposition in section 9 is not itself the finite spatial partition used by the recursion, and must not be substituted for that missing theorem.


### 10.6 The canonical Farey cone and the Lean node chart differ by an integral Gram map

With \(U_F=\begin{pmatrix}a_1&a_2\\b_1&b_2\end{pmatrix}\in SL_2(\mathbb Z)\), write \((x,y)^T=U_F(m,n)^T\). The Lean node chart is \((t,s)^T=U_F^T(x,y)^T\), hence
\[
(t,s)^T=G_F(m,n)^T,\qquad G_F=U_F^TU_F,\qquad \det G_F=1.
\]
The actual local node rectangle is exactly the parallelogram in cone coordinates cut out by the two affine inequalities on the rows of \(G_F\). The product is \(Q_F^+(m,n)=p m^2+Kmn+q n^2\).

The child basis changes are
\[
U_{F_L}=U_F\begin{pmatrix}1&1\\0&1\end{pmatrix},
\qquad
U_{F_R}=U_F\begin{pmatrix}1&0\\1&1\end{pmatrix}.
\]
They induce node-chart shears \((t_L,s_L)=(t,t+s)\), \((t_R,s_R)=(t+s,s)\), and cone-coordinate changes \((m_L,n_L)=(m-n,n)\) for \(m>n\), \((m_R,n_R)=(m,n-m)\) for \(n>m\). These are precisely the child coordinates and offset shifts in Node.child1/Node.child2.

**Updated finite-cell target:** write the actual node correction as a smooth-windowed \(h(Q_F^+(m,n))\) on the \(G_F\)-parallelogram, apply lattice Poisson in \((m,n)\), and retain the diagonal \(m=n\) plus the four clipped parallelogram edges. The full-plane Fresnel transform is exact; the zero mode and finite-window edge transforms, and their sum over the actual pruned frontier, remain open.


### 10.7 High integer boundary as one tail cone and one shorter initial strip

Let \(Q=\lfloor P_*\rfloor\). The boundary node \(B_{Q+2}\) has cone interval \((Q+1,\infty)\). Its first positive child is \(\operatorname{rootS}(Q+1)\) with smaller product \(Q+1>P_*\); all descendants remain above the cutoff. All its boundary descendants \(B_s\) have \(D(B_s)=s>P_*\). The only integer rays outside that tail cone are \(s\le Q+1\), and each such ray has at most one dilation \(g\) in the support band \(x_-<g^2s<x_+\), since the gap between consecutive \(g^2s\) values exceeds the \(O(H)\) window width. Thus the low boundary segment costs \(O(P_*\operatorname{polylog}N)\).

Put \(q=Q+1\), \(Y=\lfloor\sqrt{x_-/q}\rfloor\). For the compact correction support \(x_-<xy<x_+\), the tail cone \(x/y>q\) is exactly
\[
\sum_{x/y>q}c(xy)
=
\sum_{y\le Y}\sum_{x\ge1}c(xy)
+\sum_{x>q(Y+1)}c(x(Y+1)).
\]
The second, transition row has \(O((\log N)^2)\) summands because
\[
\sqrt{x_+/q}-\sqrt{x_-/q}
\ll H/\sqrt{Nq}
\asymp N^{-1/5}(\log N)^{-2}<1,
\]
and \(Y\asymp H/(\sqrt C\log^2N)\). This is a work count; the transition row should be retained exactly, not treated as an \(O(\log^2N)\) value error.

### 10.8 Exact Bernoulli identity for the shorter high-boundary strip

For \(c(u)=(N-u)_+-\mathbb E[(X-u)_+]\), \(\mathbb E X=N\), one has
\[
\widehat c(0)=-\operatorname{Var}(X)/2,\qquad
\widehat c(\xi)=\frac{\widehat f_X(\xi)-e(-N\xi)}{4\pi^2\xi^2}\quad(\xi\ne0).
\]
Poisson summation in the long coordinate, for each \(y\ge1\), gives the exact formula
\[
\sum_{x\ge1}c(xy)
=
-\frac{\operatorname{Var}(X)}{2y}
+\frac y2\left(
\mathbb E B_2(\{X/y\})-B_2(\{N/y\})
\right).
\]
Summing to \(Y\) separates the shorter initial strip into an explicit variance-harmonic term, a Gevrey-smoothed Bernoulli term, and the algebraic kink:
\[
\mathcal S_Y(c)
=-\frac{\operatorname{Var}(X)}2\mathcal H_Y
+\frac12\sum_{y\le Y}y\,\mathbb E B_2(\{X/y\})
-\frac12\sum_{y\le Y}y\,B_2(\{N/y\}).
\]
Since \(H/Y\asymp\sqrt C(\log N)^2\), the uniform Gevrey-2 bound makes the smoothed Bernoulli sum \(O(N^{-B_0})\) for any fixed \(B_0\), on increasing \(C\). Thus the high boundary contribution is exactly the truncated reciprocal-Weyl/Bernoulli sum
\[
-\frac12\sum_{y\le Y}y B_2(\{N/y\})
=
-\frac1{2\pi^2}\sum_{a\ge1}\frac{\operatorname{Re}W_a(N;Y)}{a^2}
\]
plus the explicitly retained transition row and the variance-harmonic term, with a power-saving smooth-density error.

**Interpretation:** the integer boundary is no longer an independent analytic obstruction. Its high tail is the same truncated initial-strip problem at \(Y\asymp H/\log^2N\); its smooth-density part is negligible, and the only unresolved term is the algebraic Bernoulli kink. This is an exact reduction, not an \(N^{4/15+o(1)}\) evaluator: the truncated reciprocal-Weyl sum still needs joint cancellation/fast evaluation, and the cellwise cone-window transform still needs a certified operation/bit-cost ledger.


### 10.9 Exact truncated-Riesz reduction of the high boundary cone

The shorter strip \(\mathcal S_Y(c)=\sum_{y\le Y}\sum_{x\ge1}c(xy)\) satisfies
\[
\mathcal S_Y(c)
=
\mathcal R_Y(N)
-\frac{N^2+\operatorname{Var}(X)}2\,\mathcal H_Y
+\frac{NY}{2}
-\frac{Y(Y+1)}{24}
+\frac12\sum_{y\le Y}y\,\mathbb E B_2(\{X/y\}),
\]
where
\[
\mathcal R_Y(N)=\sum_{y\le Y}\sum_{x\le N/y}(N-xy).
\]
At \(Y\asymp H/(\sqrt C\log^2N)\), Gevrey-2 decay makes the final smoothed Bernoulli term \(O(N^{-B_0})\) for any fixed \(B_0\), after increasing \(C\). The high boundary cone contribution is this exact expression plus the explicit transition row \(T_{\rm tr}\), which has \(O(\log^2N)\) summands but is not discarded as an \(O(\log^2N)\)-sized value.

Equivalently, the remaining kink term is
\[
-\frac12\sum_{y\le Y}yB_2(\{N/y\})
=
-\frac1{2\pi^2}\sum_{a\ge1}\frac{\operatorname{Re}W_a(N;Y)}{a^2}.
\]
This is an exact truncated first-Riesz/reciprocal-Weyl object. The boundary problem has therefore been reduced to the same partial Riesz evaluator as the initial strip; there is no independent integer-boundary Bessel family left. The cutoff \(Y=N^{2/5-o(1)}\) is still too long for direct evaluation, so this does not yet yield \(N^{4/15+o(1)}\).


### 10.10 Exact finite product-band Poisson window

The smooth node window of section 14 can be multiplied by a second smooth integer-exact cutoff in \(Q_F^+(m,n)\). For real support endpoints \(x_-<x_+\), let \(A=\lfloor x_-\rfloor+1\), \(B=\lceil x_+\rceil-1\), and put
\[
W_{N;A,B}(m,n)=W_N(m,n)\rho_{A,B}(Q_F^+(m,n)).
\]
At integer \((m,n)\), this is exactly the indicator of: positive cone coordinates, the finite Lean node rectangle, and the product support band. Hence for any polynomial \(P\), the finite clipped cell sum is exactly
\[
\sum_{r,s\in\mathbb Z}\int_{\mathbb R^2}
W_{N;A,B}(m,n)P(Q_F^+(m,n))e(-rm-sn)\,dm\,dn.
\]
This is ordinary two-dimensional Poisson summation for a compactly supported \(C^\infty\) function. No half-open convention is left at the rectangle or product endpoints. The full-plane Fresnel transform gives the interior kernel away from zero frequency; the finite-window convolution, \(\xi=0\) component and total high-frequency edge-tail cost remain open.

### 10.11 The high integer boundary is a truncated first Riesz mean

For the boundary tail \(B_{Q+2}\), set \(q=Q+1\) and \(Y=\lfloor\sqrt{x_-/q}\rfloor\). Its compact correction is exactly
\[
\sum_{x/y>q}c(xy)
=
\mathcal S_Y(c)+T_{\rm tr},
\]
where \(\mathcal S_Y(c)=\sum_{y\le Y}\sum_{x\ge1}c(xy)\) and the transition row \(T_{\rm tr}\) has \(O(\log^2N)\) summands, retained exactly. The row count follows from
\[
\sqrt{x_+/q}-\sqrt{x_-/q}\ll H/\sqrt{Nq}\asymp N^{-1/5}(\log N)^{-2}<1.
\]

Poisson summation in \(x\), using \(c''=\delta_N-f_X\), yields
\[
\mathcal S_Y(c)
=
-\frac{\operatorname{Var}(X)}2\mathcal H_Y
+\frac12\sum_{y\le Y}y\,\mathbb E B_2(\{X/y\})
-\frac12\sum_{y\le Y}y\,B_2(\{N/y\}).
\]
The smooth-density Bernoulli term is \(O(N^{-B_0})\) for any fixed \(B_0\) because \(H/Y\asymp\sqrt C\log^2N\) and the density is uniformly Gevrey-2. The exact Bernoulli identity then gives
\[
\mathcal S_Y(c)
=
\mathcal R_Y(N)
-\frac{N^2+\operatorname{Var}(X)}2\mathcal H_Y
+\frac{NY}{2}-\frac{Y(Y+1)}{24}
+O(N^{-B_0}),
\]
where \(\mathcal R_Y(N)=\sum_{y\le Y}\sum_{x\le N/y}(N-xy)\). Thus the high integer boundary is the truncated first Riesz mean at \(Y\asymp H/\log^2N=N^{2/5-o(1)}\), plus an explicit transition row and elementary terms. This is a precise reduction, not a complexity improvement; direct evaluation is still too expensive, and the truncated Bernoulli/reciprocal-Weyl sum needs genuine cancellation or a joint fast evaluator.


The truncated Riesz object is the existing weighted initial-column primitive:
\[
\operatorname{weightedS1}(N,Y+1)=\mathcal R_Y(N)+D_Y(N),
\qquad D_Y(N)=\sum_{y\le Y}\lfloor N/y\rfloor.
\]
So the boundary analysis has reduced to evaluating the same finite initial-column quantity already represented in WeightedTop.lean, together with its floor sum. The outstanding complexity question is unchanged: no \(N^{4/15+o(1)}\) evaluator for this truncated initial strip has been obtained.


### 10.12 Joint reciprocal-Weyl dual and finite-cell zero/edge ledger

A dyadic B-process in \(y\) for \(W_a(N;Y)\) gives the stationary phase
\[
\frac{aN}{y}+ky,\qquad y_*=\sqrt{\frac{aN}{k}},
\qquad \phi(y_*)=2\sqrt{aNk}.
\]
The weighted stationary amplitude is
\[
\frac{y_*}{\sqrt{\phi''(y_*)}}
=\frac{(aN)^{3/4}}{\sqrt2\,k^{5/4}}.
\]
After multiplying by \(a^{-2}\), the pair enters through \(m=ak\). The resulting principal dual sum has coefficient
\[
D_{X,A}(m)=\sum_{\substack{a\mid m\\a\le A}}
\omega\!\left(\frac{a}{X}\sqrt{\frac Nm}\right),
\]
a divisor count in \(X\sqrt{m/N}\lesssim a\lesssim2X\sqrt{m/N}\). At the low-curvature cutoff \(A\asymp X^3/N\), its range reaches \(m\asymp X^4/N\asymp N^{3/5-o(1)}\), so this first B-process is a structural reindexing, not yet a \(4/15\) evaluator. The certified absolute-tail cutoff is much larger: \(A_{\rm tail}\asymp Y^{3/2+o(1)}=N^{3/5+o(1)}\), while the small-curvature B-process only reaches \(A_0\asymp X^3/N=N^{1/5+o(1)}\). The intervening range \(A_0<a\le A_{\rm tail}\) remains untreated and requires a separate large-curvature or short-sum estimate.

The \(a\)-tail also admits the rational-period bound
\[
\left|\sum_{a>A}\frac{e(aN/y)}{a^2}\right|
\ll
\begin{cases}
q_y/A^2,&q_y=y/(N,y)\ge2,\\
1/A,&q_y=1.
\end{cases}
\]
Summing with weight \(y\) gives
\[
|T_A(N;Y)|\ll Y^3/A^2+Y\tau(N)/A.
\]
Thus fixed absolute precision needs only \(A=Y^{3/2+o(1)}\) for a discarded Fourier tail, improving the trivial \(Y^2/A\) estimate, but this still does not make direct double summation competitive.

For the finite cell, setting \(t=m/n\), \(u=Q_F^+(m,n)\), and
\[
q_F(t)=pt^2+Kt+q=(a_1t+a_2)(b_1t+b_2)
\]
gives the exact Jacobian \(dm\,dn=du\,dt/(2q_F(t))\). Hence the zero spatial mode is the one-dimensional coarea integral
\[
\frac12\int P(u)\int_0^\infty
\frac{W_F(t\sqrt{u/q_F(t)},\sqrt{u/q_F(t)})}{q_F(t)}\,dt\,du.
\]
In the unimodular product coordinates \((x,y)=U_F(m,n)\), the two null lines of the dual form \(Q_F^*=\gamma\delta\) are one-dimensional lattice axes. Their finite-window coefficients reduce by \(u=xy\) to one-dimensional Fourier integrals
\[
\int e(-\ell y)\frac1y\int
\widetilde W_F(u/y,y)P(u)\,du\,dy.
\]
These formulae isolate the zero/null-axis cost from the bulk Fresnel modes.

The mean \(M=\int c=-\operatorname{Var}(X)/2\) can be removed by a smooth reference \(c_{\rm ref}(u)=M H^{-1}\phi((u-N)/H)\), \(\int\phi=1\). Then \(h=c-c_{\rm ref}\) has \(\widehat h(0)=0\), so \(\widehat h(\xi)=O(|\xi|)\) and \(\widehat h(\xi)/|\xi|\in L^1\); the residual Fresnel kernel no longer has a nonintegrable \(\xi=0\) amplitude. The reference's zero and null-axis modes remain assigned to the finite-window coarea/slice integrals.

Finally, a symmetric step with \(\sigma(t)+\sigma(-t)=1\) yields complementary smooth child selectors \(\sigma(m-n)\) and \(\sigma(n-m)\). The common diagonal receives one half from each child both on the lattice and in the continuous integral. This removes the abstract Farey mediant edge exactly, provided the actual clipped child windows are matched pullbacks; the node offsets, outer parallelogram edges, and \(m=P_*\) frontier still need their own ledger.

The detailed derivations, including the Gevrey Fourier-tail certificate and the remaining aggregate scale condition, are in the new joint reciprocal-Weyl/window-cost note. No \(N^{4/15+o(1)}\) total-cost bound is claimed.


### 10.13 Smooth-window null-axis sum for the high boundary cone

The null-axis slice must retain the positive-coordinate smooth window; without it, the continuous slice has a spurious \(1/y\) singularity at \(y=0\). For \(B_{Q+2}\), \(q_0=Q+1\), and product coordinates \(x=m+q_0n,\ y=n\), the actual slice is
\[
\mathscr A(y)=\rho_+(y)\int_{\mathbb R}\rho_+(x-q_0y)c(xy)\,dx
=\frac{\rho_+(y)}y\int_0^\infty
\rho_+(u/y-q_0y)c(u)\,du.
\]
Let \(r_\alpha(C)\) solve \(q_0r^2+\alpha r=C\), and take
\(Y_-=\lfloor r_{3/4}(x_-)\rfloor\). Then \(\mathscr A(y)=M/y\) at integers \(1\le y\le Y_-\), while it vanishes at integers \(y\ge Y_-+2\), provided
\[
r_{1/4}(x_+)-r_{3/4}(x_-)<1.
\]
More precisely, the root gap is \(O((x_+-x_-)/\sqrt{q_0x_-}+1/q_0)\), which is less than one at the stated scales. This follows from \(x_+-x_-=O(H)\), \(x_-\asymp N\), and \(q_0\asymp(N/H^2)\log^4N\). The sole possible transition sample is the explicit smooth integral at \(Y_-+1\). Since the slice is compactly supported and smooth, 1D Poisson gives the \((\gamma=0)\) null-axis subfamily as \(M\mathcal H_{Y_-}+\mathscr A(Y_-+1)\), \(M=-\operatorname{Var}(X)/2\). This continuous transition slice is not the discrete primal transition row \(T_{\rm tr}\). The opposite null axis \((\gamma,\delta)=(\ell,0)\) has its own one-dimensional slice and is not evaluated by this harmonic argument; neither are the non-null reciprocal-Weyl modes.


### 10.14 The opposite high-boundary null axis has a short-edge / harmonic / EM formula

For the other null axis of \(B_{Q+2}\), put
\[
\mathscr B(x)=\int_{\mathbb R}\rho_+(x-q_0y)\rho_+(y)c(xy)\,dy
=\frac1x\int_A^B c(u)\rho_+(x-q_0u/x)\rho_+(u/x)\,du.
\]
Let
\[
\lambda_\eta(C)=\frac{\eta+\sqrt{\eta^2+4q_0C}}2,\quad
L=\lceil\lambda_{3/4}(B)\rceil,\quad
K=\lfloor4A/3\rfloor.
\]
The lower transition contains only
\[
O\!\left(1+\sqrt{q_0}(\sqrt B-\sqrt A)\right)
=O(\log^2N)
\]
integer values of \(x\). For \(L\le x\le K\), both cutoffs equal one and \(\mathscr B(x)=M/x\). For \(x\ge K+1\), the cone cutoff is one and
\[
F_K(x)=x^{-1}\int_A^B c(u)\rho_+(u/x)\,du.
\]
Euler--Maclaurin applies to this smooth scale-\(N\) tail. Its endpoint derivatives are exactly
\(F_K^{(r)}(K)=(-1)^r r!M/K^{r+1}\), and the remainder after \(p\) terms is bounded by
\[
O\!\left(\|c\|_1(Cp^2/N)^{2p}\right).
\]
The tail integral is
\[
I_K=M(C_\rho+\log(4/(3K)))+\int c(u)\log u\,du,
\quad C_\rho=\int_{1/4}^{3/4}\rho_+(z)\,dz/z.
\]
For the correction \(c(u)=(N-u)_+-\mathbb E(X-u)_+\), the log moment is
\[
\int c(u)\log u\,du=L(N)-\mathbb E L(X),\quad
L(t)=\tfrac12t^2\log t-\tfrac34t^2.
\]
Thus the second null-axis family is reduced to \(O(\log^2N)\) edge slices, a harmonic block, \(O(\log N)\) endpoint corrections, and one smooth expectation. The finite-precision quadrature cost and frontier sum remain to be certified; the non-null modes are untouched.


### 10.15 Moment and quadrature simplifications for the opposite null axis

The log moment in the opposite-axis formula is
\[
\int c(u)\log u\,du=L(N)-\mathbb E L(X),
\quad L(t)=\tfrac12t^2\log t-\tfrac34t^2.
\]
For \(X=N+HZ\), \(\mathbb EZ=0\), \(|Z|\le1\), this is
\[
M\log N-\frac{H^3}{6N}\mathbb EZ^3
+O(H^4/N^2),
\quad M=-\tfrac12H^2\mathbb EZ^2.
\]
The absolute remainder is at most \(H^4/[24(N-H)^2]\), hence \(O(N^{-2/5})\) at the selected \(H\)-scale. In the symmetric-bump case the cubic term vanishes.

For each lower-edge integer \(x\), the remaining integral (5.15) becomes under
\(v=x-q_0u/x\)
\[
\mathscr B(x)=q_0^{-1}\int_{x-q_0B/x}^{x-q_0A/x}
c(x(x-v)/q_0)\rho_+(v)\,dv.
\]
Its interval length is \(O(\sqrt C\log^2N)\). Splitting at the transported hinge \(v_N(x)=x-q_0N/x\) leaves Gevrey-two pieces with polylogarithmic scale. This makes the \(O(\log^2N)\) lower-edge slices suitable for polylogarithmic quadrature, subject to explicit derivative constants and a summed precision ledger.
 The same splitting gives \(O(\log^2N)\) quadrature nodes per edge slice and \(O(\log^4N)\) nodes in total for the \(O(\log^2N)\) lower-edge samples, assuming the fixed bump's Gevrey constants are uniform.

### 10.16 Non-null high-cone bulk: restricted divisor transform and self-duality

In product coordinates, the high-cone positive frequencies obey \(\ell>q_0j\). The point-mass kink coefficient has leading size
\[
N^{3/4}(j\ell)^{-5/4}e(-2\sqrt{Nj\ell}-1/8).
\]
Grouping \(m=j\ell\) produces the restricted divisor coefficient
\[
D_{q_0}(m)=\#\{j\mid m:m\ge q_0j^2+j\},
\]
with exact prefix
\[
\sum_{m\le X}D_{q_0}(m)
=\sum_{j\le(\sqrt{1+4q_0X}-1)/(2q_0)}
\left(\lfloor X/j\rfloor-q_0j\right)_+.
\]
The corresponding Dirichlet series is
\[
\sum_mD_{q_0}(m)m^{-s}
=\sum_{j\ge1}j^{-s}\zeta(s,q_0j+1),\qquad\Re s>1.
\]

The absolute kink tail above \(m>R_0\) is
\[
O\!\left(N^{3/4}R_0^{-1/4}
(1+\log(R_0/q_0))\right);
\]
hence the Gevrey smoothing cutoff cannot truncate the kink. The formal second B-process in \(\ell\), applied to phase \(2\sqrt{Nak}\), has saddle \(k_*=aN/h^2\) and, after the outer coefficient, amplitude \(\sqrt2\,h/a^2\). But it is low-curvature uniformly over \(h\lesssim Y\) only when \(a\gg Y^3/N\), whereas the first B-process in \(y\) is low-curvature when \(a\ll Y^3/N\). The two curvature parameters are reciprocal at the transition scale. Thus their stationary formulas formally invert one another, but there is no asymptotic range in which both standard B-processes can be applied successively; the transition \(a\asymp Y^3/N\) and the complementary high-curvature portions remain unresolved.

A two-variable Poisson phase \(2\sqrt{Nak}-ra-sk\) has stationary set iff \(rs=N\), \(k/a=r/s\), but its Hessian determinant is zero. The high-cone exact rays correspond to divisors \(s\mid N\), \(s\le\sqrt{N/q_0}\). Non-divisor pairs with \(|N-rs|\le s/2\) are still near-resonant, so the exact divisor rays do not exhaust the dual. Boundary terms and the rank-one clean stationary set remain.

The non-null target is therefore the restricted-divisor square-root sum above, not an independently shorter Bessel sum. No \(4/15\) evaluator has been obtained.


For the cone-coordinate saddle, writing \(\ell=q_0j+d\), one has
\[
m_*=\sqrt{N/(j\ell)}\,d,\qquad n_*=\sqrt{N/(j\ell)}\,j.
\]
Hence for \(j\ell=o(N)\) both saddle coordinates are large and the unwindowed \(K_2\) kernel supplies the interior stationary contribution (subject to a uniform nonstationary-complement estimate). At \(j\ell\gg N\), a thin family with \(d\lesssim\sqrt{j\ell/N}\) has \(m_*=O(1)\) and feels the cone-edge cutoff; it must be kept as a separate window-edge family. The restricted-divisor Bessel sum is only the interior bulk model, not yet the full finite-cone Fourier coefficient. The half-line cutoff \\(\\ell\\ge q_0a+1\\) also produces a lower-endpoint term; (3.3) is only the interior stationary contribution. That endpoint is the cone-edge family and is not included in the formal inverse calculation.

A two-variable Poisson phase \(2\sqrt{Nak}-ra-sk\) has stationary set iff \(rs=N\), \(k/a=r/s\), but its Hessian determinant is zero. The high-cone exact rays correspond to divisors \(s\mid N\), \(s\le\sqrt{N/q_0}\). Non-divisor pairs with \(|N-rs|\le s/2\) are still near-resonant, so the exact divisor rays do not exhaust the dual. Boundary terms and the rank-one clean stationary set remain.

The non-null target is therefore the restricted-divisor square-root sum above, not an independently shorter Bessel sum. No \(4/15\) evaluator has been obtained.


For the cone-coordinate saddle, writing \(\ell=q_0j+d\), one has
\[
m_*=\sqrt{N/(j\ell)}\,d,\qquad n_*=\sqrt{N/(j\ell)}\,j.
\]
Hence for \(j\ell=o(N)\) both saddle coordinates are large and the unwindowed \(K_2\) kernel supplies the interior stationary contribution (subject to a uniform nonstationary-complement estimate). At \(j\ell\gg N\), a thin family with \(d\lesssim\sqrt{j\ell/N}\) has \(m_*=O(1)\) and feels the cone-edge cutoff; it must be kept as a separate window-edge family. The restricted-divisor Bessel sum is only the interior bulk model, not yet the full finite-cone Fourier coefficient.


The same return map is visible directly in the cone offset \(d=\ell-q_0j\). For fixed \(j\gg A_0:=\sqrt N/q_0^{3/2}=Y^3/N\), the \(d\)-phase has curvature at most \(A_0/(2j)\). Its B-process saddle is \(d_*=j(N/h^2-q_0)\), its phase is \(j(N/h+q_0h)\), and its weighted amplitude is \(\sqrt2\,h/j^2\). Since \(q_0h\in\mathbb Z\), the exponential reduces to \(e(jN/h)\), the high-\(j\) tail of the original Bernoulli Fourier series. The endpoint \(d\ge1\) must be retained when \(d_*<1\); the transition \(j\asymp A_0\) is the unresolved order-one-curvature layer.


### 10.18 Incomplete Fresnel profile for the sharp-cone transition

For \(\ell>q_0j\), \(R=j\ell\), and
\(\delta=\tfrac12\log(\ell/(q_0j))\), the sharp-cone Fourier kernel is exactly
\[
J_\delta(u)=\int_{-\delta}^{\infty}
e(-2\sqrt{uR}\cosh v)\,dv
=K_0(4\pi i\sqrt{uR})
+\int_0^\delta e^{-4\pi i\sqrt{uR}\cosh v}\,dv.
\]
With \(\eta=\delta(uR)^{1/4}\), its bounded-\(\eta\) asymptotic is
\[
J_\delta(u)=2K_0(4\pi i\sqrt{uR})\,
\mathfrak q(\eta)+O((uR)^{-3/4}),
\quad
\mathfrak q(\eta)=\frac12\left(1+2\sqrt2e(1/8)
\int_0^\eta e(-s^2)\,ds\right).
\]
The incomplete twice-primitive has the same leading multiplier on the full \(K_2\) kink contribution, with relative \(O((uR)^{-1/2})\) WKB correction modulo affine terms.

Writing \(d=\ell-q_0j\), \(Y=\sqrt{N/q_0}\), \(A_0=Y/q_0=\sqrt N/q_0^{3/2}\), the transition range is \(j\ge A_0d^2\), where
\[
\eta_N=\frac d2\sqrt{A_0/j}\left(1+O((Yd)^{-1})\right).
\]
The absolute tail for \(d>D\) is \(O(q_0/D^2)\); for \(d\le D\), the tail \(j>Y_1\) is \(O((D/\sqrt{q_0})(Y/Y_1)^{3/2})\). Fixed large multiples \(D\asymp\sqrt{q_0}\), \(Y_1\asymp Y\) retain only \(O(\sqrt{q_0})=N^{1/10+o(1)}\) rows.

In each row set \(w=d\sqrt{A_0/j}\in[0,1]\). After factoring the linear oscillation
\(e(-2j\sqrt{Nq_0}-d\sqrt{N/q_0})\), the remaining amplitude is analytic in \(w\) on a fixed complex neighborhood of \([0,1]\), uniformly in \(d\). Its Taylor expansion leaves moments
\[
\sum_{L\le j\le U}j^{-s}e(-j\theta),
\quad s=5/2+r/2,\quad
\theta\in[-1/2,1/2].
\]
Oscillatory Euler--Maclaurin has remainder
\[
O\!\left(L^{1-s}(1/2+Cp/L)^{2p}\right)
\]
for \(s=5/2+O(p)\), \(L\ge A_0\gg p^2\). The integral terms are incomplete gamma functions; the \(\theta=0\) case is elementary. Taking Taylor and Euler--Maclaurin orders \(O(\log N)\) makes the summed approximation error \(O(N^{-B})\) for fixed \(B\), conditional on a certified incomplete-gamma evaluator. This gives a candidate \(N^{1/10+o(1)}\) evaluator for the **sharp-cone angular transition band only**.

The incomplete-primitive remainder, the difference from the actual smooth spatial window, and the interior restricted-divisor bulk remain open. This is not a \(4/15\) theorem.


### 10.20 Exact weightedS1 bridge for the restricted-divisor prefix

For
\[
J= \left\lfloor\frac{\sqrt{1+4q_0X}-1}{2q_0}\right\rfloor,
\quad
\mathcal R_J(X)=\sum_{j\le J}\sum_{k\le X/j}(X-jk),
\quad
D_J(X)=\sum_{j\le J}\lfloor X/j\rfloor,
\]
one has
\[
\mathcal R_J(X+1)-\mathcal R_J(X)=D_J(X),
\]
and
\[
\operatorname{weightedS1}(X+1,J+1)=\mathcal R_J(X)+D_J(X).
\]
Since \(A_{q_0}(X)=D_J(X)-q_0J(J+1)/2\), the correct exact conversion is
\[
\boxed{
A_{q_0}(X)=
\operatorname{weightedS1}(X+1,J+1)
-\mathcal R_J(X)-\frac{q_0J(J+1)}2.
}
\]
In particular, the correction is one copy of \(\mathcal R_J\), not two. The two equivalent representations (first difference of \(\mathcal R_J\), or weightedS1 minus \(\mathcal R_J\)) are exact; neither by itself yields a fast oscillatory evaluator for the restricted-divisor sum.


### 10.16 The square-root B-process is self-inverting at principal order

For fixed \(a\), the first B-process has dual phase \(2\sqrt{aNk}+1/8\) and amplitude \((aN)^{3/4}k^{-5/4}/\sqrt2\). Poisson summation in \(k\), with dual frequency \(h>0\), has stationary point \(k_*=aN/h^2\). The transformed phase is \(aN/h\), the negative-curvature phase \(-1/8\) cancels \(+1/8\), and the amplitude is exactly \(h\). The cutoff becomes \(\omega(h/X)\). Hence the second B-process reconstructs
\[
\sum_{h\ge1}h\,\omega(h/X)e(aN/h)=W_{a,X}
\]
at principal stationary-phase order. This rules out a naive second B-process as a complexity improvement; a new transform must exploit the moving divisor coefficient or other arithmetic coupling, not just re-transform the square-root phase.


### 10.17 Two-dimensional Poisson exposes degenerate divisor resonances

For the B-process dual phase \(2\sqrt{Nak}\), Poisson in both lattice variables gives critical equations \(r=\sqrt{Nk/a}\), \(s=\sqrt{Na/k}\), hence \(rs=N\). The critical set for an exact divisor pair is the full ray \(k=(r/s)a\), not an isolated saddle; the Hessian is singular. For \(rs\ne N\), the \(t=k/a\) stationary point has residual phase \((N-rs)/s\), so a radial block \(a\asymp U\) cannot resolve products satisfying \(|N-rs|\lesssim s/U\). In the low-curvature range this is a wide near-resonant band. Thus counting the \(\tau(N)\) exact divisor pairs is insufficient; a uniform aggregate bound for the near-resonant radial Fourier transforms is still needed.
 The full \(r\)-sum in the radial Fourier transform is exactly the periodization \(\sum_a f_U(a)e(aN/s)\), by one-dimensional Poisson. Hence unrestricted summation reconstructs the original periodic \(a\)-sum; compression requires a certified near-resonant truncation or a faster evaluation of the periodized values across \(s\).


### 10.21 Divisor sparsity of the two-dimensional Poisson near-resonances

For a radial block \(a\asymp U\), \(U\ge4\), and a dual block \(S\le s<2S\), put \(\delta_s=\|N/s\|_{\mathbb R/\mathbb Z}\). If \(1\le T\le U/4\), every \(s\) with \(\delta_s\le T/U\) determines a unique nearest integer \(r\) and an integer
\[
d=N-rs,\qquad |d|\le 2ST/U,\qquad s\mid N-d.
\]
Therefore
\[
\#\{S\le s<2S:\delta_s\le T/U\}
\ll_\epsilon (1+ST/U)N^\epsilon.
\]
In particular, the dominant band \(U\delta_s\le1\) has only \(O_\epsilon((1+S/U)N^\epsilon)\) pairs. For \(f_U(a)=a^{-2}\chi(a/U)\), smooth compact support gives
\[
|\widehat f_U(\xi)|\ll_M U^{-1}(1+U|\xi|)^{-M}.
\]
Dyadic decomposition in \(U\delta_s\) yields
\[
\sum_{s\asymp S}\sum_r
s\left|\widehat f_U(N/s-r)\right|
\ll_{\epsilon,M}
N^\epsilon(S/U+S^2/U^2)+S^2/U^{M+1}.
\]
This is a count/aggregate estimate, not yet an enumeration algorithm. Listing the sparse set either by scanning \(s\) costs \(S\), or by scanning the short shifts \(d\) requires a fast divisor-enumeration method for \(N-d\), which has not been supplied.

Even granting polylogarithmic listing/evaluation of the dominant resonances, comparison with the first B-process cost \(U^2N/X^2\) gives
\[
\min(U^2N/X^2,X/U),
\]
whose crossover is \(U_c=X/N^{1/3}\) and whose worst-shell cost is \(N^{1/3+o(1)}\) at \(X=N^{2/5-o(1)}\). This misses \(9/28\), \(4/15\), and \(1/5\). The divisor-sparsity lemma is a useful quantitative refinement of the near-resonance obstruction, not a complexity theorem.


### 10.22 Worst-case sharpness of the near-resonance count

For fixed \(s\), the condition \(\|N/s\|\le1/U\) selects \(K_s=2\lfloor s/U\rfloor+1\asymp s/U\) residue classes modulo \(s\). Any interval of \(2S\) consecutive integers contains a complete residue system for every \(s\in[S,2S)\). Hence, with \(R_U(N;S)=\#\{s\in[S,2S):\|N/s\|\le1/U\}\),
\[
\sum_{N\in[N_0+1,N_0+2S]}R_U(N;S)
\gg S^2/U,
\qquad
\max_{N\in[N_0+1,N_0+2S]}R_U(N;S)\gg S/U.
\]
The \(S/U\) term count is thus worst-case sharp in short input intervals. At the balanced scale \(S=X=N^{2/5-o(1)}\), \(U=X/N^{1/3}\), termwise processing necessarily costs \(\Omega(N^{1/3})\) for some inputs. Further progress requires aggregating the shifted-divisor sum, not further sharpening this count.


### 10.23 Near-resonant bulk as weighted hyperbola-prefix moments

For \(f_U(a)=a^{-2}\chi(a/U)\), let \(F(z)=\int t^{-2}\chi(t)e(-zt)\,dt\), so \(\widehat f_U(\xi)=U^{-1}F(U\xi)\). The leading two-dimensional Poisson block satisfies the exact rescaling
\[
\sum_{S\le s<2S}\sum_r s\widehat f_U(N/s-r)
=\frac SU\sum_{s,r}\frac sS
F\!\left(\frac{U(N-rs)}s\right).
\]
With \(D=S/U\), \(w=s/S\), and \(z=(N-rs)/D\), the summand is \(D\,wF(z/w)\). Gevrey-two decay truncates \(|z|\) at \(T=C\log^2N\) with negligible total error. On \(1\le w\le2\), \(|z|\le T\), a bivariate polynomial approximation of polylogarithmic degree gives a polylogarithmic number of monomials \(w^jz^k\).

Define
\[
H_{a,b}(X;S)=
\sum_{\substack{S\le s<2S,\ r\ge1\\sr\le X}}s^ar^b.
\]
Expanding \((N-sr)^k\) shows that the entire leading block is a polylogarithmic linear combination of
\[
H_{j+\ell,\ell}(N+DT;S)-H_{j+\ell,\ell}(N-DT;S),
\]
with integer rounding of the endpoints as in (2.41). This removes the need to list the near-resonant factor pairs, provided a fast evaluator for these coordinate-weighted restricted hyperbola moments is available.

For the sharp unweighted window, if \(2D+1<S\),
\[
\sum_{S\le s<2S}\mathbf1_{\{\exists r:\ |N-rs|\le D\}}
=H_{0,0}(N+D;S)-H_{0,0}(N-D-1;S).
\]
Since \(H_{0,0}(X;S)=\mathcal R_S(X+1)-\mathcal R_S(X)\), the sharp count is a four-term finite difference of the partial first Riesz mean \(\mathcal R_S\). This exact identity proves that divisor enumeration is not necessary in principle for aggregate counts. The smooth weighted block needs the higher \(H_{a,b}\) moments.

The missing algorithmic statement is a uniform \(N^{4/15+o(1)}\) evaluator for \(H_{a,b}(X;S)\) when \(S\asymp N^{2/5}\), \(X=N+O(N^{1/3}\log^2N)\), and \(a,b\) have polylogarithmic size. The existing general-weight/Farey discussion suggests polynomial moments on branch polygons, but it has not yet been shown to cover this factor-size-restricted hyperbola family with polylogarithmic dependence on the degrees. Thus this is a concrete candidate interface, not a proved \(4/15\) algorithm.


### 10.24 The \(4/15\) short-divisor exponent coincidence

Letendre's 2026 theorem on divisors in short intervals, specialized to \(\theta=2/5,\eta=1/3\), has \(\xi=4(\theta-\eta)=4/15\) and gives
\[
D_n(n^{2/5},n^{1/3})
\ll \tau(n)^{11/15}V(n)\log\tau(n)=n^{o(1)}.
\]
This is a pointwise sparsity theorem for a power-aligned divisor interval, not an algorithm for the weighted sum of incidences across \(n=N+O(N^{1/3})\) and the full dyadic factor range \(s\asymp N^{2/5}\). The equal exponent \(4/15\) is suggestive but does not prove the desired complexity. Almost-all short-interval uniformity results likewise do not provide a worst-case guarantee for the fixed input \(N\).



### 10.25 The resonant moment queries fit the polynomial-weight framework

The weighted divisor-prefix moment difference
\[
H_{a,b}(X_+;S)-H_{a,b}(X_--1;S)
\]
is exactly the sum of \(s^ar^b\) over the product band \(X_-\le sr\le X_+\) inside the fixed rectangle
\[
S\le s<2S,\qquad 1\le r\le\lfloor X_+/S\rfloor.
\]
Under a determinant-one Farey chart, \((s,r)\) is a unimodular linear function of the local product coordinates \((x,y)\), so \(s^ar^b\) becomes a bivariate polynomial of degree \(a+b\), and the factor rectangle becomes a polygon cut out by four affine inequalities. Child shears preserve those affine inequalities.

The paired-rectangle identity extends pointwise from weights \(P(xy)\) to arbitrary polynomial weights \(Q(x,y)\). With the same factor window on both sides, its symmetric-difference strips vanish and the desired contribution is exactly the product band in that fixed window. Therefore the weight algebra for \(H_{a,b}\) is already covered by the mixed polynomial moments in notes/old_notes/4-15_polynomial_weight_extension.md; no new high-degree summation identity is needed.

The missing theorem is geometric/algorithmic: clipping the existing branch triangles and terminal strips by the factor-window polygon must have a constant- or polylogarithmic moment decomposition, and the paired branch/mismatch state count must fit \(N^{4/15+o(1)}\). Affine invariance under child shears alone does not prove this total cost.

Using the proof-ledger split inequality (4.1), if \(n_1-n_0\ll N^{1/3}\log^2N\), \(p\le C N^{1/5}\), \(D_0\ge p\), and \(n_0\ge N/2\), then
\[
u(n_1)-u(n_0)
\le1+O(N^{-1/15}\log^2N+N^{-1/6}\log^2N)<2.
\]
The integer split coordinate therefore changes by at most one. The transposed estimate holds for \(q\le CN^{1/5}\). This is a useful low-\(m\) stability lemma for the narrower resonant window, but it does not control all branch-polygon endpoints or prove the paired-tree complexity.


### 10.26 Fixed-dimensional exact evaluation of clipped polynomial moments

A clipped Farey branch/strip piece intersected with the factor window \(S\le s<2S,\ 1\le r\le R\) is a rational polygon in a determinant-one chart, with \(O(1)\) affine inequalities and \(O(\log N)\)-bit coefficients. Its weight \(s^ar^b\) becomes a bivariate polynomial of degree \(a+b\) and coefficient bit length \(O((a+b)\log N)\).

For a bounded rational polygon \(P\subset\mathbb R^2\), compute its short rational generating function \(G_P(z_1,z_2)\) by Barvinok's fixed-dimension algorithm. In a representation with \(R\) denominator rays, choose \(d+1\) integer slopes \(\lambda\) avoiding the at most \(R\) forbidden equations \(a+\lambda b=0\). Under \(z_1=e^t,z_2=e^{\lambda t}\), the coefficient of \(t^k\) is \(1/k!\) times
\[
M_k(\lambda)=\sum_{(u,v)\in P\cap\mathbb Z^2}(u+\lambda v)^k.
\]
Each cone term has pole order at most two. Laurent expansion through degree \(d\), followed by exact cancellation of negative powers, computes \(M_k(\lambda)\) for \(k\le d\). Since
\[
M_k(\lambda)=\sum_{j=0}^k {k\choose j}\lambda^j
\sum_{P\cap\mathbb Z^2}u^{k-j}v^j,
\]
interpolation at \(k+1\) good slopes recovers every mixed moment of total degree at most \(d\). Thus any rational polynomial weight of degree \(d\) can be summed over \(P\cap\mathbb Z^2\) in time polynomial in the polygon input bit size, coefficient bit size, and \(d\). For polylogarithmic parameters this is \(N^{o(1)}\).

This supplies an exact local oracle for every clipped branch/strip/terminal polygon in the factor-window moment decomposition. It closes the local polygon-decomposition/evaluation issue, assuming each branch piece is supplied by its constant-complexity affine inequalities. It does not bound the number of paired states or prove the global \(4/15\) traversal cost.


### 10.27 Conjugate branch-boundary displacement on low spines

On a left smaller-product spine assume \(p\le q\), \(D=p+q+K\le C_DN^{1/3}\), \(p\le C_pN^{1/5}\), \(K^2=4pq+1\), and \(n_0,n_1\asymp N\) with \(n_1-n_0\ll N^{2/5}\log^2N\). For
\[
u(n)=\operatorname{isqrt}(4pn+\lfloor n/D\rfloor),
\]
the existing split-stability lemma gives \(u(n_1)-u(n_0)\le1\). The integer-square-root inequalities imply, for \(t=u(n)+\varepsilon\), \(\varepsilon=0,1\),
\[
t^2-4pn=\frac nD(1+O(N^{-1/15})),
\qquad t^2-4pn\ge n/(2D).
\]
For
\[
Z(t,n)=\frac{Kt-\sqrt{t^2-4pn}}{2p},
\]
one has
\[
\partial_n Z=(t^2-4pn)^{-1/2}\ll\sqrt{D/N},
\]
and
\[
\partial_t Z
=\frac{K-\sqrt{4pD+1}}{2p}
+O\!\left(\frac{D^{3/2}}{\sqrt N}
+\frac1p\sqrt{\frac DN}\right)
=O(1).
\]
The main term is bounded because \(p\le q\), \(D-q=p+K\), and \(K\ge2\sqrt{pq}\); the error is bounded because \(D\ll N^{1/3}\). Therefore
\[
|\lfloor Z(u(n_1)+\varepsilon,n_1)\rfloor
-\lfloor Z(u(n_0)+\varepsilon,n_0)\rfloor|
\ll N^{1/15}\log^2N.
\]
The right-spine case is transposed. If the first one-sided branch/leaf mismatch can be shown to be a union of \(O(1)\) strips of this total thickness, then the mismatch cost per low spine is \(N^{1/15+o(1)}\); multiplying by \(O(P\log P)\) spine heads gives \(N^{4/15+o(1)}\). The mismatch-strip geometry is still an explicit open lemma, not a consequence of boundary displacement alone.


### 10.26 Euclidean root quotient for the restricted divisor moments

For \(X_->4S^2\), every pair \(r,s\) with \(S\le s<2S\) and \(X_-\le rs\le X_+\) satisfies \(r>s\). Put \(q=\lfloor r/s\rfloor\), \(m=r-qs\), \(n=s-m\). Then \(0\le m<s\), \(n\ge1\), and
\[
s=m+n,\qquad r=(q+1)m+qn,
\qquad rs=q(m+n)^2+m(m+n).
\]
This is precisely the root Farey form at \(F_q=((q+1,1),(q,1))\), with the Euclidean half-open convention assigning each pair to one root. The weight \(s^ir^j\) becomes the polynomial \((m+n)^i((q+1)m+qn)^j\).

The relevant root indices satisfy
\[
\max\left(1,\left\lfloor X_-/(4S^2)\right\rfloor-1\right)
\le q\le\lfloor X_+/S^2\rfloor,
\]
so there are \(O(X/S^2)\) quotient roots. A direct scan costs \(O(S)\); an optimistic polylog-cost-per-root sweep costs \(O(X/S^2)\). Their minimum balances at \(S=X^{1/3}\) with cost \(X^{1/3}\). For the top block \(S=N^{2/5}\), the quotient count is only \(N^{1/5}\), but the critical block \(S=N^{1/3}\) remains \(N^{1/3}\). A \(4/15\) evaluator therefore needs to aggregate over the critical quotient range, not merely replace divisor enumeration by root enumeration.



### 10.27 The high-cone ratio restriction sharply reduces finite Li tables

For a finite point-kink shell \(X\le j\ell<2X\), \(\ell>q_0j\), the Li row factorization \(a=j,b=\ell\) has \(B\ge q_0a+1\). The fourth Taylor coefficient of \(2\sqrt{N a(B+Kt)}\) satisfies
\[
|\alpha_4|\ll \sqrt N X^{-3/2}(a/B)^2K^4
\le \sqrt N X^{-3/2}q_0^{-2}K^4.
\]
Thus the shell table has size
\[
O(K^6+C_{X,q_0}K^{10}),\qquad
C_{X,q_0}=\min(1,\sqrt N X^{-3/2}q_0^{-2}).
\]
For \(q_0=N^{1/5+o(1)}\) and \(X\ge q_0\), at \(K=X^{1/7}\),
\[
C_{X,q_0}K^4
\le\sqrt N q_0^{-2}X^{-13/14}
\le\sqrt N q_0^{-41/14}
=N^{-3/35+o(1)}<1.
\]
So the table costs \(O(X^{6/7+o(1)})\), matched by the \(O(X/K)\) row-block queries. The curvature condition holds at this length because \(q_0^{53/7}\ge N\). Summing dyadic shells through a finite cutoff \(R\) gives an \(R^{6/7+o(1)}\) finite restricted evaluator; for \(R=q_0\operatorname{polylog}N\), the exponent is \(6/35<4/15\).

This does not evaluate the actual infinite kink sum. Its known absolute tail remains
\[
O\!\left(N^{3/4}R^{-1/4}(1+\log(R/q_0))\right),
\]
which at \(R=q_0\operatorname{polylog}N\) is \(N^{7/10+o(1)}\). Absolute truncation requires \(R\ge N^{3-o(1)}\). The finite restricted Li-table improvement is therefore real but conditional on a new oscillatory tail transformation; the smooth-density component is Gevrey-small, while the point-mass K2 term is not.



### 10.28 The product-cutoff tail returns a complete reciprocal-Bernoulli block

Consider the leading point-kink term
\[
N^{3/4}\sum_{j\ge1}\sum_{\ell\ge qj+1}
(j\ell)^{-5/4}e\!\left(-2\sqrt{Nj\ell}-\frac18\right),
\]
and suppose the finite Li table has evaluated \(j\ell\le M\). For fixed \(j\), the tail begins at
\[
\ell\ge B_j=\max(qj+1,\lfloor M/j\rfloor+1).
\]
Poisson in \(\ell\) with positive dual frequency \(k\) gives phase
\[
\phi_{j,k}(\ell)=-2\sqrt{Nj\ell}+k\ell.
\]
Its saddle is
\[
\ell_*=\frac{Nj}{k^2},\qquad
\phi_{j,k}(\ell_*)=-\frac{Nj}{k},\qquad
\phi_{j,k}''(\ell_*)=\frac{k^3}{2Nj}.
\]
The positive-curvature Gaussian factor \(e(1/8)\) cancels the original \(e(-1/8)\), and the stationary amplitude is exactly
\[
\boxed{
N^{3/4}e(-1/8)(j\ell_*)^{-5/4}
\frac{e(\phi_{j,k}(\ell_*)+1/8)}
{\sqrt{\phi_{j,k}''(\ell_*)}}
=
\sqrt2\,\frac{k}{j^2}e(-Nj/k).
}
\tag{10.28.1}
\]

The saddle lies beyond both tail boundaries when
\[
k<\sqrt{N/q}=:K_q,\qquad
k<j\sqrt{N/M}=:jK_0,\qquad K_0=\sqrt{N/M}.
\]
Assume \(M\ge q\). For any fixed \(0<c<1\), every \(k\le cK_0\) is separated from both lower boundaries uniformly for all \(j\ge1\). Its complete \(j\)-sum is therefore
\[
\boxed{
\sqrt2\sum_{k\le cK_0}k
\sum_{j\ge1}j^{-2}e(-Nj/k)
=
\sqrt2\sum_{k\le cK_0}k\,\operatorname{Li}_2(e(-N/k)).
}
\tag{10.28.2}
\]
Taking the real part and using
\[
\operatorname{Re}\operatorname{Li}_2(e(-x))
=\pi^2B_2(\{x\})
\]
returns
\[
\boxed{
\sqrt2\pi^2\sum_{k\le cK_0}kB_2(\{N/k\}),
}
\tag{10.28.3}
\]
which is precisely a truncated initial-strip reciprocal-Bernoulli sum. Thus the low part of the high-kink tail is not eliminated by the Li transform; it is sent back to the same reciprocal-Weyl problem.

If the finite Li table has cost \(M^{6/7+o(1)}\) and this returned block is processed modewise, the two lengths are
\[
M^{6/7},\qquad K_0=(N/M)^{1/2}.
\]
With \(M=N^\rho\), balancing gives
\[
\frac67\rho=\frac{1-\rho}{2},
\qquad \rho=\frac7{19},
\qquad \beta=\frac6{19}.
\]
Within this two-stage strategy, simultaneous cost \(N^\beta\) requires
\[
\rho\le\frac{7\beta}{6},
\qquad
\rho\ge1-2\beta,
\]
which is feasible only for \(\beta\ge6/19\). This is a barrier for the *finite-Li-table plus modewise returned-block architecture*, not a general lower bound.

For \(k>K_0\), the stationary condition imposes \(j>k/K_0\). The remaining dual region is the reciprocal cone
\[
K_0<k<K_q,\qquad j>k/K_0,
\]
plus the \(O(K_0)\)-wide incomplete-saddle boundary near \(k=K_0\) and the original Poisson endpoint terms at \(\ell=B_j\). No aggregate evaluator for this region is known. This is the next precise high-tail target; repeating the same B-process only recreates the reciprocal sum.


### 10.29 Exact Lean identification and Hiary compatibility check

The leading point-mass kink coefficient is (10.4)
\[
-\frac{N^{3/4}}{4\sqrt2\,\pi^2(j\ell)^{5/4}}
e\!\left(-2\sqrt{Nj\ell}-\frac18\right).
\]
After Poisson in \(\ell\), the stationary amplitude is
\[
\frac{(j\ell_*)^{-5/4}}{\sqrt{\phi''(\ell_*)}}
=\sqrt2\,N^{-3/4}j^{-2}k.
\]
Pairing the same-sign mode with its complex conjugate therefore gives, for the complete-saddle block \(k\le A=\lfloor cK_0\rfloor\),
\[
-\frac1{2\pi^2}
\sum_{k\le A}k\sum_{j\ge1}\frac{\cos(2\pi Nj/k)}{j^2}
=
-\frac12\sum_{k\le A}kB_2(\{N/k\}).
\tag{10.29.1}
\]
The exact Bernoulli-to-Riesz identity is
\[
\sum_{k\le A}kB_2(\{N/k\})
=N^2H_A-NA+\frac{A(A+1)}{12}
-2\mathcal R_A(N),
\]
where
\[
\mathcal R_A(N)=
\sum_{k\le A}\sum_{y\le N/k}(N-ky).
\]
The boundary term \(ky=N\) has zero weight, so this is exactly
\[
\boxed{\mathcal R_A(N)=\operatorname{weightedS1}(N-1,A+1).}
\tag{10.29.2}
\]
Consequently the complete-saddle return (10.29.1) is
\[
-\frac{N^2}{2}H_A+\frac{NA}{2}
-\frac{A(A+1)}{24}
+\operatorname{weightedS1}(N-1,A+1).
\tag{10.29.3}
\]
Thus the high-kink tail reproduces the existing Lean partial initial-column Riesz primitive exactly, with only elementary harmonic/polynomial terms added. This is self-reproduction, not a new fast evaluator. The corresponding floor-sum term in the weight \(N+1-ky\) is
\[
D_A(N)=\sum_{k\le A}\lfloor N/k\rfloor,
\qquad
\operatorname{weightedS1}(N,A+1)
=\operatorname{weightedS1}(N-1,A+1)+D_A(N).
\]

There is also a necessary compatibility check on the proposed finite Li table. Hiary's Theorem 2.2 in arXiv:0711.5005 allows a cubic exponential sum of length \(K\) only when its *raw* cubic coefficient \(c\) satisfies \(c\le K^{\mu-3}\), \(\mu\le1\); hence \(c\le K^{-2}\) is the most permissive case. For the row phase
\[
2\sqrt{Na(B+Kt)},\qquad aB\asymp X,\quad B\ge q_0a,
\]
the cubic Taylor coefficient obeys
\[
|c|\asymp|\beta_3|
\ll \frac{\sqrt N}{q_0^{3/2}X}K^3.
\]
Therefore a direct Hiary call requires
\[
K^5\ll\frac{Xq_0^{3/2}}{\sqrt N}.
\tag{10.29.4}
\]
For \(q_0=N^{1/5}\), \(X=N^{7/19}\), this forces
\[
K\le N^{16/475+o(1)},\qquad
X/K\ge N^{159/475+o(1)}.
\]
At the critical shell \(X=N^{1/3}\), it forces \(K\le N^{2/75+o(1)}\) and \(X/K\ge N^{23/75+o(1)}\).

The quartic coefficient bound in §10.27 controls only the error of the cubic Taylor model. It does not imply the cubic sum satisfies Hiary's small-\(c\) condition. Thus §10.27's \(X^{6/7+o(1)}\) table must be treated as a *separate conjectural custom-table construction*, not as a consequence of Hiary Theorem 2.2. To promote it, one must provide the actual restricted-query interpolation grid, prove the query and preprocessing costs, and account for wrapping of the coefficient surface modulo one. The relation \(\beta_3=2\beta_2^2/\beta_1\) is suggestive but is not itself a table-size proof.

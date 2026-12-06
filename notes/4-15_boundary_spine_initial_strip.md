# The integer boundary spine as the initial-strip interface

## Status

The exact structural picture is now substantially sharper:

1. The primal positive lattice has an exact Farey/ray partition; the positive-frequency Poisson pairs have the same \((F,g)\) labels, with coordinates transposed.
2. In canonical Farey coordinates, the mediant ray is \(m=n\), and the \((F,g)\) dual mode has its full-plane Fresnel saddle exactly on that diagonal.
3. The actual finite Lean node rectangle and product band can be represented by smooth windows that are exact indicators on integer lattice points. This gives an exact finite-cell Poisson identity.
4. The entire high integer boundary \(s>P_*\) is contained in the single tail cone \(B_{\lfloor P_*\rfloor+2}\). Its low boundary segment costs \(O(P_*\operatorname{polylog}N)\).
5. The high tail cone is exactly a shorter initial strip plus one transition row. Poisson summation reduces that strip to a truncated first Riesz mean \(\mathcal R_Y(N)\), plus explicit elementary terms and a Gevrey-small error.

**What is still open:** the finite-window Fresnel convolution has not been given a certified \(N^{4/15+o(1)}\) operation/bit-cost bound, and the remaining truncated Riesz/reciprocal-Weyl kink sum has not been evaluated faster than the existing baseline. The exact identities here do not yet prove \(N^{4/15+o(1)}\) or \(N^{1/5+o(1)}\).

## 1. Exact decomposition of the product lattice by reduced-slope Farey labels

Let \(w:\mathbb N\to\mathbb C\) have finite support. For \(s\ge1\), let \(\mathcal T_s\) denote the positive-root subtree below
\[
\operatorname{rootS}(s)=((s+1,1),(s,1)).
\]
Its Farey mediants are exactly the reduced rationals \(c/b\) in the open interval \((s,s+1)\). For \(F\in\mathcal T_s\), write
\[
D(F)=(a_1+a_2)(b_1+b_2).
\]

For every positive integer pair with \(x>y\), write
\[
g=\gcd(x,y),\qquad x=gc,\qquad y=gb,\qquad (b,c)=1,\quad c>b.
\]
There are exactly two cases.

- If \(c/b=s\in\mathbb Z\), then \(b=1\), \(c=s\ge2\), and the corresponding boundary Farey pair is
  \[
  B_s=((1,0),(s-1,1)),\qquad D(B_s)=s.
  \]
- If \(c/b\notin\mathbb Z\), there is a unique \(s\ge1\) with \(s<c/b<s+1\), and a unique \(F\in\mathcal T_s\) whose mediant is \(c/b\). Since the mediant is
  \[
  \frac{a_1+a_2}{b_1+b_2}=\frac cb,
  \]
  we have the exact identity
  \[
  D(F)=bc.
  \]

In both cases,
\[
xy=g^2bc
\]
is \(g^2D(F)\), or \(g^2D(B_s)\) on the integer boundary. The diagonal \(x=y\) is \(x=y=g\), with product \(g^2\). Reflecting the \(x>y\) half across the diagonal therefore gives the exact identity
\[
\boxed{\displaystyle
\sum_{x,y\ge1}w(xy)
=
\sum_{g\ge1}w(g^2)
+2\sum_{s\ge2}\sum_{g\ge1}w(g^2s)
+2\sum_{s\ge1}\sum_{F\in\mathcal T_s}\sum_{g\ge1}w(g^2D(F)).
}
\tag{1.1}
\]
All sums are finite because \(w\) has finite support.

This is an exact decomposition by primitive slope (ray) labels. It should not be confused with the finite spatial rectangles and branch polygons of the Sladkey recursion: those regions contain many slopes and require a separate local-window identity. The boundary ray \(x=sy\) is a genuine, disjoint part of the lattice; it is not a duplicated endpoint that can simply be discarded.

## 2. The same labels occur in the positive-frequency Poisson formula

In the exact Poisson formula (10.16)–(10.18), a positive-frequency pair is
\[
(j,\ell)\in\mathbb Z_{>0}^2.
\]
Reduce it by its gcd:
\[
g=\gcd(j,\ell),\qquad j=gb,\qquad \ell=gc,\qquad (b,c)=1.
\]
If \(c/b\notin\mathbb Z\), its unique Farey label is the node \(F\in\mathcal T_s\) whose mediant is \(c/b\). If \(c/b=s\in\mathbb Z_{\ge2}\), its label is \(B_s\).

The corresponding primal pair is exactly the transposed pair
\[
(x,y)=(\ell,j)=(gc,gb).
\]
In particular,
\[
\boxed{\quad xy=j\ell=g^2bc=g^2D(F).\quad}
\tag{2.1}
\]
For an integer slope \(c/b=s\), the same formula reads
\[
xy=g^2s=g^2D(B_s).
\]

Thus the correspondence
\[
(x,y)\longleftrightarrow(j,\ell)=(y,x)
\]
is an exact bijection between the off-diagonal primal lattice pairs and the positive-frequency index pairs. After gcd reduction, it is precisely the \((F,g)\) indexing used in the Farey stationary formula, with \(B_s\) for integer slopes.

This strengthens the earlier conclusion \(j\ell=g^2D(F)\): the primal correction cells and the positive-frequency modes are indexed by the same pairs, and their integer products agree exactly.

**Important limitation.** This is an index-set identity, not a cellwise Poisson identity. Poisson summation transforms amplitudes as well as indices. It does not imply that the single primal ray sum \(\sum_g w(g^2D(F))\) equals the corresponding integral in (10.18). Establishing that equality, with its local endpoint terms, is the remaining analytic step.

## 3. Exact high/low partition, including the zero-product spine

For an integer cutoff \(P\ge1\), the arithmetic partition (1.1) splits without overlap into
\[
\begin{aligned}
\mathcal C_{\le P}(w)
={}&\sum_{g\ge1}w(g^2)
+2\sum_{2\le s\le P}\sum_{g\ge1}w(g^2s)\\
&+2\sum_{\substack{s\ge1,\ F\in\mathcal T_s\\m(F)\le P}}
       \sum_{g\ge1}w(g^2D(F)),
\\[2mm]
\mathcal C_{>P}(w)
={}&2\sum_{s>P}\sum_{g\ge1}w(g^2s)
+2\sum_{\substack{F\\m(F)>P}}\sum_{g\ge1}w(g^2D(F)).
\end{aligned}
\tag{3.1}
\]
The second line is the exact complement of the low-\(m\) positive-root forest, with the integer boundary cut separately by \(D(B_s)=s\). In particular, the \(B_s\) family cannot be passed through the positive-\(m\) prefix-antichain injection: \(m(B_s)=0\) for every \(s\).

The tree attachment
\[
B_s.\operatorname{rightChild}=\operatorname{rootS}(s-1)
\]
identifies the boundary ray as the upper endpoint of the rational-slope cell \((s-1,s)\). It gives a clean disjoint partition of primal slopes, but it does not by itself give cancellation between neighboring cells. Such cancellation would have to arise from the **analytic endpoint terms** in a sector-local Poisson formula.

## 4. The integer-boundary cutoff is the initial-strip cutoff

The stationary point of the phase in (10.16),
\[
-\frac{jN}{t}-\ell t,
\]
satisfies
\[
t^2=\frac{jN}{\ell}.
\]
For the integer-boundary label \((j,\ell)=(g,gs)\), this becomes
\[
\boxed{\quad t_s=\sqrt{\frac Ns}.\quad}
\tag{4.1}
\]
Let \(H\) be the initial-column cutoff and \(P=N/H^2\). Then
\[
t_s\le H
\quad\Longleftrightarrow\quad
s\ge P.
\tag{4.2}
\]
More generally, on a dyadic \(t\)-block \(X\le t\le2X\), the integer stationary slopes satisfy
\[
\frac{N}{4X^2}\le s\le\frac{N}{X^2}.
\tag{4.3}
\]
Thus the high integer-slope family is not a separate correction that can be ignored: it is the stationary dual range associated with the initial columns \(x\le H\).

For the enlarged cutoff \(P_*=C P(\log N)^4\), the range \(s>P_*\) has
\[
t_s<\frac{H}{\sqrt C\,(\log N)^2}.
\]
The band \(P\le s\le P_*\), corresponding to \(H/(\sqrt C\log^2N)\le t_s\le H\), is part of the logarithmically enlarged low-side allowance. The boundary cutoff therefore has the same scale interpretation as the positive-\(m\) cutoff.

## 5. The exact truncated Bernoulli identity for the initial strip

Let \(H\in\mathbb N\), and put
\[
D_H(N)=\sum_{x=1}^H\left\lfloor\frac Nx\right\rfloor,\qquad
\mathcal R_H(N)=
\sum_{x=1}^H\sum_{y\le N/x}(N-xy),
\qquad
\mathcal H_H=\sum_{x=1}^H\frac1x.
\]
The initial-strip contribution in WeightedTop.lean, with \(x_{\min}=H+1\), is
\[
S_1(N,H+1)
=\sum_{x=1}^H\sum_{y\le N/x}(N+1-xy).
\]
Consequently,
\[
\boxed{\quad S_1(N,H+1)=\mathcal R_H(N)+D_H(N).\quad}
\tag{5.1}
\]

For \(q_x=\lfloor N/x\rfloor\) and \(\theta_x=\{N/x\}\), the Bernoulli polynomial identity
\[
xB_2(\theta_x)
=\frac{N^2}{x}-N+\frac{x}{6}
-2\sum_{y=1}^{q_x}(N-xy)
\]
is exact. Summing over \(x\le H\) gives
\[
\boxed{\displaystyle
S_1(N,H+1)
=
\frac{N^2}{2}\mathcal H_H
+D_H(N)-\frac{NH}{2}
+\frac{H(H+1)}{24}
-\frac12\sum_{x=1}^H xB_2\!\left(\left\{\frac Nx\right\}\right).
}
\tag{5.2}
\]
Using the absolutely convergent Fourier series for \(B_2\), and
\[
W_a(N;H)=\sum_{x=1}^H x\,e(aN/x),
\]
this is equivalently
\[
\boxed{\displaystyle
S_1(N,H+1)
=
\frac{N^2}{2}\mathcal H_H
+D_H(N)-\frac{NH}{2}
+\frac{H(H+1)}{24}
-\frac{1}{2\pi^2}\sum_{a\ge1}\frac{\operatorname{Re}W_a(N;H)}{a^2}.
}
\tag{5.3}
\]

The key point is the finite cutoff: \(\mathcal R_H(N)\) is the truncated first Riesz mean, not the full \(\mathcal R(N)\). This is the noncircular object left after the low-side root forest is removed. Replacing \(H\) by a cutoff of size \(\sqrt N\) and reflecting the whole half-region recovers the full target-bearing Bernoulli term from the cancellation audit; that is precisely the circular route to avoid.

## 6. What this says about telescoping and the missing theorem

There is now an exact answer to the *combinatorial* part of the boundary question:

- \(B_s\) is the boundary ray \(x=sy\).
- Its right child \(\operatorname{rootS}(s-1)\) covers the adjacent open rational-slope interval \((s-1,s)\).
- Every off-diagonal integer pair belongs to exactly one such boundary ray or one positive-root Farey cell.
- The Poisson positive-frequency pair has the same Farey/dilation label and the same product \(g^2D\), with the coordinates transposed.

Therefore a telescope cannot be obtained by saying the boundary ray is duplicated between neighboring root subtrees. It is not. A telescope remains possible only if the **local Fourier/Poisson endpoint contributions** of adjacent cells cancel after the half-open slope convention is carried through.

The precise remaining analytic task is to derive, for the truncated high-side product domain, a sector-local identity of the form
\[
\text{primal contribution of cell }F
=
\text{its Farey-indexed dual integral}
+\text{explicit local edge terms},
\]
and the corresponding boundary identity for \(B_s\). Then sum over \(m(F)>P_*\) and \(s>P_*\), proving that each edge term is either paired with exactly one neighboring cell or is evaluated within the \(N^{4/15+o(1)}\) budget.

The global formula (10.18) supplies the candidate dual integrals, and (1.1)–(3.1) supply the exact primal partition. What is still missing is the local analytic identity joining them. The complete-line kink formula cannot substitute for it: by the separate cancellation audit, that route inserts the full target with coefficient one.

## 7. Consequence for the \(4/15\) plan

This removes one ambiguity from the proof plan but does not yet close the exponent.

The high-side target is now precisely the truncated initial-strip evaluator (5.3), together with its equivalent Farey-cell decomposition (3.1). The integer boundary is part of that same problem, not a term that can be silently absorbed into the smooth \(N^{1/5+o(1)}\) mode count.

A valid \(4/15\) proof still needs both:
1. an \(N^{4/15+o(1)}\) evaluator for the truncated Bernoulli/floor-sum residual (or an equivalent sector-local dual algorithm); and
2. a certified sector-local Poisson remainder/edge ledger that makes the \((F,g)\) dual representation noncircular.

No end-to-end \(4/15\) complexity theorem is claimed here.


## 8. Exact quadratic-form self-duality in a finite Farey node

The finite-node unimodular map in the main roadmap has a particularly useful exact property. Let
\[
F=((a_1,b_1),(a_2,b_2)),\qquad a_1b_2-a_2b_1=1,
\]
and put
\[
p=a_1b_1,\qquad q=a_2b_2,\qquad K=a_1b_2+a_2b_1.
\]
Use the determinant-one change of lattice coordinates
\[
x=b_2t-b_1s,\qquad y=a_1s-a_2t.
\]
Then
\[
xy=Q_F(t,s):=Kts-qt^2-ps^2.
\]
Writing \(z=(t,s)^T\),
\[
Q_F(z)=\frac12 z^T A_F z,\qquad
A_F=
\begin{pmatrix}
-2q&K\\
K&-2p
\end{pmatrix}.
\]
The Farey determinant identity gives
\[
\det A_F=4pq-K^2=-1.
\]
Thus \(A_F\) is an integral unimodular matrix of signature \((1,1)\), with
\[
A_F^{-1}=
\begin{pmatrix}
2p&K\\
K&2q
\end{pmatrix}.
\]

For a dual frequency vector \(v=(\alpha,\beta)^T\), define the dual quadratic form
\[
Q_F^*(\alpha,\beta)
=\frac12v^TA_F^{-1}v
=p\alpha^2+K\alpha\beta+q\beta^2.
\]
The coefficients factor exactly:
\[
\boxed{\displaystyle
Q_F^*(\alpha,\beta)
=(a_1\alpha+a_2\beta)(b_1\alpha+b_2\beta).
}
\tag{8.1}
\]
Moreover,
\[
(\alpha,\beta)\longmapsto
(u,v)=(a_1\alpha+a_2\beta,\ b_1\alpha+b_2\beta)
\]
is itself an \(SL_2(\mathbb Z)\) bijection of the dual lattice. So the dual quadratic form is again the ordinary product \(uv\), in unimodular integer coordinates.

There is an exact full-plane Fresnel identity behind this. For every real \(\xi\ne0\),
\[
\boxed{\displaystyle
\int_{\mathbb R^2}
e\!\left(\xi Q_F(t,s)-\alpha t-\beta s\right)\,dt\,ds
=
\frac1{|\xi|}
e\!\left(-\frac{Q_F^*(\alpha,\beta)}{\xi}\right).
}
\tag{8.2}
\]
Here the integral is the usual oscillatory Gaussian integral, equivalently defined by Gaussian regularization. To check the constant, the Hessian of the quadratic phase is \(\xi A_F\), whose determinant has absolute value \(\xi^2\); the Gaussian amplitude is therefore \(1/|\xi|\). Its signature is zero, so there is no additional \(e(\pm1/8)\) Gaussian phase. Completing the square gives the phase \(-v^TA_F^{-1}v/(2\xi)=-Q_F^*(v)/\xi\).

Consequently, if \(f\) is the Schwartz function with \(\widehat f\in C_c^\infty(\mathbb R\setminus\{0\})\), then the Fourier transform of \(f\circ Q_F\), interpreted in the **tempered-distribution sense**, is the smooth function
\[
\boxed{\displaystyle
\mathcal F_{(t,s)\to(\alpha,\beta)}[f(Q_F)](\alpha,\beta)
=
\int_{\mathbb R}
\widehat f(\xi)\frac{e(-Q_F^*(\alpha,\beta)/\xi)}{|\xi|}\,d\xi.
}
\tag{8.3}
\]
This is not an ordinary absolutely convergent integral of \(f(Q_F(t,s))\) over the plane: the indefinite quadratic form has null directions along which \(Q_F\) remains bounded. The identity follows by integrating the Fresnel identity (8.2) against \(\widehat f(\xi)\,d\xi\) in the space of tempered distributions. After the dual \(SL_2(\mathbb Z)\) change of variables, the frequency-side quadratic form is again a product. This is a genuine local algebraic self-duality, not an asymptotic resemblance.

### Why this is relevant to the missing cellwise identity

For a finite Sladkey node, the \((t,s)\)-domain is not all of \(\mathbb R^2\): it is a clipped integer rectangle/polygon. Multiplication by its window prevents us from applying (8.2) by itself. The finite-window transform is a convolution of the full-plane kernel with the Fourier transform of the window; its boundary pieces are exactly what must be tracked.

This gives a concrete finite-cell route:

1. Use the exact \(SL_2(\mathbb Z)\) map to put the node's product weight in the quadratic form \(Q_F\).
2. Apply the full-plane Fresnel transform (8.2) to the interior kernel, whose dual is again a product on an integer lattice.
3. Keep the finite-node window as an explicit convolution/edge correction rather than replacing it by the whole plane.
4. Sum adjacent node windows before estimating their shared edges. Their common geometric boundaries should cancel as oriented window boundaries; only root edges and the \(m=P_*\) frontier should survive.
5. Use the existing exact row/column moment formulas for those surviving finite strips.

There is an important singularity: the factor \(1/|\xi|\) in (8.2) is not integrable at \(\xi=0\) for a general compact-bump \(f\). The zero-frequency component must be separated before (8.3) is applied to the actual correction \(c\). It cannot be silently absorbed into the Fresnel integral; it is part of the main/edge ledger.

**Net result.** We now have an exact self-dual kernel for an individual Farey node and an explicit description of why finite cells differ from it. This is a much sharper target for the cellwise theorem: prove the finite-window convolution/edge identity, sum the shared edges across the tree, and isolate the zero mode and the cutoff frontier. The identity (8.2) alone does not prove that these edges cancel or that the resulting dual sum has \(N^{4/15+o(1)}\) cost.


## 9. The positive-quadrant transform is an exact \(K_0\) kernel

The integer-boundary issue becomes cleaner if the local transform is written in product/ratio coordinates before splitting into Farey sectors. Let \(h\) be supported in a compact subinterval of \((0,\infty)\), and for positive integers \(j,\ell\) define the Abel-regularized positive-quadrant transform
\[
\mathcal B_{j,\ell}(h)
=
\lim_{\varepsilon\downarrow0}
\int_0^\infty\!\!\int_0^\infty
h(xy)e(-jx-\ell y)e^{-\varepsilon(x+y)}\,dx\,dy.
\]
The limit is evaluated exactly by setting \(u=xy\) and using the classical Laplace representation
\[
\int_0^\infty x^{-1}e^{-\beta x-\gamma/x}\,dx
=2K_0(2\sqrt{\beta\gamma}),
\qquad \Re\beta,\Re\gamma>0.
\]
Indeed, \(y=u/x\), so
\[
\begin{aligned}
\mathcal B_{j,\ell}(h)
&=
\lim_{\varepsilon\downarrow0}
\int_0^\infty h(u)
\int_0^\infty
x^{-1}
e^{-(\varepsilon+2\pi i j)x-u(\varepsilon+2\pi i\ell)/x}
\,dx\,du\\
&=
\boxed{\displaystyle
2\int_0^\infty h(u)K_0(4\pi i\sqrt{u j\ell})\,du.
}
\end{aligned}
\tag{9.1}
\]
The branch is the limit from \(\varepsilon>0\), so the argument approaches the positive imaginary axis. This fixes the transform and its phase without a stationary-phase approximation.

Now use
\[
x=\sqrt u\,e^{r/2},\qquad y=\sqrt u\,e^{-r/2},
\qquad dx\,dy=\frac12\,du\,dr.
\]
The frequency phase becomes
\[
jx+\ell y
=\sqrt u\bigl(je^{r/2}+\ell e^{-r/2}\bigr).
\]
Its unique stationary point in the ratio variable is
\[
\boxed{r_0=\log(\ell/j),}
\]
and the exact recentering identity is
\[
je^{r/2}+\ell e^{-r/2}
=2\sqrt{j\ell}\cosh\!\left(\frac{r-r_0}{2}\right).
\tag{9.2}
\]
Thus the integer-slope modes \(\ell/j=s\) have \(r_0=\log s\), exactly like every other rational slope. There is no special analytic kernel at an integer slope. It becomes a sector boundary only after we choose to split the ratio axis into the intervals \((s,s+1)\) used by the positive-root forest.

The large-argument expansion of \(K_0\) gives
\[
2K_0(4\pi i\sqrt{uR})
=
\frac{e(-2\sqrt{uR}-1/8)}{\sqrt2\,(uR)^{1/4}}
\left(1+O((uR)^{-1/2})\right).
\tag{9.3}
\]
This recovers the square-root stationary phase and the \(-1/8\) phase shift, but here the exact kernel depends only on the product \(R=j\ell\). Consequently all factorizations \(j\ell=R\)—including the integer-boundary subfamily—are different ratio labels for the same Bessel kernel. Grouping all positive frequencies by \(R\) produces the divisor multiplicity \(d(R)\); it does **not** preserve the low/high split by \(m(F)\), because \(R=g^2D(F)\) while \(m(F)\) distinguishes the parent products.

### 9.1 What this says about the boundary-spine telescope

Equation (9.2) separates the two issues that were previously entangled:

- **Analytically**, an integer slope \(s\) is an ordinary interior saddle in the full ratio variable \(r\). The positive-quadrant Bessel transform (9.1) treats it identically to a nonintegral rational slope.
- **Combinatorially**, \(s\) is the common endpoint of the open slope intervals \((s-1,s)\) and \((s,s+1)\), and the primal lattice ray \(x=sy\) is a separate set represented by \(B_s\). It must be assigned once in a sector decomposition.

Thus there is no missing integer-slope Bessel term in the global positive-quadrant transform. The boundary spine is needed only to make a disjoint arithmetic partition and to impose the low/high cutoff. A local sector partition with a smooth partition of unity can assign the saddle at \(r_0=\log s\) once, instead of trying to force it through the positive-\(m\) antichain injection. The price is an explicit transition/overlap term and the need to preserve the \(m(F)\) cutoff in the sector weights.

The product-only \(K_0\) kernel is therefore a useful common transform for all Farey labels, but it is not yet a fast evaluator: grouping by \(R=j\ell\) collapses the ratio label and with it the parent-product cutoff. The next finite-cell theorem must retain a smooth sector weight (or an equivalent cell window) while controlling its transition and edge terms.

A natural exact formulation is a smooth partition of unity \(\{\chi_\nu(r)\}_{\nu\in\mathcal F}\) subordinate to the slope intervals of a finite Farey frontier:
\[
\chi_\nu(r)\ge0,\qquad \sum_{\nu\in\mathcal F}\chi_\nu(r)=1
\]
on the ratio range meeting the support. Define the sector transform by
\[
\mathcal B_{j,\ell}^{(\nu)}(h)
=\frac12\int_0^\infty h(u)\int_{\mathbb R}
\chi_\nu(r)e\!\left(-\sqrt u(je^{r/2}+\ell e^{-r/2})\right)\,dr\,du.
\]
Then, with the same Abel convention,
\[
\boxed{\quad
\sum_{\nu\in\mathcal F}\mathcal B_{j,\ell}^{(\nu)}(h)
=\mathcal B_{j,\ell}(h).
\quad}
\tag{9.4}
\]
This is exact, not stationary phase. At a rational boundary slope \(\ell/j=s\), the saddle \(r_0=\log s\) is apportioned among the adjacent sector cutoffs by their values at \(r_0\); those values sum to one. There is no leftover boundary saddle to add separately.

The open algorithmic theorem is to choose the \(\chi_\nu\) from the actual low/high Farey frontier so that: (i) low-sector pieces are evaluated by the surviving local recursion; (ii) high-sector pieces have the \(N^{4/15+o(1)}\) dual cost; and (iii) the transition layers where the cutoffs vary, plus the finitely many root/frontier edges, have a certified total cost within the same budget. The partition identity (9.4) removes the *formal double-counting problem* at integer slopes; it does not yet prove these three cost statements.


**Net gain.** The integer-boundary family is no longer an analytically exceptional dual problem. It is an ordinary ratio saddle in the exact \(K_0\) transform, with a special *combinatorial* label \(B_s\). This points toward solving the remaining boundary problem by a smooth partition of unity in ratio, not by evaluating a separate integer-slope Bessel family.


## 10. The kink/density split is an exact \(K_2\) identity

For the compact correction
\[
c(u)=(N-u)_+-\int_{-1}^1\eta(v)(X(v)-u)_+\,dv,
\qquad X(v)=(s+Lv)^2,\qquad \mathbb E X=N,
\]
its distributional second derivative is
\[
c''=\delta_N-f_X,
\]
where \(f_X\) is the density of \(X\). The \(K_0\) transform in (9.1) can therefore be integrated by parts twice in the product variable.

For \(R=j\ell\), set \(a=4\pi i\sqrt R\) and
\[
\Phi_R(u)=\frac{4u}{a^2}K_2(a\sqrt u)
=-\frac{u}{4\pi^2R}K_2(4\pi i\sqrt{Ru}).
\]
The Bessel derivative identity
\[
\frac{d}{dz}\bigl(z^2K_2(z)\bigr)=-z^2K_1(z)
\]
gives
\[
\Phi_R'(u)=-\frac{2\sqrt u}{a}K_1(a\sqrt u),
\qquad \Phi_R''(u)=K_0(a\sqrt u).
\]
Since \(c\) is compactly supported, distributional integration by parts has no boundary terms:
\[
\begin{aligned}
\mathcal B_{j,\ell}(c)
&=2\int_0^\infty c(u)K_0(4\pi i\sqrt{Ru})\,du\\
&=2\langle c'',\Phi_R\rangle\\
&=\boxed{\displaystyle
\frac{1}{2\pi^2R}
\left[
\int_0^\infty u f_X(u)K_2(4\pi i\sqrt{Ru})\,du
-NK_2(4\pi i\sqrt{RN})
\right].
}
\end{aligned}
\tag{10.1}
\]
All terms use the same Abel branch as (9.1). Equivalently, with the size-biased probability density
\[
\rho_1(u)=\frac{u f_X(u)}{N},
\qquad \int_0^\infty\rho_1(u)\,du=1,
\]
this is
\[
\boxed{\displaystyle
\mathcal B_{j,\ell}(c)
=\frac{N}{2\pi^2R}
\left[
\int_0^\infty \rho_1(u)K_2(4\pi i\sqrt{Ru})\,du
-K_2(4\pi i\sqrt{RN})
\right].
}
\tag{10.2}
\]
The normalization follows from \(\int u f_X(u)\,du=\mathbb E X=N\).

This is the exact separation wanted in the high-frequency analysis: a smooth average of \(K_2\) against a Gevrey density, minus the point-mass kink at \(N\). The pushforward/size-biased density remains uniformly Gevrey-2 under the same parameter assumptions as \(\rho\), because multiplication by the analytic factor \(u/N\) preserves those bounds on the compact support.

For \(RN\to\infty\),
\[
K_2(4\pi i\sqrt{RN})
=
\frac{e(-2\sqrt{RN}-1/8)}
{2\sqrt2\,(RN)^{1/4}}
\left(1+O((RN)^{-1/2})\right),
\]
so the explicit kink piece in (10.1) has leading size
\[
-\frac{N^{3/4}}{4\sqrt2\,\pi^2R^{5/4}}\,
e(-2\sqrt{RN}-1/8).
\tag{10.3}
\]
The smoothing-density term has the same Bessel phase averaged over a window of width \(H\). Its normalized frequency is
\[
H\sqrt{\frac RN}=\sqrt{\frac RP},
\qquad P=\frac N{H^2},
\]
so Gevrey-2 decay predicts power saving once \(R/P\) exceeds a sufficiently large multiple of \((\log N)^4\). This recovers the previously derived stationary multiplier, now from an exact Bessel identity.

**Important limitation.** Formula (10.1) is a positive-frequency, positive-quadrant transform. It does not include the zero/axis frequencies \(j\ell=0\), where the \(K_0\) representation is singular and separate boundary terms are required. Nor does grouping by \(R=j\ell\) preserve the Farey parent-product cutoff \(m(F)\). It is an exact per-mode kink/density split, not yet a fast evaluator for the truncated high-\(m(F)\) family.


## 11. Every Farey mode is the edge between its two child sectors

The slope geometry in the Lean definitions gives an exact interpretation of the ray label \(F\). Write
\[
\theta_1=\frac{a_1}{b_1},\qquad
\theta_2=\frac{a_2}{b_2},\qquad
\theta_3=\frac{a_1+a_2}{b_1+b_2},
\]
with \(\theta_1>\theta_2\), as follows from \(a_1b_2-a_2b_1=1\). The parent Farey interval is
\[
I_F=(\theta_2,\theta_1).
\]
By the actual left/right child definitions in Sladkey/Basic.lean,
\[
F.\mathrm{leftChild}=((a_1,b_1),(a_1+a_2,b_1+b_2)),
\]
\[
F.\mathrm{rightChild}=((a_1+a_2,b_1+b_2),(a_2,b_2)).
\]
Thus their intervals are
\[
I_{F_L}=(\theta_3,\theta_1),\qquad
I_{F_R}=(\theta_2,\theta_3),
\]
and
\[
\boxed{I_F=I_{F_R}\ \dot\cup\ \{\theta_3\}\ \dot\cup\ I_{F_L}.}
\tag{11.1}
\]
The mediant is reduced: any common divisor of \(a_1+a_2\) and \(b_1+b_2\) divides
\(a_1(b_1+b_2)-b_1(a_1+a_2)=1\).

Consequently, for the primal product lattice, the points with slope \(x/y=\theta_3\) are exactly
\[
(x,y)=g(a_1+a_2,b_1+b_2),\qquad g\ge1,
\]
and their products are \(g^2D(F)\). They are precisely the **shared edge ray** between the two child slope sectors. The left and right child cones contain the strict intervals on either side; the ray itself is assigned to the parent label \(F\).

This is also the location of the dual saddle. For the positive-frequency pair
\[
(j,\ell)=g(b_1+b_2,a_1+a_2),
\]
the ratio stationary point from (9.2) is
\[
r_0=\log\frac{\ell}{j}=\log\theta_3.
\]
It lies at the common angular endpoint of the two child sectors. In a sector-local Poisson transform, the two child integrals each see an endpoint stationary point; their half-saddle contributions combine to the full \(K_0\) saddle. The primal edge ray is the corresponding lattice-boundary term in the local cone Poisson formula.

### 11.1 The integer spine is the same edge mechanism at the root boundary

For
\[
B_s=((1,0),(s-1,1)),
\]
the mediant is \(s/1\), and the exact child definitions give
\[
B_s.\mathrm{leftChild}=B_{s+1},\qquad
B_s.\mathrm{rightChild}=\operatorname{rootS}(s-1).
\]
Their slope intervals are
\[
(s,\infty)\quad\text{and}\quad(s-1,s),
\]
with shared boundary \(s\). The next boundary node \(B_{s+1}\) attaches \(\operatorname{rootS}(s)\) on the interval \((s,s+1)\). Thus the primal ray \(x=sy\) is exactly the common edge between the adjacent unit root sectors \((s-1,s)\) and \((s,s+1)\), after the intervening boundary-spine continuation is expanded.

This resolves the *geometric* part of the boundary-spine question: \(B_s\) is not a second bulk family that should be counted independently of the adjacent sectors. It is their common edge label. It does **not** mean its lattice sum vanishes; it means a local Poisson formula must include that edge term once, and the dual saddle is split across the two adjacent sector integrals.

### 11.2 The local identity now has a concrete form

For a parent cone \(I_F\), a correct local formula must have the schematic form
\[
\mathrm{LatticeSum}(I_F)
=
\mathrm{DualIntegral}(I_F)
+\mathrm{EdgeTerm}(\theta_2)
+\mathrm{EdgeTerm}(\theta_1),
\]
with a consistent half-open convention. Subtracting the two child formulas from the parent formula isolates the shared mediant edge:
\[
\mathrm{RaySum}(\theta_3)
=
\mathrm{EdgeTerm}_{F_L}(\theta_3)
+\mathrm{EdgeTerm}_{F_R}(\theta_3)
+\text{any finite-window correction}.
\]
The two dual endpoint saddles are the analytic counterparts of the same ray. When summing over a frontier, internal edge terms should cancel in oriented pairs; only the root boundary and the low/high cutoff frontier should remain.

This is the precise telescoping mechanism to prove. It is stronger and more accurate than trying to identify the ray sum with a full-plane Bessel integral term by term. The missing theorem is now a **rational-cone Poisson formula with finite rectangle clipping**, including exact endpoint weights, for the quadratic form \(Q_F\). The \(SL_2(\mathbb Z)\) Fresnel identity and the \(K_0\) kernel supply its interior transform; the finite cone/rectangle edges and the \(\xi=0\) contribution remain to be evaluated.

No high-side complexity bound is claimed until those edge terms are summed over the actual pruned frontier and shown to fit \(N^{4/15+o(1)}\).


## 12. Canonical cone coordinates make the mediant edge the diagonal

The Farey vectors themselves form an integer basis. Put
\[
U_F=
\begin{pmatrix}
a_1&a_2\\
b_1&b_2
\end{pmatrix},
\qquad \det U_F=1.
\]
Every integer point in the open slope cone \(I_F=(a_2/b_2,a_1/b_1)\) therefore has a unique representation
\[
\binom{x}{y}=U_F\binom{m}{n}
=
\binom{a_1m+a_2n}{b_1m+b_2n},
\qquad m,n\in\mathbb Z_{>0}.
\tag{12.1}
\]
Conversely, every positive \(m,n\) gives a lattice point in that cone. In these canonical cone coordinates the product is
\[
\boxed{\displaystyle
Q_F^+(m,n)=xy
=p\,m^2+Kmn+q\,n^2.
}
\tag{12.2}
\]
The mediant slope is attained exactly when \(m=n\):
\[
\frac{a_1m+a_2n}{b_1m+b_2n}
=\frac{a_1+a_2}{b_1+b_2}
\quad\Longleftrightarrow\quad m=n.
\]
Thus the two child cones and the boundary ray are literally
\[
m>n,\qquad n>m,\qquad m=n.
\]

The child substitutions are unimodular and exact:
\[
(m,n)=(r+s,s)\quad(r,s\ge1)
\]
parametrizes the left-child cone, while
\[
(m,n)=(r,r+s)\quad(r,s\ge1)
\]
parametrizes the right-child cone. The corresponding basis matrices are
\[
U_{F_L}=U_F
\begin{pmatrix}1&1\\0&1\end{pmatrix},
\qquad
U_{F_R}=U_F
\begin{pmatrix}1&0\\1&1\end{pmatrix}.
\]
Therefore, for every finitely supported product weight \(h\), there is the exact local recursion
\[
\boxed{\displaystyle
\sum_{m,n\ge1}h(Q_F^+(m,n))
=
\sum_{r,s\ge1}h(Q_{F_L}^+(r,s))
+\sum_{r,s\ge1}h(Q_{F_R}^+(r,s))
+\sum_{g\ge1}h(g^2D(F)).
}
\tag{12.3}
\]
No asymptotics or divisor estimates are used. The final term is precisely the diagonal \(m=n=g\), i.e. the mediant ray.

For the boundary node \(B_s=((1,0),(s-1,1))\), this basis is
\[
U_{B_s}=\begin{pmatrix}1&s-1\\0&1\end{pmatrix},
\qquad
Q_{B_s}^+(m,n)=n(m+(s-1)n).
\]
Its diagonal \(m=n=g\) is \((x,y)=(sg,g)\), with product \(s g^2\). Its two strict sides are \(m>n\), the cone of \(B_{s+1}\), and \(n>m\), the cone of \(\operatorname{rootS}(s-1)\). This gives the integer boundary-spine split as the same diagonal decomposition as every positive Farey node.

### 12.1 The Fresnel dual is exactly the inverse cone form

The Hessian matrix of \(Q_F^+\) is
\[
A_F^+=
\begin{pmatrix}2p&K\\K&2q\end{pmatrix},
\qquad \det A_F^+=4pq-K^2=-1.
\]
Its inverse is
\[
(A_F^+)^{-1}
=
\begin{pmatrix}-2q&K\\K&-2p\end{pmatrix}.
\]
Consequently the dual quadratic form is
\[
\begin{aligned}
(Q_F^+)^*(\alpha,\beta)
&=-q\alpha^2+K\alpha\beta-p\beta^2\\
&=(b_2\alpha-b_1\beta)(a_1\beta-a_2\alpha).
\end{aligned}
\tag{12.4}
\]
The map
\[
(\alpha,\beta)\longmapsto
(X,Y)=(b_2\alpha-b_1\beta,\ a_1\beta-a_2\alpha)
\]
has determinant \(a_1b_2-a_2b_1=1\). Hence the dual quadratic form is again an ordinary product on a unimodular integer lattice. This is exactly the \(Q_F\) form of §8: the finite-cell coordinate map used by the Lean recursion is the dual coordinate chart for the canonical Farey cone basis.

The full-plane Fresnel identity for \(Q_F^+\) is therefore
\[
\int_{\mathbb R^2}^{\rm osc}
e\!\left(\xi Q_F^+(m,n)-\alpha m-\beta n\right)\,dm\,dn
=
\frac1{|\xi|}
e\!\left(-\frac{(Q_F^+)^*(\alpha,\beta)}{\xi}\right).
\tag{12.5}
\]
Again, this is an identity for the full-plane oscillatory kernel, not yet the positive-cone/finite-rectangle transform.

**Why this is the right local starting point.** Equation (12.3) isolates the exact primal edge term before any Fourier transform. Equation (12.5) gives the exact interior dual kernel in the same coordinates. The missing rational-cone Poisson theorem must connect them: it must transform the positive-quadrant cone \(m,n>0\), retain the diagonal \(m=n\) as an explicit lattice edge, and then include the finite rectangle clipping from the actual Sladkey node. When two child cones are summed, their oriented common-edge corrections must combine to the parent diagonal term in (12.3). This is now an explicit algebraic identity to target, not an informal expectation of telescoping.


## 13. The canonical cone chart is exactly the Lean node chart followed by a Gram map

The canonical cone coordinates \((m,n)\) of §12 and the local coordinates used in the Lean recursion are related by an exact integral Gram matrix. Let
\[
U_F=
\begin{pmatrix}a_1&a_2\\b_1&b_2\end{pmatrix},
\qquad
\binom{x}{y}=U_F\binom{m}{n}.
\]
The node chart in Recursion.lean is
\[
t=a_1x+b_1y,\qquad s=a_2x+b_2y,
\]
i.e. \((t,s)^T=U_F^T(x,y)^T\). Hence
\[
\binom ts=G_F\binom mn,\qquad
G_F=U_F^TU_F
=
\begin{pmatrix}
a_1^2+b_1^2&a_1a_2+b_1b_2\\
a_1a_2+b_1b_2&a_2^2+b_2^2
\end{pmatrix}.
\tag{13.1}
\]
This is a positive-definite integral matrix with
\[
\boxed{\det G_F=(a_1b_2-a_2b_1)^2=1.}
\tag{13.2}
\]
Thus the integer node chart and the canonical cone chart are related by another exact \(GL_2(\mathbb Z)\) bijection. In particular, the finite node rectangle
\[
c_1+1\le t\le c_1+w,\qquad
c_2+1\le s\le c_2+h
\]
is, in cone coordinates, the explicit clipped parallelogram
\[
\begin{aligned}
c_1+1&\le (a_1^2+b_1^2)m+(a_1a_2+b_1b_2)n\le c_1+w,\\
c_2+1&\le (a_1a_2+b_1b_2)m+(a_2^2+b_2^2)n\le c_2+h,
\end{aligned}
\tag{13.3}
\]
intersected with \(m,n\ge1\). The product is the simple quadratic \(Q_F^+(m,n)\) from (12.2).

The child charts are exactly the elementary shears. From the Farey child definitions,
\[
U_{F_L}=U_F
\begin{pmatrix}1&1\\0&1\end{pmatrix},
\qquad
U_{F_R}=U_F
\begin{pmatrix}1&0\\1&1\end{pmatrix}.
\]
Taking transposes gives the node-coordinate relations
\[
\boxed{
(t_L,s_L)=(t,t+s),\qquad
(t_R,s_R)=(t+s,s).
}
\tag{13.4}
\]
In canonical cone coordinates, the inverse shears are
\[
\boxed{
(m_L,n_L)=(m-n,n)\quad(m>n),\qquad
(m_R,n_R)=(m,n-m)\quad(n>m).
}
\tag{13.5}
\]
These are exactly the two substitutions used in the proof of (12.3). They are also the structural coordinate changes behind Node.child1 and Node.child2; their extra offset shifts and dimension truncations encode the finite clipping by the tangent/strip boundaries.

### Consequence for the finite-cell dual theorem

The actual finite Sladkey cell is therefore not an arbitrary polygon in unrelated coordinates. It is the parallelogram (13.3) in the canonical positive Farey cone, with the same two shear maps at every branch. This gives a concrete order for the missing proof:

1. Express the local correction as \(h(Q_F^+(m,n))\) on the clipped parallelogram (13.3).
2. Apply a smooth exact lattice window to that parallelogram and Poisson-sum in \((m,n)\).
3. Use the determinant-\(-1\) Fresnel kernel (12.5) for the interior dual transform.
4. Split the positive cone along \(m=n\). The diagonal is the exact ray term in (12.3); the two sides are the two child charts (13.5).
5. Carry the four parallelogram edges and the diagonal edge through the transform. On summing over a prefix-free frontier, internal oriented edges should cancel; root edges and the \(m=P_*\) cutoff edges remain.

Steps 1 and the coordinate changes in steps 4–5 are exact algebra. Step 2 is exact after choosing a smooth window that takes the correct values on lattice points. The unresolved analytic work is step 3 with the \(\xi=0\) component, and the quantitative summation/cancellation of the finite-window edge transforms in step 5. This is the explicit finite-cell interface the earlier abstract “cellwise dual identity” was missing.


## 14. An exact smooth lattice window for each finite Lean node

The finite rectangle can be encoded by a smooth compactly supported function without changing a single lattice value. Choose one fixed smooth step \(\sigma:\mathbb R\to[0,1]\) satisfying
\[
\sigma(t)=0\quad(t\le-1/4),\qquad
\sigma(t)=1\quad(t\ge1/4).
\]
For integers \(A\le B\), define
\[
\rho_{A,B}(t)=\sigma(t-A+1/2)\sigma(B+1/2-t),
\qquad
\rho_+(t)=\sigma(t-1/2).
\]
Then on integer arguments,
\[
\rho_{A,B}(k)=1_{A\le k\le B},\qquad
\rho_+(k)=1_{k\ge1}.
\tag{14.1}
\]

For a Lean node \(N=(w,h,c_1,c_2,F)\), let
\[
G_F=
\begin{pmatrix}A&C\\C&B\end{pmatrix}
=U_F^TU_F,
\]
where \(A=a_1^2+b_1^2\), \(B=a_2^2+b_2^2\), and \(C=a_1a_2+b_1b_2\). In canonical cone coordinates \(z=(m,n)\), write \(t=Am+Cn\), \(s=Cm+Bn\). Define the smooth window
\[
\boxed{\displaystyle
W_N(m,n)=
\rho_+(m)\rho_+(n)\,
\rho_{c_1+1,c_1+w}(Am+Cn)\,
\rho_{c_2+1,c_2+h}(Cm+Bn).
}
\tag{14.2}
\]
It is compactly supported because \(G_F\) is invertible and the last two factors confine \(G_Fz\) to a bounded rectangle. By (14.1), at every integer pair \((m,n)\), \(W_N(m,n)\) is exactly the indicator that \(m,n\ge1\) and that the corresponding Lean coordinates satisfy
\[
c_1+1\le t\le c_1+w,\qquad c_2+1\le s\le c_2+h.
\]
Since \(H_N(u,v)=Q_F^+(m,n)\) under the exact integer coordinate changes, for every polynomial \(P\)
\[
\boxed{\displaystyle
\sum_{\substack{1\le u\le w,\ 1\le v\le h\\
\text{corresponding }m,n\ge1}}
P(H_N(u,v))
=
\sum_{(m,n)\in\mathbb Z^2}
W_N(m,n)P(Q_F^+(m,n)).
}
\tag{14.3}
\]
The positivity condition can be omitted when it is already part of the node's region certificate; keeping it explicit makes the coordinate identity unconditional.

The summand on the right is \(C_c^\infty(\mathbb R^2)\). Hence ordinary two-dimensional Poisson summation gives the **exact finite-node identity**
\[
\boxed{\displaystyle
\sum_{(m,n)\in\mathbb Z^2}W_N(m,n)P(Q_F^+(m,n))
=
\sum_{(r,s)\in\mathbb Z^2}
\int_{\mathbb R^2}
W_N(m,n)P(Q_F^+(m,n))e(-rm-sn)\,dm\,dn.
}
\tag{14.4}
\]
Both sides converge absolutely. No convention about half-weighting integer rectangle edges is needed: the smooth window has the exact desired values at every lattice point.

For a smooth product weight \(h\), the same construction gives
\[
\widehat{W_N(h\circ Q_F^+)}
=
\widehat W_N * \mathcal F(h\circ Q_F^+)
\tag{14.5}
\]
as a convolution of a Schwartz function with a tempered distribution. Away from zero product-frequency, the full-plane transform is given by the Fresnel kernel (12.5). If instead one extends the integration only over the full positive Farey cone and removes the finite rectangle window, the corresponding integral can be changed back by \((x,y)=U_F(m,n)\) to the positive-quadrant \(K_0\) transform (9.1), with the frequency pair transformed by \(U_F^{-T}\). The finite window is still an additional convolution/edge factor; it must not be replaced by the unwindowed Bessel integral.

**What is now exact:** the node's integer rectangle, its positive-cone restriction, the polynomial/product weight, and its Poisson representation (14.4). The low-frequency component around \(\xi=0\) must still be isolated before inserting the \(1/|\xi|\) Fresnel factor; the high-frequency convolution and its finite-window edge tails still need a total cost bound. But the finite-cell identity itself no longer has an unspecified boundary convention.


## 15. The \((F,g)\) dual mode has its Fresnel saddle exactly on the mediant diagonal

This is the exact bridge between the Farey labels in the Poisson formula and the edge decomposition in §12.

Let \(F\) have mediant
\[
(a_3,b_3)=(a_1+a_2,b_1+b_2),
\]
and take its positive-frequency mode with dilation \(g\):
\[
(j,\ell)=(g b_3,g a_3).
\tag{15.1}
\]
In the canonical cone basis, the Fourier frequency is
\[
\nu=U_F^T(j,\ell)^T
=g\binom{a_1b_3+b_1a_3}{a_2b_3+b_2a_3}
=g\binom{2p+K}{K+2q}.
\]
But
\[
A_F^+=\begin{pmatrix}2p&K\\K&2q\end{pmatrix},
\]
so this is the exact identity
\[
\boxed{\nu=g A_F^+\binom11.}
\tag{15.2}
\]
Consequently,
\[
\boxed{
(Q_F^+)^*(\nu)
=\frac12\nu^T(A_F^+)^{-1}\nu
=g^2D(F).
}
\tag{15.3}
\]
This is the same \(g^2D(F)\) that labels the primal mediant ray.

More explicitly, consider the full-plane Fresnel phase
\[
\Phi(m,n)=\xi Q_F^+(m,n)-\nu_1m-\nu_2n.
\]
Its stationary equation is
\[
\xi A_F^+\binom mn=\nu.
\]
Using (15.2), for \(\xi>0\) the unique stationary point is
\[
\boxed{\quad (m_*,n_*)=(g/\xi,g/\xi).\quad}
\tag{15.4}
\]
It lies exactly on the diagonal \(m=n\), the common edge of the two child cones. At the saddle,
\[
\Phi(m_*,n_*)=-\frac{g^2D(F)}{\xi},
\]
which is exactly the Fresnel phase in (15.3). The Hessian is \(\xi A_F^+\), with determinant \(-\xi^2\) and signature zero, so the full-plane stationary factor is \(1/|\xi|\), with no extra signature phase.

For \(\xi<0\), the stationary point is on the negative diagonal \(m=n<0\), outside the positive Farey cone. Thus the positive-cone saddle is the \(\xi>0\) contribution. In local coordinates tangent/normal to the diagonal, the tangential quadratic coefficient is
\[
\frac12(1,1)A_F^+(1,1)^T=D(F)>0.
\]
Completing the square in the tangential variable leaves an even one-dimensional quadratic phase in the normal variable. Therefore, when the amplitude is locally constant at the saddle, each one-sided child cone contributes one half of the full Fresnel stationary factor; the two halves add to the full mode.

For the integer boundary \(B_s\), \(p=0,q=s-1,K=1\), \(a_3=s,b_3=1\), and
\[
(j,\ell)=(g,gs),\qquad
\nu=g(1,2s-1)=gA_{B_s}^+(1,1).
\]
Its saddle is again \((m,n)=(g/\xi,g/\xi)\), on the same diagonal. There is no exceptional analytic formula for the zero-product spine.

**This is the precise cellwise stationary identity sought earlier:** the dual frequency with Farey label \((F,g)\) has exactly the stationary point on the primal boundary ray \(m=n\) whose product is \(g^2D(F)\). The left/right child sectors split this saddle into endpoint halves, while the primal lattice assigns the diagonal ray to the parent \(F\).

What remains is now sharply localized: prove the *finite-window* rational-cone Poisson formula for the clipped parallelogram (13.3)/(14.2), including the diagonal edge term, the outer cone edges, and the \(\xi=0\) component. The full-plane Fresnel calculation and the saddle location are exact; the finite-window edge transforms and their total operation/bit cost are not yet bounded.


## 16. The high integer spine is one Farey cone after a short direct boundary segment

Let \(P_*\) be the enlarged low/high product cutoff and put
\[
Q=\lfloor P_*\rfloor.
\]
The boundary nodes satisfy
\[
B_s=((1,0),(s-1,1)),\qquad
I_{B_s}=(s-1,\infty),\qquad
B_s.\mathrm{leftChild}=B_{s+1},\quad
B_s.\mathrm{rightChild}=\operatorname{rootS}(s-1).
\]
Therefore
\[
I_{B_{Q+2}}=(Q+1,\infty)
\]
is a single Farey cone containing **all** slopes strictly larger than \(Q+1\), including every remaining integer slope \(s\ge Q+2\) and every nonintegral slope in the unit sectors above it.

Every positive-product descendant in this cone is high-side: its first positive child is \(\operatorname{rootS}(Q+1)\), whose smaller product is \(Q+1>P_*\), and the smaller product is nondecreasing down the tree. Every zero-product boundary descendant \(B_s\) in the cone has \(D(B_s)=s\ge Q+2>P_*\). Thus the entire cone \(B_{Q+2}\) has the desired high-scale parameter for the Gevrey multiplier, with no separate integer-slope family to evaluate mode by mode.

The remaining boundary rays are \(B_s\) with \(1\le s\le Q+1\). They can be evaluated directly at low cost because the correction is supported in a product interval of width \(O(H)\) around \(N\), while consecutive values \(g^2s\) are separated by more than this width.

Indeed, if \(g^2s>N-H\), then
\[
(g+1)^2s-g^2s=(2g+1)s
>2\sqrt{s(N-H)}
\ge2\sqrt{N-H}.
\]
For \(H=\lfloor N^{2/5}\rfloor\), we have \(2H+1<2\sqrt{N-H}\) for all sufficiently large \(N\). Hence each fixed \(s\) has **at most one** integer \(g\ge1\) with
\[
g^2s\in[N-H,N+H+1].
\]
The candidate \(g\) is found by one integer-square-root/division calculation and checked exactly. Consequently, the boundary rays \(s\le Q+1\) cost
\[
O(Q\,\operatorname{polylog}N)=N^{1/5+o(1)}
\]
bit operations.

The global high-side slope region can therefore be organized as:
- the finitely many cut cones \(I_F\) with \(m(F)>P_*\) arising inside the root sectors \(1\le s\le Q\); and
- the single tail cone \(I_{B_{Q+2}}=(Q+1,\infty)\).

These cones are disjoint as open slope regions. The finite boundary rays between them are assigned once by the direct \(B_s\) segment or by the corresponding parent edge convention. This gives a clean geometric high-side partition and removes the need for a separate fast evaluator of the infinite integer-boundary spine.

**What this closes:** the integer boundary is no longer an independent asymptotic bottleneck. Its low segment has \(O(P_*\operatorname{polylog}N)\) direct cost, and its entire high tail sits inside one cone whose stationary descendants are all high-scale.

**What remains:** the high cone \(B_{Q+2}\) and the other cut cones still need their finite-window rational-cone Poisson transforms, including the zero-frequency/outer-edge terms and a total \(N^{4/15+o(1)}\) cost bound. This section does not claim that those transforms have already been evaluated.


## 17. The high boundary cone is an exact shorter initial strip plus one transition row

The single high cone \(I_{B_{Q+2}}=(Q+1,\infty)\) has a particularly simple description in the original product coordinates. Put \(q=Q+1\). Its lattice points satisfy
\[
x/y>q\quad\Longleftrightarrow\quad x>qy.
\]
Let the compact correction be supported in
\[
A<xy<B,\qquad A=x_-,\quad B=x_+,
\]
with \(B-A=O(H)\) and \(A,B\asymp N\). Define
\[
Y=\left\lfloor\sqrt{\frac A q}\right\rfloor.
\]
For every integer \(1\le y\le Y\), we have \(q y^2\le A<xy\) on the support, hence \(x>qy\) automatically. For every
\[
y\ge Y+2,
\]
the hypothesis
\[
\sqrt{B/q}-\sqrt{A/q}<1
\tag{17.1}
\]
implies \(q y^2\ge B\), so no supported pair with that \(y\) lies in the high cone. Thus only \(y=Y+1\) can be a transition row.

Condition (17.1) is strongly satisfied at the chosen scales. Indeed,
\[
\sqrt{\frac Bq}-\sqrt{\frac Aq}
=\frac{B-A}{\sqrt q(\sqrt B+\sqrt A)}
\ll\frac{H}{\sqrt{Nq}}.
\]
For \(q=Q+1\asymp P_*=C(N/H^2)(\log N)^4\),
\[
\frac{H}{\sqrt{Nq}}
\asymp\frac{H^2}{\sqrt C\,N(\log N)^2}
\asymp\frac{N^{-1/5}}{\sqrt C(\log N)^2}<1
\]
for sufficiently large \(N\).

Consequently the high-cone contribution has the exact identity
\[
\boxed{\displaystyle
\sum_{\substack{x,y\ge1\\x>qy}}c(xy)
=
\sum_{1\le y\le Y}\sum_{x\ge1}c(xy)
+
\sum_{x>q(Y+1)}c(x(Y+1)).
}
\tag{17.2}
\]
The second sum is restricted automatically to the compact product support. It has at most
\[
O\!\left(1+\frac{B-A}{Y+1}\right)
=O((\log N)^2)
\]
terms, because \(Y\asymp H/(\sqrt C(\log N)^2)\).

Thus the entire high integer-boundary cone is exactly a *shorter initial strip*
\[
\mathcal S_Y(c):=\sum_{y\le Y}\sum_{x\ge1}c(xy)
\]
plus one polylogarithmic transition row. This is an exact identity, not a stationary-phase approximation. It does not evaluate \(\mathcal S_Y(c)\) faster than its direct cost \(O(H\log Y)\); it identifies the residual with the same initial-strip problem, at the slightly smaller cutoff \(Y\asymp H/\log^2N\).

This makes the connection with the reciprocal-Weyl formula especially concrete: the high boundary is not a new independent oscillatory family. It is the initial-strip residual at a shorter cutoff, and its natural dual scale is
\[
\frac{N}{Y^2}\asymp P_*=N^{1/5+o(1)}.
\]
The remaining speedup must therefore come from a genuinely joint/canceling evaluation of the truncated initial-strip Bernoulli/floor-sum residual. Reapplying the same decomposition without such a cancellation merely moves the cutoff by logarithmic factors and does not improve the power exponent.


### 14.1 Exact product-band window and full-cone Poisson identity

For real support endpoints \(x_-<x_+\), set
\[
A=\lfloor x_-\rfloor+1,\qquad B=\lceil x_+\rceil-1.
\]
These are exactly the integers satisfying \(x_-<k<x_+\). Define
\[
W_{N;A,B}(m,n)
=
W_N(m,n)\rho_{A,B}(Q_F^+(m,n)).
\tag{14.6}
\]
Because \(W_N\) is smooth and compactly supported, so is \(W_{N;A,B}P(Q_F^+)\). At integer \((m,n)\), the product \(Q_F^+(m,n)\) is an integer, and therefore
\[
W_{N;A,B}(m,n)
=
1
\]
exactly when all of the following hold: \(m,n\ge1\); the associated Lean coordinates lie in the finite node rectangle; and \(x_-<Q_F^+(m,n)<x_+\). Otherwise it is zero. Consequently the finite-node polynomial approximation to the compact correction on its exact support band has the exact Poisson identity
\[
\boxed{\displaystyle
\sum_{\substack{m,n\in\mathbb Z\\m,n\ge1\\(t,s)\text{ in node rectangle}\\
x_-<Q_F^+(m,n)<x_+}}
P(Q_F^+(m,n))
=
\sum_{r,s\in\mathbb Z}
\int_{\mathbb R^2}
W_{N;A,B}(m,n)P(Q_F^+(m,n))e(-rm-sn)\,dm\,dn.
}
\tag{14.7}
\]
Thus both the spatial clipping and the product support can be represented by one compactly supported smooth lattice window, exactly on the lattice. This avoids an unproved half-open convention at either the rectangle edges or the two product endpoints.

There is also a full-cone version with no spatial rectangle. For any Farey pair with nonnegative vector entries and positive denominators on the cone, define
\[
W_F^+(m,n)=\rho_+(m)\rho_+(n)\rho_{A,B}(Q_F^+(m,n)).
\]
For the root cones and the boundary tail \(B_s\) with \(s\ge2\), \(Q_F^+\) is coercive on \(m,n\ge1/4\), so \(W_F^+\) is compactly supported. Then
\[
\sum_{m,n\ge1,\ x_-<Q_F^+(m,n)<x_+}P(Q_F^+(m,n))
=
\sum_{r,s\in\mathbb Z}
\int_{\mathbb R^2}
W_F^+(m,n)P(Q_F^+(m,n))e(-rm-sn)\,dm\,dn.
\tag{14.8}
\]
This is the exact Poisson interface for the *entire rational cone* \(I_F\), rather than just one clipped Sladkey rectangle. Its interior dual kernel is the Fresnel transform (12.5); the positive-cone axes are handled by the exact factors \(\rho_+\), and the product endpoints by \(\rho_{A,B}\).

**Cost caveat:** (14.7)–(14.8) are exact identities, not complexity bounds. The smooth-window Fourier transforms have to be evaluated or truncated with certified total error. In particular, the \(\xi=0\) singularity in the full-plane Fresnel representation and the high-frequency tails of the finite windows remain to be handled.


## 18. Exact Poisson formula for the shorter boundary strip

The shorter initial strip in (17.2) has an exact one-dimensional Poisson identity that isolates its algebraic kink. Let
\[
c(u)=(N-u)_+-\mathbb E[(X-u)_+],\qquad \mathbb E X=N,
\]
with \(X\) having the compact Gevrey pushforward density \(f_X\). Its distributional second derivative is \(c''=\delta_N-f_X\), and
\[
\widehat c(0)=\int_{\mathbb R}c(u)\,du
=\frac{N^2-\mathbb E X^2}{2}
=-\frac{\operatorname{Var}(X)}2.
\]
For \(\xi\ne0\), with Fourier convention \(e(t)=e^{2\pi it}\),
\[
\widehat c(\xi)
=\frac{\widehat f_X(\xi)-e(-N\xi)}{4\pi^2\xi^2},
\qquad
\widehat f_X(\xi)=\mathbb E e(-\xi X).
\]

For each integer \(y\ge1\), Poisson summation in \(x\) gives
\[
\begin{aligned}
\sum_{x\ge1}c(xy)
&=\sum_{x\in\mathbb Z}c(xy)
=\frac1y\sum_{a\in\mathbb Z}\widehat c(a/y)\\
&=\boxed{\displaystyle
-\frac{\operatorname{Var}(X)}{2y}
+\frac y2\left(
\mathbb E B_2\!\left(\left\{\frac Xy\right\}\right)
-B_2\!\left(\left\{\frac Ny\right\}\right)
\right).
}
\end{aligned}
\tag{18.1}
\]
Here \(c(0)=0\) and \(c(u)=0\) for \(u<0\), so the sum over all integers is the same as the positive-\(x\) sum. The Fourier series
\[
B_2(\{t\})=\frac1{2\pi^2}\sum_{a\ne0}\frac{e(at)}{a^2}
\]
is absolutely convergent; the \(a=0\) term is precisely \(\widehat c(0)/y\). Thus (18.1) is exact, with no dropped zero mode.

Summing to \(Y\) gives
\[
\boxed{\displaystyle
\mathcal S_Y(c)
=
-\frac{\operatorname{Var}(X)}2\,\mathcal H_Y
+\frac12\sum_{y=1}^Y y\,
\mathbb E B_2\!\left(\left\{\frac Xy\right\}\right)
-\frac12\sum_{y=1}^Y y B_2\!\left(\left\{\frac Ny\right\}\right).
}
\tag{18.2}
\]
This is the exact algebraic/smooth split of the high boundary cone (up to the one transition row in (17.2)).

### 18.1 The smoothed Bernoulli part is power-saving at the chosen cutoff

The pushforward density has a Gevrey-two Fourier bound
\[
|\widehat f_X(\xi)|
\le C_0 e^{-c_0\sqrt{H|\xi|}}
\]
after the normalization \(X=N+H Z\), uniformly in the allowed centre parameter. Therefore
\[
\left|\mathbb E B_2\!\left(\left\{\frac Xy\right\}\right)\right|
\le C_1\sum_{a\ge1}\frac{e^{-c_0\sqrt{Ha/y}}}{a^2}
\le C_2 e^{-c_1\sqrt{H/y}}.
\tag{18.3}
\]
Take \(q=Q+1\asymp P_*=C(N/H^2)(\log N)^4\) and \(Y=\lfloor\sqrt{A/q}\rfloor\). Then
\[
\frac HY\asymp \frac{H\sqrt q}{\sqrt N}
\asymp \sqrt C\,(\log N)^2.
\]
It follows that, by choosing the absolute constant \(C\) sufficiently large, for any fixed \(B_0>0\),
\[
\sum_{y\le Y}y
\left|\mathbb E B_2\!\left(\left\{\frac Xy\right\}\right)\right|
=O(N^{-B_0}).
\tag{18.4}
\]
The factor \(\sum_{y\le Y}y\ll Y^2\le N\) is absorbed by choosing the Gevrey power saving with adequate slack.

Hence the high boundary contribution is
\[
\boxed{\displaystyle
\sum_{\substack{x,y\ge1\\x>qy}}c(xy)
=
-\frac{\operatorname{Var}(X)}2\,\mathcal H_Y
-\frac12\sum_{y=1}^Y y B_2\!\left(\left\{\frac Ny\right\}\right)
+T_{\rm tr}
+O(N^{-B_0}),
}
\tag{18.5}
\]
where the transition row is retained exactly as
\[
T_{\rm tr}=\sum_{x>q(Y+1)}c(x(Y+1)).
\]
It has \(O((\log N)^2)\) summands, each individually computable from the compact-bump quadrature/weight evaluator; the \(O((\log N)^2)\) count is a work bound, not a bound on the magnitude of \(T_{\rm tr}\).

The remaining Bernoulli term has the exact reciprocal-Weyl representation
\[
-\frac12\sum_{y=1}^Y yB_2\!\left(\left\{\frac Ny\right\}\right)
=
-\frac1{2\pi^2}\sum_{a\ge1}\frac{\operatorname{Re}W_a(N;Y)}{a^2},
\qquad
W_a(N;Y)=\sum_{y=1}^Y y\,e(aN/y).
\tag{18.6}
\]
This is not yet an \(N^{4/15+o(1)}\) evaluator: the absolute Fourier tail still requires a long cutoff, and the individual reciprocal \(B\)-process has its familiar \(N^{1/3}\) balance. But the high integer boundary is now reduced *exactly* to the same truncated reciprocal-Weyl problem, plus explicitly controlled terms. Its smooth-density component is negligible; the only unresolved term is the algebraic Bernoulli/kink oscillation.


### 18.2 The remaining kink is exactly a truncated first Riesz mean

The same Bernoulli identity used in the initial-strip note gives
\[
\sum_{y=1}^Y y B_2\!\left(\left\{\frac Ny\right\}\right)
=
N^2\mathcal H_Y-NY+\frac{Y(Y+1)}{12}-2\mathcal R_Y(N),
\]
where
\[
\mathcal R_Y(N)=\sum_{y=1}^Y\sum_{x\le N/y}(N-xy).
\]
Substituting into (18.2) gives
\[
\boxed{\displaystyle
\mathcal S_Y(c)
=
\mathcal R_Y(N)
-\frac{N^2+\operatorname{Var}(X)}2\,\mathcal H_Y
+\frac{NY}{2}
-\frac{Y(Y+1)}{24}
+\frac12\sum_{y=1}^Y y\,\mathbb E B_2\!\left(\left\{\frac Xy\right\}\right).
}
\tag{18.7}
\]
The final term is \(O(N^{-B_0})\) at the chosen \(Y\), after increasing the constant in \(P_*\). The exact high boundary contribution is (18.7) plus the explicit transition row \(T_{\rm tr}\) from (18.5).

Thus the surviving algebraic kink is not merely "like" the initial strip: it is exactly the truncated first Riesz mean \(\mathcal R_Y(N)\), plus elementary terms and a Gevrey-small error. Since
\[
Y\asymp H/(\log N)^2=N^{2/5-o(1)},
\]
direct column evaluation is still too expensive. This result therefore identifies the residual but does not improve its power exponent. It also shows why the earlier full-line cancellation audit was right: the target-bearing component survives, but here it is a *truncated* Riesz mean rather than the full target.


The finite Riesz mean is directly the existing weighted initial-column primitive:
\[
\operatorname{weightedS1}(N,Y+1)
=
\mathcal R_Y(N)+D_Y(N),
\qquad
D_Y(N)=\sum_{y=1}^Y\left\lfloor\frac Ny\right\rfloor,
\]
by the exact column identity in the Sladkey/WeightedTop.lean development. Thus the boundary reduction lands on a quantity already present in the Lean/Python evaluator, with only the separate floor sum \(D_Y(N)\) needed to switch between weights \(N-xy\) and \(N+1-xy\). It does not, by itself, provide a faster evaluation of either component.

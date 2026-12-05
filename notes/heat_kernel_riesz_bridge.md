# First Riesz mean and Gaussian heat smoothing

## The exact bridge

Write
\[
r(y)=y_+=\max(y,0),\qquad
R_K(x)=\sum_{k=1}^{K}d(k)\,r(x-k),
\]
where \(d(k)=\tau(k)\). When \(K\geq\lfloor x\rfloor\), this agrees with the repository's first Riesz mean
\[
R(x)=\sum_{k\geq1}d(k)(x-k)_+.
\]

For every \(h\geq0\) and every real \(y\), the elementary ramp identity is
\[
r(y+h)-2r(y)+r(y-h)=(h-|y|)_+.
\]
Consequently,
\[
\boxed{\;
R_K(x+h)-2R_K(x)+R_K(x-h)
 =\sum_{k=1}^{K}d(k)(h-|x-k|)_+.
\;}
\tag{1}
\]
This is the first formalization target. It says that the symmetric second difference of the first Riesz mean is exactly the divisor measure smoothed by a triangular (tent) kernel. It is not an asymptotic statement and has no error term.

## Why the heat kernel appears

Use the one-dimensional heat kernel
\[
G_t(u)=\frac{1}{\sqrt{4\pi t}}\exp\!\left(-\frac{u^2}{4t}\right),
\qquad t>0.
\]
The derivative identities are
\[
\partial_u G_t(u)=-\frac{u}{2t}G_t(u),\qquad
\partial_u^2G_t(u)=
\left(\frac{u^2}{4t^2}-\frac{1}{2t}\right)G_t(u),
\]
and
\[
\partial_tG_t(u)=\partial_u^2G_t(u).
\]
Thus \(G_t\) is the fundamental solution of the heat equation (with this variance convention).

For any \(a\geq0\), the decay of \(G_t\) and \(G_t'\) at \(+\infty\), followed by two integrations by parts, gives
\[
\int_0^\infty G_t''(h)(h-a)_+\,dh
 =\int_a^\infty G_t''(h)(h-a)\,dh
 =G_t(a).
\tag{2}
\]
Since \(G_t\) is even, applying (2) with \(a=|x-k|\), multiplying by \(d(k)\), and summing the *finite* range \(1\leq k\leq K\) gives
\[
\boxed{\;
\sum_{k=1}^{K}d(k)G_t(x-k)
 =\int_0^\infty G_t''(h)
   \bigl(R_K(x+h)-2R_K(x)+R_K(x-h)\bigr)\,dh.
\;}
\tag{3}
\]
Equation (3) is an exact finite-\(K\) identity. The weight \(G_t''\) changes sign; it is a signed superposition of tent kernels, not a positive averaging measure.

Conceptually, if \(\mu_K=\sum_{k\leq K}d(k)\delta_k\), then \(R_K''=\mu_K\) in the distributional sense, and the left side of (3) is \(G_t*\mu_K\). The first Riesz mean is therefore a double antiderivative of the divisor point measure, while the Gaussian heat flow smooths that measure. Formula (3) makes the bridge concrete without first formalizing distributions.

## Lean development plan

1. Prove the ramp identity and (1) using the existing R_eq_sum_max representation. This is a finite algebraic theorem and does not depend on any analytic assumptions about the Gaussian.
2. Define \(G_t\) and prove its first and second spatial derivative formulas and the heat equation.
3. Prove the tent integral (2), with the normalization and boundary terms explicit.
4. Combine (1) and (2), exchanging only a finite sum and an integral, to prove (3).
5. Only then pass \(K\to\infty\). The absolute convergence is manageable: \(d(k)\leq k\), while \(G_t(x-k)\) has Gaussian decay. The corresponding dominated-convergence bound on the second-difference side still needs to be supplied.

## Relevance to the 4/15 program

This gives a possible alternative interface between the exact first-Riesz-mean evaluator and the dual sum: instead of smoothing R with the compact bump already in the Li development, one can ask whether a Gaussian-smoothed divisor measure can be recovered from a controlled quadrature of symmetric second differences of R. Each integrand value uses three evaluations of the first Riesz mean, so this identity alone gives **no** complexity improvement. The 4/15 question becomes whether the Gaussian curvature weight, the tent representation, and the Farey/Sladkey structure allow the range of relevant h to be compressed or evaluated in aggregate.

No 4/15 bound is claimed here. The purpose of this note is to isolate an exact analytic bridge that can be formalized independently before optimizing its algorithmic use.

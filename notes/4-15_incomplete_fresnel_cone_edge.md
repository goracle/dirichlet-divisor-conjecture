# Incomplete Bessel profile and the high-cone angular transition

## Status

This note studies the non-null modes of the sharp high cone
\[
x>q_0y>0,\qquad xy\in[A,B],\qquad q_0\asymp (N/H^2)(\log N)^4.
\]
It isolates a narrow angular transition band that is invisible in the full-quadrant \(K_2\) formula.

The main conclusions are:

1. The sharp-cone transform is an **incomplete \(K_0\) integral**, with an exact lower endpoint depending on \(\ell/(q_0j)\).
2. Its large-parameter transition is governed by an explicit Fresnel multiplier
   \[
   \mathfrak q(\eta)=\frac12\left(1+2\sqrt2\,e(1/8)\int_0^\eta e(-s^2)\,ds\right).
   \]
3. In the offset \(d=\ell-q_0j\), the transition condition is \(j\gtrsim A_0d^2\), where
   \[
   A_0=\frac{\sqrt N}{q_0^{3/2}}=\frac Y{q_0},\qquad Y=\sqrt{N/q_0}.
   \]
4. The transition tail has absolute mass \(O(q_0/D^2)\) beyond \(d>D\), and \(O(D/\sqrt{q_0})\) beyond \(j>Y_1\), for a suitable fixed multiple \(Y_1\) of \(Y\). Thus it is enough to retain \(O(\sqrt{q_0})\) rows.
5. After factoring out the common linear phase \(e(-2j\sqrt{Nq_0})\), each retained row has an analytic slowly varying amplitude. Taylor expansion plus oscillatory Euler--Maclaurin reduces it to \(O(\log N)\) incomplete-gamma moments per row. This is a candidate \(N^{1/10+o(1)}\) evaluator for the *sharp-cone transition band*.

This does **not** evaluate the interior restricted-divisor bulk, and the difference between the sharp cone and the actual smooth spatial window remains a separate edge ledger. No \(N^{4/15+o(1)}\) theorem is claimed.

---

## 1. Exact incomplete \(K_0\) transform

Let \(j,\ell\ge1\) with \(\ell>q_0j\), and put
\[
R=j\ell,\qquad
\delta=\frac12\log\frac{\ell}{q_0j}>0.
\]
For
\[
\mathcal C_{j,\ell}^{(q_0)}(c)
=\int_{x>q_0y>0}c(xy)e(-jx-\ell y)\,dx\,dy,
\]
use product/ratio coordinates
\[
u=xy,\qquad r=\log(x/y),\qquad
dx\,dy=\frac12\,du\,dr.
\]
The phase is
\[
jx+\ell y
=\sqrt u\left(je^{r/2}+\ell e^{-r/2}\right).
\]
Recenter at its stationary ratio \(r_s=\log(\ell/j)\), writing \(r=r_s+2v\). Then
\[
je^{r/2}+\ell e^{-r/2}=2\sqrt R\cosh v,
\]
and the cone condition \(r>\log q_0\) is \(v>-\delta\). Since \(dr=2dv\), the Jacobians cancel exactly, giving
\[
\boxed{\displaystyle
\mathcal C_{j,\ell}^{(q_0)}(c)
=\int_0^\infty c(u)J_\delta(u)\,du,
\qquad
J_\delta(u)=\int_{-\delta}^{\infty}
e(-2\sqrt{uR}\cosh v)\,dv.
}
\tag{1.1}
\]
With the Abel prescription inherited from a small positive damping, and
\[
z=4\pi i\sqrt{uR},
\]
we have the exact decomposition
\[
\boxed{\displaystyle
J_\delta(u)=K_0(z)+I_\delta(z),
\qquad
I_\delta(z)=\int_0^\delta e^{-z\cosh v}\,dv.
}
\tag{1.2}
\]
The full positive-quadrant kernel is \(2K_0(z)\). Thus the sharp-cone kernel is neither the full \(K_0\) kernel nor an abrupt half-kernel: it interpolates between \(K_0\) at \(\delta=0\) and \(2K_0\) as \(\delta\to\infty\).

The incomplete integral is a genuine endpoint object. It is the correct analytic replacement for assuming that a near-boundary stationary point contributes either zero or a full Gaussian.

---

## 2. Uniform Fresnel transition

Put
\[
\eta=\delta(uR)^{1/4}.
\]
For \(0\le\eta\le C\), expand
\[
\cosh v=1+\frac{v^2}{2}+O(v^4)
\]
in \(I_\delta\), and set \(s=(uR)^{1/4}v\). Since
\[
e(-2\sqrt{uR}\cosh v)
=e(-2\sqrt{uR})e(-s^2)
\left(1+O\!\left(\frac{s^4}{\sqrt{uR}}\right)\right),
\]
we obtain, uniformly for bounded \(\eta\),
\[
I_\delta(z)
=
e(-2\sqrt{uR})(uR)^{-1/4}
\left[
\int_0^\eta e(-s^2)\,ds
+O_C((uR)^{-1/2})
\right].
\tag{2.1}
\]
The ordinary \(K_0\) asymptotic is
\[
K_0(4\pi i\sqrt{uR})
=
\frac{e(-2\sqrt{uR}-1/8)}
{2\sqrt2\,(uR)^{1/4}}
\left(1+O((uR)^{-1/2})\right).
\tag{2.2}
\]
Define the normalized Fresnel profile
\[
\boxed{\displaystyle
\mathfrak F(\eta)
=2\sqrt2\,e(1/8)\int_0^\eta e(-s^2)\,ds,
\qquad
\mathfrak q(\eta)=\frac{1+\mathfrak F(\eta)}2.
}
\tag{2.3}
\]
Because
\[
\int_0^\infty e(-s^2)\,ds=\frac{e(-1/8)}{2\sqrt2},
\]
we have
\[
\mathfrak F(0)=0,\qquad
\lim_{\eta\to\infty}\mathfrak F(\eta)=1.
\]
Combining (1.2), (2.1), and (2.2),
\[
\boxed{\displaystyle
J_\delta(u)
=
2K_0(4\pi i\sqrt{uR})\,
\mathfrak q(\eta)
+
O_C\!\left((uR)^{-3/4}\right),
\qquad 0\le\eta\le C.
}
\tag{2.4}
\]
So the cone receives one half of the full stationary contribution at \(\eta=0\), and tends to the full contribution as the saddle moves away from the boundary.

### 2.1 The corresponding incomplete \(K_2\) kink profile

For the compact correction \(c''=\delta_N-f_X\), let \(G_\delta\) be any twice primitive of \(J_\delta\) on \([A,B]\). Since \(c\) and \(c'\) vanish at the support endpoints,
\[
\mathcal C_{j,\ell}^{(q_0)}(c)
=\int_A^B c''(u)G_\delta(u)\,du
=G_\delta(N)-\int_A^B f_X(u)G_\delta(u)\,du.
\tag{2.5}
\]
For the full quadrant, \(J_\infty=2K_0\), and
\[
G_\infty(u)=-\frac{u}{2\pi^2R}K_2(4\pi i\sqrt{uR})
\tag{2.6}
\]
satisfies \(G_\infty''=2K_0\). The sign in (2.6) uses \((4\pi i\sqrt R)^2=-16\pi^2R\).

In the transition range \(0\le\eta\le C\), differentiating \(\mathfrak q(\eta)G_\infty(u)\) twice shows that
\[
(\mathfrak q(\eta)G_\infty(u))''
=
J_\delta(u)+O_C((uR)^{-1/2}K_0(4\pi i\sqrt{uR})).
\]
Indeed, \(\eta'(u)=\eta/(4u)\), while
\(G_\infty'/G_\infty''\asymp\sqrt{u/R}\); the derivatives falling on \(\mathfrak q\) are therefore smaller than the main second derivative by \(O_C((uR)^{-1/2})\). Solving the resulting one-dimensional oscillatory equation gives the same multiplier for the leading incomplete \(K_2\) primitive, modulo an irrelevant affine function and a relative \(O_C((uR)^{-1/2})\) symbol correction.

Consequently the point-mass kink contribution is
\[
\boxed{\displaystyle
\mathcal K_{j,\ell}^{\rm kink,cone}
=
-\frac{N^{3/4}}{4\sqrt2\,\pi^2R^{5/4}}\,
e(-2\sqrt{NR}-1/8)\,
\mathfrak q\!\left(\delta(NR)^{1/4}\right)
\left(1+O_C((NR)^{-1/2})\right).
}
\tag{2.7}
\]
The smooth density term in (2.5) remains Gevrey-small at the high-cone frequencies under the same derivative estimates as in the full-quadrant calculation. Formula (2.7) is the leading uniform transition formula; a fully explicit bound for the primitive remainder is still part of the certification task.

---

## 3. The transition scale in \((j,d)\)

Write
\[
\ell=q_0j+d,\qquad d\ge1,
\]
and set
\[
Y=\sqrt{\frac N{q_0}},\qquad
A_0=\frac{\sqrt N}{q_0^{3/2}}=\frac Y{q_0}.
\]
Then
\[
R=q_0j^2\left(1+\frac d{q_0j}\right),
\qquad
\delta=\frac12\log\left(1+\frac d{q_0j}\right).
\]
If \(j\ge A_0d^2\), then
\[
\frac d{q_0j}\le\frac1{Yd},
\]
and therefore
\[
\boxed{\displaystyle
\eta_N:=\delta(NR)^{1/4}
=
\frac d2\sqrt{\frac{A_0}{j}}
\left(1+O\!\left(\frac1{Yd}\right)\right)
\le\frac12+o(1).
}
\tag{3.1}
\]
This is the angular transition band: the saddle is within a bounded number of Gaussian widths of the cone boundary.

The complementary condition \(j\ll A_0d^2\) puts the saddle farther inside the cone; there \(\mathfrak q(\eta)\) approaches \(1\), and the full \(K_2\) kernel is the interior model. The transition band is not an independent \(O(N^{1/2})\)-sized computation, however, because its tails are summable.

---

## 4. Absolute truncation of the transition band

In the range (3.1), \(\mathfrak q(\eta)\) is uniformly bounded, and
\[
R^{-5/4}\asymp q_0^{-5/4}j^{-5/2}.
\]
Hence the absolute transition envelope is
\[
\ll N^{3/4}q_0^{-5/4}j^{-5/2}.
\tag{4.1}
\]

For \(D\ge1\), the tail in \(d>D\), with \(j\ge A_0d^2\), is
\[
\begin{aligned}
N^{3/4}q_0^{-5/4}
\sum_{d>D}\sum_{j\ge A_0d^2}j^{-5/2}
&\ll
N^{3/4}q_0^{-5/4}A_0^{-3/2}
\sum_{d>D}d^{-3}\\
&\ll \frac{q_0}{D^2},
\end{aligned}
\tag{4.2}
\]
because \(N^{3/4}q_0^{-5/4}A_0^{-3/2}=q_0\).

For \(d\le D\), the tail \(j>Y_1\) satisfies
\[
N^{3/4}q_0^{-5/4}D\,Y_1^{-3/2}
\ll \frac{D}{\sqrt{q_0}}
\left(\frac{Y}{Y_1}\right)^{3/2}.
\tag{4.3}
\]
Thus, taking \(D=C_0\sqrt{q_0}\) and \(Y_1=C_1Y\), with fixed sufficiently large constants, both discarded tails can be made smaller than any prescribed fixed absolute error. The retained transition has only
\[
D=O(\sqrt{q_0})=N^{1/10+o(1)}
\]
different \(d\)-rows.

---

## 5. A one-dimensional row representation

For \(1\le d\le D\), \(A_0d^2\le j\le Y_1\), put
\[
w=d\sqrt{\frac{A_0}{j}}\in[0,1+o(1)],
\qquad
x=\frac d{q_0j}=\frac{w^2}{Yd}.
\]
The phase has the exact decomposition
\[
2\sqrt{Nj(q_0j+d)}
=2j\sqrt{Nq_0}+d\sqrt{\frac N{q_0}}+\Psi_d(j),
\]
where
\[
\Psi_d(j)
=2j\sqrt{Nq_0}
\left(\sqrt{1+x}-1-\frac x2\right)
=-\frac{w^2}{4}+O\!\left(\frac{w^4}{Yd}\right).
\tag{5.1}
\]
Also
\[
R^{-5/4}
=q_0^{-5/4}j^{-5/2}(1+x)^{-5/4},
\qquad
\eta_N=\frac w2+O\!\left(\frac{w^3}{Yd}\right).
\tag{5.2}
\]

Let
\[
\theta=2\sqrt{Nq_0}-\operatorname{nint}(2\sqrt{Nq_0})
\in[-1/2,1/2].
\]
Then
\[
e(-2j\sqrt{Nq_0})=e(-j\theta).
\]
Up to the controlled \(O((NR)^{-1/2})\) Bessel/transition remainder, the \(d\)-row is
\[
\boxed{\displaystyle
S_d=
C_{\!*}N^{3/4}q_0^{-5/4}
e\!\left(-d\sqrt{N/q_0}\right)
\sum_{A_0d^2\le j\le Y_1}
j^{-5/2}e(-j\theta)\,
\mathcal A_d\!\left(d\sqrt{A_0/j}\right),
}
\tag{5.3}
\]
where \(C_{\!*}=-1/(4\sqrt2\pi^2)\) and
\[
\mathcal A_d(w)
=(1+x)^{-5/4}e(-\Psi_d(j))\,
\mathfrak q(\eta_N).
\tag{5.4}
\]
In (5.4), \(x=w^2/(Yd)\), \(\eta_N\) is the exact expression in (3.1), and \(\Psi_d\) is the exact expression in (5.1), so the amplitude is a well-defined function of \(w\), not just its displayed leading approximation.

For \(d\le D=O(\sqrt{q_0})\), we have \(Yd\to\infty\). The functions in (5.4) are analytic in \(w\) on a fixed complex neighborhood of \([0,1]\): the logarithm has its first singularity at \(|w|=\sqrt{Yd}\), the Fresnel integral is entire, and the phase exponential is uniformly bounded on a fixed disk. Thus there are constants \(C,\rho>1\), independent of \(d,N\), such that
\[
\mathcal A_d(w)=\sum_{r=0}^{P}a_{d,r}w^r+O(C\rho^{-P})
\tag{5.5}
\]
uniformly on the row interval. This converts (5.3) into \(P+1\) sums of the form
\[
T_s(\theta;L,U)
=\sum_{L\le j\le U}j^{-s}e(-j\theta),
\qquad s=\frac52+\frac r2.
\tag{5.6}
\]

---

## 6. Oscillatory Euler--Maclaurin for the row moments

For \(|\theta|\le1/2\), apply Euler--Maclaurin to
\(f(x)=x^{-s}e(-\theta x)\). The \(2p\)-th remainder satisfies
\[
|R_p|
\le \frac{2\zeta(2p)}{(2\pi)^{2p}}
\int_L^U |f^{(2p)}(x)|\,dx.
\]
Leibniz expansion gives derivatives
\[
f^{(2p)}(x)
=e(-\theta x)
\sum_{r=0}^{2p}
\binom{2p}{r}
(-1)^r(s)_r x^{-s-r}
(-2\pi i\theta)^{2p-r}.
\]
For \(L\ge A_0\gg p^2\) and \(s\le 5/2+O(p)\), the Bernoulli factor cancels the \(2\pi\) in the exponential derivatives. The \(r=0\) term contributes \(|\theta|^{2p}\le4^{-p}\), and all \(r\ge1\) terms carry at least one factor \(Cp^2/L\). Thus
\[
\boxed{\displaystyle
|R_p|
\ll L^{1-s}
\left(4^{-p}+\left(\frac{Cp^2}{L}\right)^p\right),
}
\tag{6.1}
\]
uniformly for the row moments with \(r\le P=O(\log N)\).

The integral in the Euler--Maclaurin formula is explicit:
\[
\int_L^U x^{-s}e(-\theta x)\,dx
=
(2\pi i\theta)^{s-1}
\left[
\Gamma(1-s,2\pi i\theta L)
-\Gamma(1-s,2\pi i\theta U)
\right]
\tag{6.2}
\]
for \(\theta\ne0\), with analytic continuation from the principal branch. At \(\theta=0\), it is simply
\[
\frac{L^{1-s}-U^{1-s}}{s-1}.
\]
For very small \(|\theta|U\), the power series in \(\theta\) avoids cancellation in (6.2); for large \(|\theta|L\), the standard incomplete-gamma asymptotic applies.

Taking \(P,p\asymp\log N\), (5.5) and (6.1) make the total row approximation error
\[
\ll q_0\left(\rho^{-P}+4^{-p}
+\left(\frac{Cp^2}{A_0}\right)^p\right),
\]
which can be made \(O(N^{-B_0})\) for any fixed \(B_0\). The number of rows is \(O(\sqrt{q_0})=N^{1/10+o(1)}\), and each row uses only polylogarithmically many incomplete-gamma moments. Subject to a certified high-precision incomplete-gamma routine, this gives an \(N^{1/10+o(1)}\) evaluator for the **sharp-cone angular transition band**.

---

## 7. What this does and does not close

This calculation identifies a specific, low-cost transition layer in the non-null cone:

- the endpoint saddle profile is an explicit Fresnel multiplier;
- the transition support has \(O(\sqrt{q_0})\) rows after absolute tail truncation;
- each row is an analytic amplitude times a single linear exponential, and reduces to incomplete-gamma moments by oscillatory Euler--Maclaurin.

There are three remaining tasks before this becomes a theorem about the actual finite-cell sum:

1. **Primitive remainder:** make the \(G_\delta\) incomplete-\(K_2\) WKB error in §2.1 fully explicit after integration against \(c''\), with total error summed over the transition band.
2. **Smooth-window edge:** compare the sharp cone \(m>0\) with the actual Gevrey spatial factor \(\rho_+(m)\). Its transition strip is a separate one-dimensional edge transform and is not silently included in (5.3).
3. **Interior bulk:** modes with \(j\ll A_0d^2\) have the full \(K_2\) kernel to leading order, but their restricted-divisor square-root sum remains the main unsolved arithmetic problem. The \(N^{1/10+o(1)}\) row cost above does not evaluate that interior sum.

So this is a real reduction of the **angular edge**, not a proof of \(N^{4/15+o(1)}\) for the full correction.

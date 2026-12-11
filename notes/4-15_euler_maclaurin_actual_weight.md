# Euler–Maclaurin on the actual compact-bump correction: exact audit

**Verdict: no-go for this evaluator**, for a precise reason worth having in writing: carried out
on the actual weight, the route is an **exact rederivation of
`partialRiesz_smoothing_correction`**. Its smooth half becomes a polylog closed form in the
\(4/15\) parameter regime — a genuinely new and useful fact — but the half that remains is the
sharp partial Riesz mean \(R_Y(N)\), which is the object the algorithm computes the correction
in order to obtain.

Script: [`correction_region_scripts/em_actual_weight.py`](correction_region_scripts/em_actual_weight.py).
Every identity below is checked in **exact rational arithmetic** at \(N=10^5\), \(L=60\),
\(I=[100,316]\), 130 lattice points. No Lean.

All three of Claire's corrections to
[the previous note](4-15_euler_maclaurin_residual.md) are confirmed, and §4D's constant needed
fixing as well.

---

## 1. The actual weight

The repository's correction is `corrSum ψ L N Y X`
\(=\sum_{a\le Y,\,b\le X,\,|N-ab|<L}\texttt{defect}\,\psi\,(N-ab)\) with
\(\texttt{defect}\,\psi\,u=\int(u+t)_+\,d\psi-u_+\) and \(\psi\) a `CompactMeanZero` measure of
radius \(L\). Putting \(X=N+T\), \(T\sim\psi\), and \(c(m)=-\texttt{defect}\,\psi\,(N-m)\):
\[
c(k)=(\bar x-k)_+-\mathbb E[(X-k)_+],\qquad \bar x=\mathbb E X=N .
\]
So \(S_I:=\sum_{x\in I}\sum_{n_0<xy<n_1}c(xy)=-\,\texttt{corrSum}\). (Claire's §1 uses the
refined model \(X=(s+LU)^2\); §§2–4 use only that \(X\) has mean \(\bar x\), a density \(f_X\)
and compact support, so everything below covers both.)

**Verified, exactly:**
\[
c''=\delta_{\bar x}-f_X,\qquad
\int_{\mathbb R}c=-\tfrac12\operatorname{Var}(X),\qquad
c=c'=0\ \text{outside}\ \operatorname{supp}X .
\]
For \(\psi=\) uniform\([-L,L]\): \(\operatorname{Var}(X)=L^2/3\) and the computed
\(\int c=-600=-\operatorname{Var}/2\) ✓. For even \(\eta\) with \(\mu_j=\int u^j\eta\) and
\(X=(s+LU)^2\), expanding \((s+LU)^4\) and dropping odd moments gives
\(\bar x=s^2+L^2\mu_2\) and \(\operatorname{Var}(X)=4s^2L^2\mu_2+L^4(\mu_4-\mu_2^2)\) ✓.

**The three corrections stand.** \(\int c=-\operatorname{Var}(X)/2\ne0\); the atom at
\(\bar x\) has mass **one**; the mass-two atom belonged to the \(|u|\) test profile of the
previous note, whose second derivative carries \(2\delta_0\).

**Support versus band — settled, and it is the favourable case.** The filter is \(|N-ab|<L\),
so the band is \((N-L,N+L)\), which is *exactly* \(\operatorname{supp}X\). By
`defect_eq_zero_of_abs`, \(c(n_0)=c(n_1)=0\); and since \(F_X(n_0)=0\), \(F_X(n_1)=1\), also
\(c'(m)=(1-F_X(m))-\mathbf1_{m<\bar x}\) gives \(c'(n_0)=1-1=0\) and \(c'(n_1)=0-0=0\).
Computed: all four are \(0\) ✓. The support is therefore **not** strictly interior — it
coincides with the band — but both \(c\) and \(c'\) vanish *at* the endpoints, which is all the
identities need, and it makes the strict/weak convention (\(|N-ab|<L\) versus
\(n_0<ab\le n_1\)) immaterial.

## 2. The corrected identities, all exact

> \[
> S_I=-\tfrac12\operatorname{Var}(X)\,H_I+\int_{n_0}^{n_1}c'(m)E_I(m)\,dm,
> \qquad H_I=\sum_{x\in I}\tfrac1x .
> \tag{2.1}
> \]

*Proof.* Per column the \(\psi\)-identity
\(\sum_{a<n\le b}\varphi=\int_a^b\varphi+\int_a^b\psi\varphi'-\psi(b)\varphi(b)+\psi(a)\varphi(a)\)
with \(\varphi(y)=c(xy)\), \(a=n_0/x\), \(b=n_1/x\) has both endpoint terms zero by §1, main term
\(\frac1x\int c=-\frac{\operatorname{Var}}{2x}\), and remainder \(\int\psi(m/x)c'(m)dm\).
\(\blacksquare\) The previous note's version dropped the main term because its test profile had
\(\int c=0\).

> \[
> S_I=-\tfrac12\operatorname{Var}(X)H_I-\widetilde E_I(\bar x)
> +\int_{n_0}^{n_1}f_X(m)\widetilde E_I(m)\,dm,
> \qquad \widetilde E_I(m)=\int_{n_0}^mE_I .
> \tag{2.2}
> \]

From \(c'(n_0)=c'(n_1)=0\) and \(c''=\delta_{\bar x}-f_X\). **The kink coefficient is exactly
one.**

> \[
> \widetilde E_I(m)=\tfrac12\sum_{x\in I}x\Big[B_2(\{m/x\})-B_2(\{n_0/x\})\Big].
> \tag{2.3}
> \]

From \(\int_0^w\psi=\tfrac12B_2(\{w\})-\tfrac1{12}\) and \(t=xv\).

> \[
> \widetilde E_I(t)=\frac{t^2-n_0^2}{2}H_I-\frac{|I|}{2}(t-n_0)-\big(R_I(t)-R_I(n_0)\big),
> \qquad R_I(t)=\sum_{x\in I}\sum_{y\ge1}(t-xy)_+ .
> \tag{2.4}
> \]

From \(R_I'(t)=\sum_x\lfloor t/x\rfloor=tH_I-E_I(t)-|I|/2\) a.e.

> \[
> \boxed{S_I=R_I(\bar x)-\mathbb E[R_I(X)]}
> \tag{2.5}
> \]

Substituting (2.4) into (2.2), the \(|I|\) and \(R_I(n_0)\) terms cancel and the \(H_I\)
coefficient is \(-\frac{\operatorname{Var}}2-\frac{\bar x^2-n_0^2}2+\frac{\mathbb EX^2-n_0^2}2=0\).

**Numerical audit** (exact `Fraction`, all five against the direct lattice sum
\(S_I=-25503/40\)):

| check | result |
|---|---|
| (2.1) | **exact match** |
| (2.2) | **exact match** |
| (2.3) vs direct \(\widetilde E_I(\bar x)\) | **exact match** |
| (2.4) vs (2.3) | **exact match** |
| (2.5) | **exact match** |

**How they fit together, and the warning Claire attached to (2.5) is correct.** Since
\(\texttt{corrSum}=-S_I\) and \(\texttt{smoothS}=\mathbb E[R_I(X)]\),
\(\texttt{R\_Y}=R_I(\bar x)\), (2.5) reads
\(\texttt{corrSum}=\texttt{smoothS}-\texttt{R\_Y}\) — **this is
`partialRiesz_smoothing_correction`, rederived.** (2.1)–(2.4) are a new and exact route to it,
not a new object. Everything therefore turns on §§3–4.

## 3. Poisson, with both pieces of the kink

\(-4\pi^2\xi^2\hat c(\xi)=e(-\bar x\xi)-\hat f_X(\xi)\) gives
\[
\hat c(\xi)=\frac{\hat f_X(\xi)-e(-\bar x\xi)}{4\pi^2\xi^2}\ (\xi\ne0),
\qquad \hat c(0)=-\tfrac12\operatorname{Var}(X),
\]
and since \(\operatorname{supp}c\subset(0,\infty)\), \(\sum_{y\ge1}c(xy)=\sum_{y\in\mathbb Z}c(xy)
=\frac1x\sum_h\hat c(h/x)\):
\[
\sum_{y\ge1}c(xy)=-\frac{\operatorname{Var}(X)}{2x}
+\frac{x}{4\pi^2}\sum_{h\ne0}\frac{\hat f_X(h/x)-e(-h\bar x/x)}{h^2}
=-\frac{\operatorname{Var}(X)}{2x}+\frac{x}{2\pi^2}\sum_{h\ge1}
\frac{\operatorname{Re}\hat f_X(h/x)-\cos(2\pi h\bar x/x)}{h^2}.
\tag{3.1}
\]
Using \(\sum_{h\ge1}\cos(2\pi hz)/h^2=\pi^2B_2(\{z\})\), the kink component is exactly
\(-\frac x2B_2(\{\bar x/x\})\) — a **closed form, no infinite sum**.

**Verified** (uniform \(\psi\), so \(\hat\psi(\xi)=\operatorname{sinc}(2\pi\xi L)\)):

| \(x\) | direct | (3.1), \(H_0=50\) | \(H_0=400\) | \(H_0=3000\) | kink term alone |
|---|---|---|---|---|---|
| 100 | \(-15.000000\) | \(-14.899684\) | \(-14.987351\) | \(-14.998312\) | \(-14.333333\) |
| 150 | \(-0.4166667\) | \(-0.4151598\) | \(-0.4166667\) | \(-0.4166671\) | \(+0.1666667\) |
| 217 | \(-2.2041667\) | \(-2.2015448\) | \(-2.2042319\) | \(-2.2041659\) | \(-5.5026882\) |
| 316 | \(0.0000000\) | \(-0.0002506\) | \(+0.0000020\) | \(-0.0000008\) | \(+10.9578059\) |

Claire's instruction not to discard the kink term cuts both ways: **the kink term alone is
badly wrong** at these parameters (\(+10.96\) against \(0\) at \(x=316\)). The two pieces cannot
be separated here, because \(\hat f_X(\xi)-e(-\bar x\xi)=-2\pi^2\xi^2\operatorname{Var}(X)+O(\xi^3)\)
(§4A) — the cancellation at low frequency is exactly what keeps the combined multiplier bounded,
and splitting it destroys that.

## 4. The restricted \(x,h\) sum

### 4A. Combined multiplier
\(\hat f_X(\xi)=e(-\bar x\xi)\hat\psi(\xi)\) and \(\hat\psi(\xi)=1-2\pi^2\xi^2\operatorname{Var}+O(\xi^4)\)
(mean zero), so the numerator vanishes to second order and \(\hat c(0)=-\operatorname{Var}/2\)
is attained continuously. Keeping it intact is strictly better than splitting: see §3's table.

### 4B. The interval, and the cutoff
**Correction to the premise.** \(I\) is **not** \(\asymp[\sqrt{N/P},\sqrt N]\). The correction
runs over \(a\le Y\), \(b\le X=\lfloor N\rfloor\), so \(I=[1,Y]\); the \(\sqrt{N/P}\) range
belongs to the forest/cut-cell decomposition, a different object (§5).

\(\hat f_X(h/x)=e(-\bar xh/x)\hat\psi(h/x)\), and \(\hat\psi\) turns over once \(|h/x|\gtrsim1/L\),
i.e. \(h\gtrsim x/L\). Measured \(|\hat\psi(h/x)|\):

| \(x\) | \(h=1\) | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| 100, uniform | 1.6e−1 | 1.3e−1 | 3.9e−2 | 3.2e−2 | 9.7e−3 | 7.9e−3 |
| 100, Gevrey | 2.4e−1 | 7.0e−2 | 1.2e−2 | 1.5e−4 | 4.8e−5 | **2.0e−7** |
| 316, Gevrey | 8.9e−1 | 6.2e−1 | 3.4e−2 | 2.4e−2 | 4.3e−3 | 5.9e−4 |

Uniform \(\psi\) decays like \(1/h\) and is useless for truncation; a Gevrey \(\eta\) is
essential, and with it \(h_{\max}(x)\asymp(x/L)\cdot\mathrm{polylog}\).

> **New, and the one positive result here.** When \(L\ge Y\) — i.e. the smoothing radius exceeds
> the whole column range — every retained frequency has \(hL/x\ge L/Y\ge1\), so for Gevrey
> \(\psi\) the **entire smooth part is superpolynomially small** and
> \[
> \texttt{corrSum}=\tfrac12\operatorname{Var}(X)H_I+\tfrac12\sum_{x\le Y}xB_2(\{N/x\})+O(N^{-A}).
> \]

Verified with Gevrey \(\eta\) (sum over all columns against the closed form):

| \(L/Y\) | direct | closed form | relative error | worst column |
|---|---|---|---|---|
| 4.00 | \(-65625.609\) | \(-65625.641\) | 5e−7 | 1.6e−2 |
| 8.00 | \(-56926.756\) | \(-56926.754\) | 2e−8 | 2.4e−4 |
| 0.19 | \(-1779.410\) | \(-1622.848\) | 9e−2 | 1.6e+1 |

The repository's two operating points sit on opposite sides: at \(3/10\), \(L=N^{9/30}\) and
\(Y=N^{11/30}\), so \(L/Y=N^{-1/15}<1\) and frequencies up to \(h\asymp x/L\le N^{1/15}\) are
needed; at the \(4/15\) reach point, \(L=N^{13/30}\) and \(Y=N^{12/30}\), so
\(L/Y=N^{1/30}>1\) and **no frequencies are retained at all**.

### 4C. Poisson in \(x\)
Moot at the \(4/15\) point by §4B. At \(3/10\), for retained \(h\) the phase is \(-h\bar x/x\),
stationary equation \(k=h\bar x/x^2\), and over the contributing range \(x\in[hL,Y]\) that gives
\(k\in[h\bar x/Y^2,\ \bar x/(hL^2)]\) — a range of width \(\asymp\bar x/(hL^2)=N^{1-18/30}/h
=N^{2/5}/h\), **not \(O(h)\)**. Summing, \(\sum_{h\le N^{1/15}}N^{2/5}/h\asymp N^{2/5}\log N\).
So even granting \(O(1)\) per stationary point, per endpoint pair and per nonstationary tail,
the count alone is \(N^{2/5+o(1)}\) — above both \(N^{1/3}\) and the budget. The previous note's
"each \(h\)-sum costs \(O(h)\)" was wrong: it used \(I=[\sqrt{N/P},\sqrt N]\), the wrong
interval.

### 4D. The kink sum, and a corrected constant
\[
\boxed{\sum_{x\in I}xB_2(\{t/x\})=t^2H_I-t|I|+\tfrac16\sum_{x\in I}x-2R_I(t)}
\]
*Proof.* With \(q=\lfloor t/x\rfloor\), \(xB_2(\{t/x\})=\frac{t^2}x-2qt+q^2x-t+qx+\frac x6\),
and \(2R_I(t)=2t\sum q-\sum_xx\,q(q+1)\). \(\blacksquare\)

**The constant is \(1/6\), not \(1/2\)** — verified exactly: with \(1/6\) both sides agree as
rationals, with \(1/2\) they do not. (\(B_2(z)=z^2-z+\frac16\).)

So \(T_{\rm kink}=-\frac12\sum_{x\in I}xB_2(\{\bar x/x\})\) equals \(R_I(\bar x)\) plus
\(H_I,|I|,\sum x\) — all polylog. The kink sum therefore **simply restates the partial-Riesz
problem**: Claire's second option, not the first. And joint evaluation of the sharp and smoothed
terms gives nothing beyond §4A's low-frequency cancellation, because by §4B at the \(4/15\)
point the smoothed term *is* already the closed form, leaving the sharp term alone.

## 5. Which sum this is

\(S_I=-\texttt{corrSum}\) exactly: the **complete correction**, over \(a\in[1,Y]\),
\(b\in[1,X]\), filtered by \(|N-ab|<L\). It is **not** the cut-cell residual, and not one
component of the four-threshold decomposition. No branch terms, strips or multiplicities enter,
because no forest decomposition is used. Through `R_exact_decomp`,
\(R(N)=2(\texttt{smoothS}-\texttt{corrSum})-\texttt{boxTerm}+\texttt{midTerm}\), and (2.5)
substituted into it gives \(R(N)=2R_I(\bar x)-\texttt{boxTerm}+\texttt{midTerm}\): the plain
hyperbola identity. That is the circularity, made explicit.

## 6. Verdict

**No-go for this evaluator.** Exact reason: by (2.5) the route *is*
`partialRiesz_smoothing_correction`; by §4B the smoothed half collapses to a polylog closed
form at the \(4/15\) operating point; and by §4D the half that remains is \(R_Y(N)\) up to
polylog terms — the sharp partial Riesz mean, which is what the algorithm computes the
correction in order to obtain. At the \(3/10\) operating point the frequencies do not vanish and
§4C counts the stationary range at \(N^{2/5+o(1)}\), also above \(N^{1/3}\). No approach tested
beats the existing \(N^{1/3+o(1)}\). **No lower bound against all algorithms is claimed** — only
that this representation returns the correction to its own input.

**Worth keeping from it:** the closed form of §4B for the smoothed partial Riesz mean whenever
\(L\ge Y\) (Gevrey \(\psi\)), verified to relative 2e−8; the exact chain (2.1)–(2.5); and the
corrected \(1/6\) constant in §4D.

## 7. Status of claims

- **Proved:** (2.1)–(2.5); the \(\hat c\) formula and (3.1); the \(1/6\) identity of §4D;
  \(c=c'=0\) at the band endpoints from `defect_eq_zero_of_abs` and \(F_X(n_0)=0\),
  \(F_X(n_1)=1\).
- **Exact rational verification** at \(N=10^5\), \(L=60\), \(I=[100,316]\): all five identities,
  the \(\int c=-\operatorname{Var}/2\) value, and the \(1/6\) versus \(1/2\) constant.
- **Numerically verified:** (3.1) to \(8\times10^{-7}\) at \(H_0=3000\); the §4B closed form to
  relative 2e−8 at \(L/Y=8\); the \(\hat\psi\) decay table.
- **Derived, not proved:** the §4B Gevrey cutoff as a uniform bound with constants — the decay is
  measured and the mechanism (non-stationary phase against a Gevrey bump) is standard, but no
  certified error budget is written; §4C's stationary count is an order-of-magnitude count, not a
  theorem.
- **One scale.** All numerics at \(N=10^5\)–\(10^6\). The regime conclusions use the
  repository's exponent pairs, not measurements at scale.
- **Not checked:** the refined \(X=(s+LU)^2\) model's own \(f_X\) decay (only its \(\bar x\) and
  \(\operatorname{Var}\) formulas were verified); boundary cases where \(\bar x/x\) is an exact
  integer were not isolated as a separate test.

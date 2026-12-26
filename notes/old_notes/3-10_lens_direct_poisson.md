# The lens by direct Euler–Maclaurin/Poisson: the cap is false, and 9/28 is a wall

Instead of resolving the lens with the Farey/Stern–Brocot recursion and then transferring its
cut cells to the dual side (R2), apply Euler–Maclaurin and Poisson to the lens sum itself. This
removes the Farey tree from the problem entirely, so the product cap of
`3-10_lens_cap_attack.md` has nothing to be a cap *on*. It also answers the cap question
outright, in the negative, and identifies the actual barrier.

## 1. An exact elementary reduction

`Hyperbola.midTerm N Y = rect N Y ⌊N⌋ Y ⌊N⌋`, and `rect` is the ramp sum, so

\[
\mathrm{Mid}=\sum_{a>Y}\sum_{b>Y}(N-ab)_+ .
\]

Fix \(a\) and put \(T=T_a=N/a\), \(\theta=\{T\}\). Then \(\sum_{b>Y}(N-ab)_+=a\sum_{Y<b\le T}(T-b)\),
and the inner sum has a closed form:

\[
\boxed{\;\sum_{Y<b\le T}(T-b)=\frac{(T-Y)^2}2-\frac{T-Y}2+\frac{\theta(1-\theta)}2\;}
\tag{1.1}
\]

Verified exactly in rational arithmetic (`lens_direct_reduction.py`, 0 mismatches over a grid
of \(Y\) and non-integer \(T\)). Hence

\[
\mathrm{Mid}=\sum_{Y<a<N/Y}a\left[\frac{(T_a-Y)^2}2-\frac{T_a-Y}2+\frac1{12}
-\frac1{2\pi^2}\sum_{h\ge1}\frac{\cos(2\pi hN/a)}{h^2}\right],
\tag{1.2}
\]

using \(\theta(1-\theta)/2=\tfrac1{12}-\tfrac12B_2(\theta)\) and
\(B_2(\{t\})=\pi^{-2}\sum_{h\ge1}\cos(2\pi ht)/h^2\) (checked numerically: 0.16666616 against
\(1/6\) at \(t=0\) with \(2\times10^5\) terms).

**Two things to notice.**

* The first three terms are explicit smooth functions of \(a\). Their sum over \(a\) is an
  Euler–Maclaurin evaluation at polylog cost. The lattice problem is entirely in the last term.
* **The Fourier coefficients decay like \(1/h^2\), not \(1/h\).** The ramp weight \((N-ab)_+\) —
  the first Riesz mean — *is* the smoothing; one order comes for free, which is why this route is
  available here and not for the plain divisor sum. This is the structural reason the
  Euler–Maclaurin instinct is right for the Hoying sum.

So the whole lens is
\[
E=-\frac1{2\pi^2}\sum_{h\ge1}\frac1{h^2}\sum_{Y<a<N/Y}a\cos\!\big(2\pi hN/a\big),
\tag{1.3}
\]
one exponential-sum family, with no tree, no cut cells, and no Farey products.

## 2. The dual support, computed rather than bounded

Apply the B-process to the inner sum. The phase is \(f(a)=hN/a\), so
\(f'(a)=-hN/a^2\) and the saddle for dual frequency \(m\) is at \(a=\sqrt{hN/m}\), with dual phase
\(2\sqrt{hNm}\). Two conditions cut out the support.

**(a) Saddle in the lens.** \(a=\sqrt{hN/m}\in(Y,N/Y)\) iff

\[
\frac mh\in\Big(\frac{Y^2}N,\frac N{Y^2}\Big)=\Big(\frac1Q,\,Q\Big),\qquad Q=N/Y^2=N^{4/15}.
\]

This is §9's slope range, recovered as a saddle condition rather than observed on a tree.

**(b) Product cutoff from the smoothing.** The box-spline smoothing \(N\mapsto N+t\),
\(|t|\lesssim L\), multiplies the dual term by \(\widehat\psi\) of
\(L\cdot\partial_N\big[2\sqrt{hNm}\big]=L\sqrt{hm/N}\), which is superpolynomially small once

\[
hm\gg \frac N{L^2}\;=:\;M .
\]

So \(M\) is set by the smoothing parameter \(L\), exactly as §10.3 has it — **it is a parameter,
not a property of the lens geometry**.

## 3. The cap is false

With \(L=N^{9/28}\) (§10.3's balance), \(M=N/L^2=N^{5/14}\). Take the **diagonal**
\(h=m=\sqrt N/L=N^{5/28}\). Then

* \(m/h=1\in(1/Q,Q)\) — admissible, since \(Q=N^{4/15}>1\);
* the saddle is \(a=\sqrt{hN/m}=\sqrt N=N^{1/2}\), and
  \(N^{11/30}<N^{1/2}<N^{19/30}\) — the middle of the lens;
* \(hm=N^{5/14}=M\) **exactly**.

So the lens's dual support reaches the full product cutoff, attained at the centre of the lens by
the most symmetric pairs available. These terms also cannot be dropped: stationary phase gives a
contribution \(\asymp N^{3/4}(hm)^{-5/4}\), which at \(hm=M\) is \(N^{17/56}=N^{0.3036}\),
enormously larger than the \(1/N\) budget.

\[
\boxed{\;M_{\rm lens}=M=N/L^2=N^{5/14}.\;}
\]

**Consequently §10.4/§10.5's hoped-for cap \(M_{\rm lens}\le N^{1/3+o(1)}\) is false, and the
\(29/96\) route is dead.** And note the task's threshold \(\mu<5/14\) was not an independent
condition: \(\tfrac1{32}+\tfrac{13}{16}\cdot\tfrac5{14}=\tfrac9{28}\) identically, so
"\(\mu<5/14\)" *is* "the lens occupies less than the full dual range". It does not.

**Why the \(N^{1/3}\) observation did not mean what it looked like.**
`3-10_lens_cap_attack.md` measured \(\sup ab\le0.46N^{1/3}\) over the whole charged node set,
and that measurement stands. But \(ab\) is a **Farey product of a tree node**, while the table is
charged in **dual products \(hm\)**. These are different quantities, and identifying them is
precisely what R2 would have to do. The direct route shows they are not equal: the Farey products
cap at \(\approx N^{1/3}\), the dual products reach \(N^{5/14}\). So the cap's plausibility came
from conflating the two, and the lattice inequality \(L^3\le\kappa R\) of that note — whatever
its truth — cannot deliver the cap the cost model needs.

## 4. The real barrier: \(10\alpha+4\beta\le3\)

With the cap gone, price the full-\(M\) region honestly. A shell table of the Li type costs
\(N^\alpha M^\beta\), and the correction costs \(L\), so

\[
\text{cost}=\max\big(L,\;N^\alpha M^\beta\big),\qquad M=N/L^2 .
\]

The low forest already forces \(L\le N^{3/10}\), and the table term *decreases* in \(L\), so the
best choice is \(L=N^{3/10}\). Then the table exponent is \(\alpha+\tfrac25\beta\), and

\[
\boxed{\;\text{the lens reaches }3/10\iff 10\alpha+4\beta\le3.\;}
\tag{4.1}
\]

| table | \(\alpha\) | \(\beta\) | balanced \(L\) | \(10\alpha+4\beta\) |
|---|---|---|---|---|
| quartic (§10.2–10.3) | \(1/22\) | \(17/22=0.7727\) | \(N^{9/28}\) | \(39/11=3.5455\) |
| degree five (§10.5) | \(1/32\) | \(13/16=0.8125\) | \(N^{9/28}\) | \(57/16=3.5625\) |

Both fail (4.1) by about 18%, and **both balance at exactly \(9/28\)** — which explains the
coincidence between §10.3 and §10.5 that previously looked accidental: the balance
\(L=N^{(\alpha+\beta)/(1+2\beta)}\) happens to give \(9/28\) for both parameter pairs.

Worse, the trend is the wrong way. Even with \(\alpha\to0\), (4.1) needs \(\beta\le3/4\); the
quartic has \(0.7727\) and the degree-five \(0.8125\), so **raising the table degree increases
\(\beta\) and moves away from the target.** Nothing in this family reaches \(3/10\).

## 5. Status

**Exact:** the reduction (1.1)–(1.3), checked in rational arithmetic; the saddle condition
\(m/h\in(1/Q,Q)\); the balance algebra of §4 and the criterion (4.1).

**Standard but not written out here:** the smoothing cutoff \(hm\lesssim N/L^2\) (box-spline
Fourier decay applied to \(\partial_N\) of the dual phase) and the stationary-phase amplitude
\(N^{3/4}(hm)^{-5/4}\). Both are routine; neither is delicate, and §3's conclusion needs only
that the diagonal terms are not superpolynomially damped and not below \(1/N\), each of which
has a wide margin.

**Conclusion.** Three claims, in increasing order of consequence:

1. The lens needs no Farey recursion and no R2 transfer. (1.3) is the whole of it, reached by
   elementary Euler–Maclaurin, and the dual support is a computation.
2. \(M_{\rm lens}=N/L^2\): the cap is false, the \(29/96\) route is dead, and the
   `3-10_lens_cap_attack.md` programme should be closed rather than continued.
3. **\(9/28\) is a wall for this architecture, not a waypoint.** The lens cannot be priced below
   \(N^{9/28}\) by any table satisfying the Li-type pattern, because (4.1) fails and \(\beta\)
   rises with degree. Reaching \(3/10\) requires a different cost model for the widened dual
   region — not a better cap, and not a higher-degree table.

The \(3/10\) target for the lens is therefore not a matter of finishing the current programme. If
\(9/28\) is a wall, then \(9/28\) — already proved for the Hoying sum by other means — is the
honest exponent for this architecture, and \(3/10\) needs a new idea on the dual side.

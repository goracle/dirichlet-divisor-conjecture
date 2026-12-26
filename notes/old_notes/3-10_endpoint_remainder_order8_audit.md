# Closing the K=8 upper-endpoint ledger with the actual sinc amplitude

**Verdict: CONDITIONAL on one named hypothesis** — the global \(L^1\) symbol lemma (4.8) of
[the incomplete-chirp note](3-10_incomplete_chirp_expansion.md), which that note itself flags as
not yet proved. Everything else asked for in §§1–5 is now closed: the uniform coefficient lemma
is proved with explicit constants for the actual amplitude, the cross-term hierarchy is derived
and its worst case identified, the lattice constant is corrected, the range split is exhaustive,
and the real-amplitude Taylor/paired-sum route is validated to \(10^{-32}\)–\(10^{-43}\).

Final band exponent (asymptotic unchanged, constants now explicit):

| \(N\) | \(10^{20}\) | \(10^{30}\) | \(10^{40}\) | \(10^{60}\) | \(10^{120}\) | asymptotic |
|---|---|---|---|---|---|---|
| \(\theta\) | 0.081881 | 0.083268 | 0.083961 | 0.084655 | 0.085348 | 0.086042 |
| band | **0.131881** | **0.133268** | **0.133961** | **0.134655** | **0.135348** | **0.136042** |

with \(\delta=1/100\); at \(\delta=0\) the asymptote is exactly \(41/480+1/20=13/96=0.135417\).

Script [`q1_q2_scripts/endpoint_order8_audit.py`](q1_q2_scripts/endpoint_order8_audit.py), raw
output [`endpoint_order8_audit.out`](q1_q2_scripts/endpoint_order8_audit.out). \(K=8\)
throughout. No Lean; `corrSum` and the lens/R2 work untouched; no claim about the full \(3/10\)
algorithm.

---

## 1. Uniform stationary coefficients for the actual amplitude

The transformed amplitude is \(G(v)=x_0^2g_{\alpha,r}(v)\),
\(g_{\alpha,r}=zz'\operatorname{sinc}(\alpha/z)^r\), \(z=\rho^2\), with
\(\rho'=\rho/\sqrt{v^2+4}\) and \(\rho(0)=1\). That ODE integrates in closed form:
\[
\boxed{\ \rho(v)=\frac{v+\sqrt{v^2+4}}2,\qquad z(v)=\rho(v)^2=e^{2\,\mathrm{arcsinh}(v/2)} .}
\]
Hence \(z(0)=1\), \(z'(0)=2z(0)/\sqrt4=1\), \(P(0):=(zz')(0)=1\), so \(G(0)=x_0^2\operatorname{sinc}(\alpha)^r\)
— matching (0.2) of the chirp-endpoint note, and verified numerically to 10 digits. The
\(v\to\pm\infty\) expansions (4.4) follow by expanding \(\sqrt{v^2+4}\) on each tail.

> **Lemma 1.1.** For each fixed \(j\le8\), uniformly in \(n,k,N\) on the product cutoff
> \(nk\le M_{\rm prod}\asymp N/h^2\) (so \(0<\alpha\le2\pi h\sqrt{M_{\rm prod}/N}=O(1)\)) and in
> \(r\ge2\),
> \[
> |f_j(0)|=\Big|\frac{G^{(2j)}(0)}{2^jj!}\Big|\le C_jx_0^2r^{2j}.
> \]

*Proof.* Three ingredients, none of them a citation of the earlier sketch.

1. **\(\operatorname{sinc}\) derivatives.** From \(\operatorname{sinc}(x)=\int_0^1\cos(xt)\,dt\),
   \(\operatorname{sinc}^{(i)}(x)=\int_0^1t^i\cos(xt+i\pi/2)\,dt\), so
   \(|\operatorname{sinc}^{(i)}(x)|\le\frac1{i+1}\) for **all real \(x\)** — no non-vanishing
   assumption, which matters because \(\operatorname{sinc}(\alpha)=0\) is reachable at
   \(\alpha=\pi\).
2. **The \(r\)-th power.** With \(\Phi=\operatorname{sinc}(\alpha/z)\), Faà di Bruno gives
   \(|\Phi^{(i)}(0)|\le A_i\) uniformly (the inner function \(\alpha/z\) is analytic with
   \(z(0)=1\) and \(\alpha\le C_0\)), and
   \[
   (\Phi^r)^{(M)}=\sum_{m=1}^{M}(r)_m\!\!\sum_{\text{compositions}}\!\!c\,\Phi^{r-m}\prod\Phi^{(i)},
   \qquad (r)_m\le r^m,\quad|\Phi|\le1,
   \]
   so \(|(\Phi^r)^{(M)}(0)|\le C_M'r^{M}\). The \(|\Phi|\le1\) bound replaces a logarithmic
   derivative and is why no zero of \(\operatorname{sinc}\) obstructs the estimate.
3. **Leibniz.** \(G=x_0^2P\cdot\Phi^r\) with \(P=zz'\) analytic at \(0\), so
   \(|G^{(2j)}(0)|\le x_0^2\sum_i\binom{2j}{i}|P^{(2j-i)}(0)|C_i'r^i\le C_jx_0^2r^{2j}\) for
   \(r\ge1\). \(\blacksquare\)

Also \(f_j(0)=(2j-1)!!\,c_{2j}\) where \(c_i\) are \(G\)'s Taylor coefficients, because the
recurrence acts on coefficients as \(c_t^{(j+1)}=(t+1)c_{t+2}^{(j)}\), which does not mix the
even and odd sublattices — so \(f_j(0)=G^{(2j)}(0)/(2^jj!)\) holds whether or not \(G\) is even
(it is not: \(z'(0)=1\ne0\)).

**Measured \(C_j\)** (max over \(\alpha\in(0,2\pi]\) on a 300-point grid and
\(r\in\{2,4,8,16,32,64\}\), from exact power-series arithmetic on \(z\)):

| \(j\) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| \(C_j\) | 1 | 2.318 | 33.23 | 733.9 | \(1.676\times10^{4}\) | \(2.897\times10^{5}\) | \(2.020\times10^{6}\) | \(7.472\times10^{7}\) | \(1.950\times10^{9}\) |

The maximum is always attained at \(r=2\), confirming \(r^{2j}\) is a genuine upper bound rather
than the true growth. \(C_8\approx2\times10^9\) is large but harmless: §2 shows it is multiplied
by \((r^2/\lambda)^8\le(\log^2N/N^{19/30})^8\).

**Endpoint \(q_j\).** From \(q_j(v)=\int_0^1f_j'(tv)\,dt\),
\[
|q_j(v)|\le\sup_{|w|\le|v|}|f_j'(w)|\le C_j'x_0^2r^{2j+1}
\quad\text{near }0,\qquad
|q_j(v)|\le\frac{2\sup|f_j|}{|v|}\ \text{for large }|v|,
\]
both uniform on either side of \(v_Y=0\), with no singularity at \(v_Y=0\) — the combined
nonsingular expression is used there, never the split pieces (§2).

## 2. The order-eight joint remainder

With \(\Phi_\lambda(v)=(2\lambda)^{-1/2}\Phi(u_v)\), the two residual sources after cancellation
through total order seven are bounded together, never split near \(v_Y=0\):

**(a) \(R_8\) times the stationary series.** \(|R_8(w)|\le|a_8|w^{-17}\),
\(|a_8|=15!!/(2\pi)^9=0.132813\), and \(|s^\ell f_\ell(0)|\le C_\ell x_0^2(r^2/4\pi\lambda)^\ell\),
giving
\[
x_0^2\lambda^{-1/2}|a_8|\,|u_n(k)|^{-17}\sum_{\ell\ge0}C_\ell\Big(\frac{r^2}{4\pi\lambda}\Big)^{\ell}
\ \ll\ x_0^2\lambda^{-1/2}|a_8|\,|u_n(k)|^{-17},
\]
the \(\ell\)-sum being dominated by \(\ell=0\).

**(b) Cross terms \(m+\ell\ge8\), \(m,\ell\le7\).** Each is
\((2\lambda)^{-1/2}a_mu^{-(2m+1)}\cdot s^\ell f_\ell(0)\), so by Lemma 1.1
\[
\ll x_0^2\lambda^{-1/2}|a_m|\,C_\ell\Big(\frac{r^2}{4\pi\lambda}\Big)^{\ell}|u_n(k)|^{-(2m+1)},
\qquad \ell\ge1\ \text{always}.
\]
This is **derived**, not assumed from the power count: the \(|a_m|\) come from the Fresnel
integration by parts and the \(C_\ell(r^2/4\pi\lambda)^\ell\) from Lemma 1.1 with \(|s|=1/4\pi\lambda\).

**Which is worst.** Taking ratios to the \((8,0)\) term,
\(\frac{|a_m|}{|a_8|}C_\ell\big(\frac{r^2}{4\pi\lambda}\big)^\ell U^{16-2m}\), and using
\(\lambda=\sqrt{nNk}\ge nN^{19/30+o(1)}\) on \(k\ge Qn\) with \(r\asymp\log N\) and
\(U=N^\theta\): the maximum over all \((m,\ell)\) with \(m+\ell\ge8\) is attained at
\((m,\ell)=(7,1)\) and is \(O(10^{-12})\) at \(N=10^{30}\). **So \((m,\ell)=(8,0)\) — the pure
Fresnel remainder with the \(\ell=0\) coefficient — is the leading tail term**, which is why it
is kept separate in the ledger. Even \(C_8\approx2\times10^9\) cannot overcome
\((r^2/\lambda)^8\).

**(c) The \(K=8\) recurrence remainder.** Under the global \(L^1\) symbol lemma (4.8), (4.9)
gives \(\|T^KG\|_{L^1}\le\big(\prod_{j\le K}\frac1{2j-1}\big)\|G^{(2K)}\|_{L^1}\ll_Kx_0^2r^{2K}\),
hence (4.10) \(E_{\rm whole}\ll_Kx_0^2r^{2K}\lambda^{-K}\), and (5.1) at \(K=8\):
\[
\sum_{n\ge1}\frac1{n^2}\sum_{k\ge Qn}x_0^2\lambda^{-8}r^{16}
=O\big(r^{16}N^{\,1-19\cdot8/30}\big)
=O\big(N^{-61/15+o(1)}\big)=O(N^{-4.0667+o(1)}),
\]
since \(Q=N^{4/15}\). The logarithmic factor is \(r^{16}=(\log N)^{16}=N^{o(1)}\), because
\(h=L/r\asymp N^{3/10}/\log N\) with \(L=N^{3/10}\) forces \(r\asymp\log N\). Far below \(1/N\).
**This is the step that rests on (4.8).**

## 3. The corrected lattice estimate

On \(k\in[k_0/2,2k_0]\), \(\sqrt k+\sqrt{k_0}\le(1+\sqrt2)\sqrt{k_0}\), so
\[
|u_n(k)|=\frac{\sqrt{2Y}\,|k-k_0|}{\sqrt k+\sqrt{k_0}}
\ \ge\ \frac{\sqrt2}{1+\sqrt2}\,\beta_n|k-k_0|
=(2-\sqrt2)\,\beta_n|d|,\qquad c_1:=2-\sqrt2=0.585786 .
\]
The previous notes used \(|u_n|\ge\beta_n|d|\), too strong by \(1/c_1=1.707\). **Corrected.**
With \(D_0=\max(1,\lceil U/(c_1\beta_n)\rceil)\),
\[
\sum_{|d|\ge D_0}|u_n(k)|^{-17}\ \le\ 2(c_1\beta_nD_0)^{-17}\Big(1+\frac{D_0}{16}\Big),
\]
first lattice point and integral both retained. Verified at ratios 0.820, 0.779, 0.958 across
regimes where each term dominates — no unit-density assumption.

Summing with \(x_0^2\lambda^{-1/2}\ll N^{5/12}n^{-1/2}\), \(\beta_n^{-1}=N^{-1/20}n^{1/2}\) and
\(\sum n^{-2}=\zeta(2)\):
\[
E_{\rm tail}\le C_{\rm tot}\,|a_8|\,N^{11/30}U^{-16},
\qquad C_{\rm tot}=\frac{\zeta(2)}{8c_1}=0.3510,
\]
and \(\theta\ge\big(\tfrac{41}{30}+\delta+\log_N(C_{\rm tot}|a_8|)\big)/16\) gives the table at
the head of this note. The constants drop out asymptotically, so \(13/96\) is unchanged; at
finite \(N\) they help slightly (\(C_{\rm tot}|a_8|=0.0466<1\)).

**Resonant set.** \(|k-k_0|\le1\) contains **three** integers when \(k_0\in\mathbb Z\) (namely
\(k_0-1,k_0,k_0+1\)) and two otherwise — and §5 shows \(k_0\in\mathbb Z\) is the *generic* case
at round \(N\). The direct evaluator uses the combined nonsingular Fresnel-plus-central
expression there; the split \(B_j,R_j\) pieces differ by 51 orders of magnitude at \(j=7\)
(previous note §2), so separating them would require 51+ digits.

**Range split, exhaustive.** Every positive integer \(k\) is charged exactly once:

| range | treatment | cost / size |
|---|---|---|
| \(|k-k_0|\le1\) | combined nonsingular expression, directly | \(3n_{\max}=N^{1/15+o(1)}\) |
| \(|d|>1\), \(|u_n|\le U\) | rest of the direct transition band | \(N^{\theta+1/20+o(1)}\) |
| \(|u_n|>U\), \(k_0/2\le k\le2k_0\) | §3 tail bound | \(O(N^{-1-\delta})\) |
| \(1\le k<k_0/2\) | \(w\gg\sqrt{Yk_0}\), (6.9) | \(O(N^{-11/6})\) |
| \(k>2k_0\) | \(w\gg\sqrt{Yk}\), \(Y^{-17/2}=N^{-3.12}\) | negligible |

## 4. The real smooth amplitude, Taylor-expanded in \(d/k_0\)

The actual nonresonant summand (leading \(\ell=0\) piece, order \(m\)) is
\[
T_m(k)=\underbrace{\frac{nN}{k}\,(nNk)^{-1/4}\operatorname{sinc}(\alpha(k))^{r}a_m
\frac{(\sqrt k+\sqrt{k_0})^{2m+1}}{(2Y)^{m+1/2}}}_{W(k)}\cdot d^{-(2m+1)},
\qquad \alpha(k)=2\pi h\sqrt{\tfrac{nk}N},
\]
so **the whole smooth amplitude**, not merely \((\sqrt k+\sqrt{k_0})^{2m+1}\), is expanded.

**Uniform analytic derivative bound.** \(W\) is analytic on \(|k-k_0|<k_0\) — its only
singularity is \(k=0\) (from \(k^{-1}\), \(k^{-1/4}\), \(\sqrt k\), and \(\sqrt{nk/N}\) inside the
entire function \(\operatorname{sinc}\)). Cauchy on \(|k-k_0|=\eta k_0\) gives
\(|W^{(t)}(k_0)|/t!\le M_\eta(\eta k_0)^{-t}\), so on \(|d|\le\epsilon k_0\) the \(t\)-th Taylor
term is \(\le M_\eta(\epsilon/\eta)^t\): **geometric with ratio \(\epsilon/\eta<1\), hence
\(J=O(\log N)\) terms reach any \(N^{-A}\).**

**Measured** (direct summation of the actual \(T_m\) against the Taylor/closed-form evaluation,
\(m=3\), \(D_1=4000\), 45 digits):

| \(N\) | \(n\) | \(\vartheta\) | \(k_0\) | \(J=2\) | \(J=4\) | \(J=6\) | \(J=8\) |
|---|---|---|---|---|---|---|---|
| \(10^{20}\) | 1 | 0.487011 | 215 443.487 | 3.4e−12 | 5.5e−23 | 3.9e−33 | 2.7e−37 |
| \(10^{20}\) | 7 | 0.409067 | 1 508 104.409 | 6.2e−14 | 2.2e−26 | 1.3e−38 | 2.1e−43 |
| \(10^{20}\) | 21 | 0.227201 | 4 524 313.227 | 2.4e−15 | 2.4e−28 | 2.1e−41 | — |
| \(10^{30}\) | 1 | **0 exact** | 100 000 000 | 4.5e−17 | 3.4e−32 | 2.3e−37 | — |
| \(10^{30}\) | 50 | **0 exact** | 5 000 000 000 | 2.0e−20 | 1.1e−35 | — | — |
| \(10^{40}\) | 1 | 0.127967 | \(4.6416\times10^{10}\) | 5.4e−23 | 2.2e−40 | — | — |

(relative error; dashes are working-precision saturation). \(J=4\)–\(6\) already clears \(1/N\)
at every scale tested.

**The shifted power sums, by regime.** With \(p=2m+1-t\) and \(d=j-\vartheta\), each
\(S_p=\sum_{j\in[-D_1,D_1],\,\text{nonresonant}}(j-\vartheta)^{-p}\) is an \(O(1)\) closed form,
but **three different** ones:

- \(p\ge2\) (i.e. \(t\le2m-1\)): bilateral Hurwitz,
  \(\zeta(p,1-\vartheta)+(-1)^p\vartheta^{-p}+(-1)^p\zeta(p,1+\vartheta)\), minus the resonant
  terms and the two tails \(\zeta(p,D_1{+}1{-}\vartheta)\), \((-1)^p\zeta(p,D_1{+}1{+}\vartheta)\).
- \(p=1\) (\(t=2m\)): digamma,
  \(\big[\psi(D_1{+}1{-}\vartheta)-\psi(2{-}\vartheta)\big]-\big[\psi(D_1{+}1{+}\vartheta)-\psi(1{+}\vartheta)\big]\).
- \(p\le0\) (\(t\ge2m+1\)): Bernoulli,
  \(\big[B_{q+1}(D_1{+}1{-}\vartheta)-B_{q+1}(-D_1{-}\vartheta)\big]/(q+1)\), \(q=-p\).

> **This is the point the assignment warned about.** For \(t\ge2m\) the bilateral series
> **diverges**, so the bilateral identity must not be used there; those terms are evaluated by
> the finite-window digamma and Bernoulli forms instead. No \(O(k_0)\) sum is left unevaluated
> anywhere.

**\(\vartheta=0\).** The resonant set is \(\{-1,0,1\}\) and by antisymmetry
\(S_p=(1+(-1)^p)\sum_{j=2}^{D_1}j^{-p}\): **every odd-\(p\) sum vanishes identically**, and the
even ones are \(2(\zeta(p)-1-\zeta(p,D_1{+}1))\) for \(p\ge2\) and the corresponding Bernoulli
difference otherwise. A separate branch is required; the general-\(\vartheta\) formulas divide
by \(\vartheta\).

## 5. Exact integer parameters

\(Y=\max\{y\in\mathbb N:y^{30}\le N^{11}\}\) by integer binary search (no floating exponentiation):

| \(N\) | \(Y\) | \(Y^{30}\le N^{11}\) | \((Y{+}1)^{30}>N^{11}\) |
|---|---|---|---|
| \(10^{20}\) | 21 544 346 | ✓ | ✓ |
| \(10^{30}\) | **100 000 000 000** \(=10^{11}\) | ✓ | ✓ |
| \(10^{40}\) | 464 158 883 361 277 | ✓ | ✓ |

**The reported bug is confirmed**: the earlier `mpmath`-based route returned
\(Y=99\,999\,999\,999\) at \(N=10^{30}\) in one run of the \(0b713d9\) script and
\(10^{11}\) in another. With exact arithmetic, \(Y=10^{11}\), hence \(Y^2=10^{22}\) and
\(k_0=nN/Y^2=n\cdot10^{8}\) — **integral for every one of the \(n\le100\) active rows**, verified.
All \(k_0\), floors, fractional parts and resonant-set memberships are computed as exact
`Fraction`s; high precision is used only for the transcendental evaluations.

## 6. Verdict: CONDITIONAL

**Closed by this audit** (all four of the previous note's open items):

1. the uniform coefficient lemma for the actual \(x_0^2g_{\alpha,r}\), with explicit constants
   and a proof that does not need \(\operatorname{sinc}\ne0\) (§1) — this was the binding item;
2. the cross-term bound, derived rather than power-counted, with \((8,0)\) shown to dominate and
   \((7,1)\) smaller by \(O(10^{-12})\) (§2);
3. the lattice constant \(2-\sqrt2\), the first-lattice-point comparison, and an exhaustive
   five-way range split (§3);
4. the real-amplitude Taylor/paired-sum route, with \(J=O(\log N)\) proved by Cauchy and
   validated to \(10^{-43}\), all three power-sum regimes in closed form, and the
   \(\vartheta=0\) branch (§4); plus the exact-integer parameter fix (§5).

**The one remaining hypothesis:** the **global \(L^1\) symbol lemma (4.8)**. §2(c)'s
\(O(N^{-61/15+o(1)})\) recurrence remainder follows from it through (4.9)–(4.10) and (5.1); §1
proves the *pointwise* coefficient bounds at \(v=0\), which is a different statement from
\(\|G^{(2K)}\|_{L^1(\mathbb R)}\ll x_0^2r^{2K}\) — the latter needs the tail estimates (4.4)
carried through \(2K=16\) derivatives on both tails. The incomplete-chirp note already records
that its exponent is "conditional on the global L1 symbol lemma". Under the repository
convention this may be carried as an explicit hypothesis, but it is **not proved here and not
proved anywhere in the repo**.

Two smaller items, flagged rather than closed: the \(F_m\) pairing has not been assembled
end-to-end with the full amplitude and its sign convention (§4 validates the \(\ell=0\) leading
piece of the nonresonant lattice, which is where the machinery could fail, but not the complete
package); and the resonant evaluator's own precision requirement — 51+ digits at \(j=7\) — is a
real implementation constraint, not a complexity one.

So: a valid \(N^{0.136+o(1)}\) upper-endpoint evaluator **conditional on (4.8)**, which is a
materially narrower statement than the four-item conditional of the previous note.

## 7. Status of claims

- **Proved here:** \(\rho(v)=(v+\sqrt{v^2+4})/2\) in closed form; Lemma 1.1 and the \(q_j\)
  bounds; \(f_j(0)=G^{(2j)}(0)/(2^jj!)\) for non-even \(G\); the cross-term bound of §2(b); the
  \(2-\sqrt2\) lattice inequality and the \(D_0\) sum comparison; the Cauchy derivative bound and
  geometric Taylor convergence of §4; the three power-sum closed forms and the \(\vartheta=0\)
  antisymmetry.
- **Verified numerically:** the \(C_j\) table; \(f_0(0)/x_0^2=\operatorname{sinc}(\alpha)^r\) to
  10 digits; \(z(0)=z'(0)=P(0)=1\); the worst \((m,\ell)\); the \(D_0\) bound ratios; the §4
  error table at six \((N,n)\) rows including two exact-integral \(\vartheta\); the exact \(Y\)
  values and \(k_0\) integrality.
- **Assumed, named:** the global \(L^1\) symbol lemma (4.8), and through it (4.10) and (5.1).
- **Computed, not proved:** the band-exponent table — an optimisation over the stated inequality
  with explicit \(|a_8|\), \(C_{\rm tot}\), carrying (6.8)'s \(\ll\) constants implicitly.
- **Not tested here:** \(\vartheta\) near 1 (covered at \(\vartheta=0.974\) in the
  \(0b713d9\) note §5) and \(\vartheta\) within \(O(Y^{-2})\) of 0 with \(\vartheta\ne0\); the
  scanned rows gave \(\vartheta\in\{0,0.128,0.227,0.409,0.487\}\).
- **Not claimed:** the full \(3/10\) algorithm.

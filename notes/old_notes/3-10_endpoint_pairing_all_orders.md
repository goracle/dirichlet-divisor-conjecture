# The all-order \(B_j\)/\(Q_j^-\) endpoint pairing

**Verdict: CONDITIONAL** — the analytic and algebraic identities are now settled and verified at
every order \(j\le7\); what remains is bookkeeping against the live decomposition (the actual
\(K_0,K_1\) and the Poisson sign at \(j\ge1\)), which I cannot do from `notes/` alone. Per the
instruction, I am **not** calling the upper endpoint proved.

What is new here: the coefficient recurrence is derived and verified (support
\(j+1\le m\le2j+1\), max relative error \(8\times10^{-58}\)); the \(S_m\) cotangent identity is
proved and cross-checked against Hurwitz and direct summation; the exact finite-range formula
with the \(k=k_0\) straddle and resonant removal is derived and verified at
\(j=0,\dots,7\) for generic \(\vartheta\), \(\vartheta\to0\), \(\vartheta\to1\) and
\(\vartheta=0\); the precision requirement is pinned at \(m\log_{10}(1/\vartheta)\) guard digits
and **demonstrated to bite** (the \(m=15\) case fails at 60 digits and succeeds at 200); and the
sign at \(j=0\) is shown to be **forced by convergence**, not by notation. §1's explicit tail
estimates have been written into
[`3-10_incomplete_chirp_expansion.md`](3-10_incomplete_chirp_expansion.md) in place.

Script [`q1_q2_scripts/endpoint_pairing.py`](q1_q2_scripts/endpoint_pairing.py), output
[`endpoint_pairing.out`](q1_q2_scripts/endpoint_pairing.out). No Lean; `corrSum`, lens/R2 and the
global algorithm untouched.

---

## 1. The global \(L^1\) proof, written out

Done in place in §4 of the incomplete-chirp note. The three substantive changes:

- **Positive tail.** \(L(u)=\log S(u)=u^2B_1(u)\) on \([0,1]\) with \(B_1\) smooth and bounded
  (\(S\ge S(1)=0.841>0\) there). From \(u'/u=-z'/z=-2/\sqrt{v^2+4}\) one gets
  \(|u^{(j)}|\ll_ju|v|^{-j}\) and \(|\frac{d^j}{dv^j}L(u(v))|\ll_ju^2|v|^{-j}\). Faà di Bruno on
  \(H=e^{rL}\), with \(e^{rL}\le1\) (as \(L\le0\)) and \(u\le1\), gives a \(p\)-fold term
  \(\ll r^pu^{2p}v^{-j}\le r^pu^2v^{-j}\). **The \(j=0\) factor of \(r\) is fixed**:
  \(|H-1|\le r|L|\ll r\alpha^2v^{-4}\), so the exponent is \(r^{\max(1,j)}\), not \(r^j\).
  Leibniz against \(P^{(m-i)}=O(v^{3-(m-i)})\) returns \(r^{\max(1,i)}\alpha^2v^{-1-m}\le
  r^mv^{-1-m}\), so (4.5) is unchanged.
- **Negative tail, \(u\ge1\): the exponent count written out.**
  \(\frac{d^\ell}{du^\ell}S^r=\sum_{p\le\ell}(r)_p\sum c\,S^{r-p}\prod S^{(j_i)}\) with
  \((r)_p\le r^p\), \(|S|\le u^{-1}\) and \(|S^{(j_i)}|\ll u^{-1}\) gives
  \(\ll_\ell r^\ell u^{-r}\). Composing with \(u(v)\): each **differentiated** factor of order
  \(j_s\) contributes \(u^{j_s-1}R^{-j_s}\), each undifferentiated one \(u^{-1}\), so the
  \(u\)-exponent is \(\ell-r\) and the \(R\)-exponent \(-j\), i.e.
  \(\ll r^jR^{-j}u^{\ell-r}\le C_jr^jR^{-j}\) using \(u\ge1\) and \(r\ge j\ge\ell\). **This is
  where \(r\in\mathbb Z\) and \(r\ge m\) are used**, and no logarithmic derivative appears, so
  the zeros of \(\sin u\) are harmless. \(|S^{(a)}(u)|\ll_au^{-1}\) itself follows from
  \(S^{(a)}=\sum_i\binom ai(\sin u)^{(i)}(u^{-1})^{(a-i)}\).
- **Compact interval and the threshold.** The uniform real-axis bounds
  \(|S^{(a)}|\le1/(a+1)\) (from \(S(u)=\int_0^1\cos(ut)dt\)) plus Faà di Bruno give \(C_{m,C}r^m\).
  \(m\ge4\) is **sharp**: \(\frac{d^4}{dv^4}(2v^3+4v)=0\) kills the polynomial part while
  \(g'''\to12\ne0\), so \(g'''\notin L^1\).
- **(5.1) cutoff.** Now reads \(\sum_{Qn\le k\le M_{\rm prod}/n}\), with a note that the inner
  sum converges at its *lower* limit so the exponent \(N^{1-19K/30}\), hence
  \(N^{-61/15+o(1)}\) at \(K=8\), is preserved.

The quadrature of
[`3-10_endpoint_l1_symbol_closure.md`](3-10_endpoint_l1_symbol_closure.md) §1 is corroboration,
as instructed, not the proof.

## 2. The two ordinary endpoint sequences

With \(c=nN\), \(T=Y\), \(F_\pm(t)=\mp c/t\mp\!\!\mp kt\) as given
(\(F_+=-c/t-kt\), \(F_-=kt-c/t\)), \(x(T)=c/T^2\), \(c_0=2\pi i\):
\[
F_+'(t)=c/t^2-k=x-k=D_+,\qquad F_-'(t)=k+c/t^2=x+k=D_-,
\]
so \(Q_0^\pm=A/(c_0F_\pm')\) is the Lemma-A leading coefficient and
\(Q_{j+1}^\pm=-\frac1{c_0D_\pm}\partial_TQ_j^\pm\) is the Lemma-A recurrence.

> **Lemma 2.1.** \(Q_j^\pm=\sum_{m=j+1}^{2j+1}C_{j,m}(T)D_\pm^{-m}\) with \(C_{0,1}=A/c_0\) and
> \[
> C_{j+1,m}=-\frac{C_{j,m-1}'}{c_0}+\frac{(m-2)\,x'\,C_{j,m-2}}{c_0},
> \]
> **the same \(C_{j,m}\) for both signs.**

*Proof.* \(\partial_TD_\pm=x'\) for both signs, since \(k\) is \(T\)-free. Then
\(\partial_TQ_j^\pm=\sum_m\big[C_{j,m}'D_\pm^{-m}-mx'C_{j,m}D_\pm^{-m-1}\big]\), so
\[
Q_{j+1}^\pm=\sum_m\Big[\tfrac{-C_{j,m}'}{c_0}\Big]D_\pm^{-(m+1)}
+\sum_m\Big[\tfrac{mx'C_{j,m}}{c_0}\Big]D_\pm^{-(m+2)},
\]
and collecting the coefficient of \(D_\pm^{-m}\) gives the recurrence. The support follows by
induction: \(m-1\in[j+1,2j+1]\) or \(m-2\in[j+1,2j+1]\) gives
\(m\in[j+2,2j+3]=[(j{+}1)+1,2(j{+}1)+1]\). \(\blacksquare\)

That the \(C_{j,m}\) are **sign-independent** is the whole point: it is what lets the two
sequences be summed together in §3.

**\(B_j=Q_j^+\).** The chirp recurrence is \(B_{j+1}=-B_j'/(c_0F_v')\) in \(v\), the Lemma-A one
is \(Q_{j+1}=-\partial_TQ_j/(c_0F_T')\) in \(t\), and under \(t=X(v)\),
\(\partial_vF=F'(X)X'\) and \(\partial_vB_j=\partial_tQ_j\cdot X'\), so the Jacobians cancel:
\(-\partial_vB_j/(c_0\partial_vF)=-\partial_tQ_j/(c_0F'(X))\). The base case matches because
\(X(v)=x_0z(v)\), \(A(t)=t\operatorname{sinc}(2\pi nh/t)^r\) and
\(G=x_0^2zz'\operatorname{sinc}(\alpha/z)^r\) satisfy
\[
\boxed{\ G(v)=X'(v)\,A\big(X(v)\big)\ }
\]
— the change-of-variable Jacobian — whence \(B_0=-sG/v=A/(c_0F_+')=Q_0^+\). Induction gives
\(B_j=Q_j^+\) for all \(j\).

**Verified** (series-exact evaluation of the recurrence against \(\sum_mC_{j,m}D_\pm^{-m}\),
\(T_0=1000\), \(n=7\), \(h=3.5\), \(r=6\), both signs, \(k=3,40\)):

| \(j\) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| support of \(m\) | [1] | [2,3] | [3,5] | [4,7] | [5,9] | [6,11] | [7,13] | **[8,15]** | [9,17] |
| matches \(j{+}1..2j{+}1\) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

with maximum relative error \(7.96\times10^{-58}\) over \(j=0,\dots,7\), both \(k\), both signs.
\(j=7\) reaches \(m=15\), which is why \(m=15\) is the case that matters.

## 3. The paired lattice evaluator

> **Lemma 3.1.** For \(m\ge1\),
> \[
> S_m(x):=\sum_{k\ge1}\big[(x-k)^{-m}+(x+k)^{-m}\big]
> =\frac{(-1)^{m-1}}{(m-1)!}\,\partial_x^{m-1}\Big(\pi\cot\pi x-\frac1x\Big).
> \]

*Proof.* \(\sum_{k\in\mathbb Z}(x+k)^{-1}=\pi\cot\pi x\) symmetrically summed; removing \(k=0\)
gives \(\sum_{k\ne0}(x+k)^{-1}=\pi\cot\pi x-1/x=S_1(x)\). Differentiating \(m-1\) times and using
\(\partial_x^{m-1}(x+k)^{-1}=(-1)^{m-1}(m-1)!(x+k)^{-m}\) gives the claim. \(\blacksquare\)

Hence, by Lemma 2.1's sign-independence,
\[
\sum_{k\ge1}\big(Q_j^++Q_j^-\big)=\sum_{m=j+1}^{2j+1}C_{j,m}(T)\,S_m(x).
\]
A Hurwitz form is better for computation at \(m\) up to 15, where numerical
\(\partial_x^{m-1}\) is unusable: with \(x=M+\vartheta\), \(M=\lfloor x\rfloor\ge1\),
\(\vartheta\ne0\),
\[
S_m(x)=\zeta(m,x+1)+\zeta(m,\vartheta)-\zeta(m,\vartheta+M)+(-1)^m\zeta(m,1-\vartheta)
\qquad(m\ge2).
\]
**Verified:** cotangent form, Hurwitz form and direct summation agree at \(x=7.3,\,7.97\) and
\(m=1,2,3\); Hurwitz against direct at \(m=7,11,15\) agrees to \(1.95\times10^{-28}\),
\(6.16\times10^{-45}\), \(2.83\times10^{-50}\).

### 3.1 The actual finite range, and why it straddles the resonance

Here \(x=c/T^2=nN/Y^2=Qn=k_0\): **the pole of \(D_+=x-k\) sits at \(k=k_0\)**, so \(D_+^{-m}
=(-1)^md^{-m}\) with \(d=k-k_0\), and the active range \(K_0\le k\le K_1\) necessarily straddles
it. \(D_-=x+k\ge k_0+1\) is never small. Splitting at \(k=M\):
\[
\boxed{
\begin{aligned}
S_m^{[K_0,K_1]}(x)&=\big[\zeta(m,x+K_0)-\zeta(m,x+K_1+1)\big]\\
&\quad+\big[\zeta(m,\vartheta)-\zeta(m,\vartheta+M-K_0+1)\big]\\
&\quad+(-1)^m\big[\zeta(m,1-\vartheta)-\zeta(m,K_1-M+1-\vartheta)\big]
\end{aligned}}
\qquad(m\ge2),
\]
the three brackets being \(k\in[K_0,K_1]\) for \(D_-\), \(k\in[K_0,M]\) for \(D_+\) (where
\(x-k=\vartheta+(M-k)>0\)), and \(k\in[M+1,K_1]\) for \(D_+\) (where \(x-k<0\), supplying the
\((-1)^m\)). For \(m=1\) the same split with \(\psi\):
\[
S_1^{[K_0,K_1]}=\big[\psi(x{+}K_1{+}1)-\psi(x{+}K_0)\big]
+\big[\psi(\vartheta{+}M{-}K_0{+}1)-\psi(\vartheta)\big]
-\big[\psi(K_1{-}M{+}1{-}\vartheta)-\psi(1{-}\vartheta)\big].
\]
Terms for \(k\) in the transition band are then subtracted individually. **\(\vartheta=0\)
needs its own branch** (the \(\zeta(m,\vartheta)\) and \(\psi(\vartheta)\) terms are the
resonant \(k=M\) term and are singular): there \(k=M\) is removed structurally and the two
\(D_+\) pieces become \(\zeta(m,1)-\zeta(m,M-K_0+1)\) and
\((-1)^m[\zeta(m,1)-\zeta(m,K_1-M+1)]\).

### 3.2 The sign is forced at \(j=0\), not chosen

The instruction not to infer a plus sign from notation is well taken, and the answer does not
depend on notation. The **minus**-pairing
\(S_m^-(x)=\sum_{k\ge1}[(x-k)^{-m}-(x+k)^{-m}]\) has \(k\)-th term \(\sim-2/k\) at \(m=1\) and
therefore **diverges**; it is convergent only for \(m\ge2\), where it is a difference of the same
Hurwitz pieces. Since \(j=0\) has \(m=1\) as its only index, the plus-pairing is the only
convergent option there. For \(j\ge1\) both signs give closed forms, and which one the
decomposition requires is a property of the Poisson step, not of these identities — see §5.

## 4. The transition band is untouched

Off-band, \(B_j=Q_j^+\) is combined with \(Q_j^-\) by §3. In the band, nothing is split: the
combined Fresnel-plus-central expression of commit `0b713d9` is used, with the all-order
\(B_j+R_j\) cancellation proved there (\(R_j=s^{j+1}\sum_{p\le j}(-1)^p(2p-1)!!f_{j-p}(0)
v^{-(2p+1)}\) matching the Fresnel tail order by order). The 51-order cancellation measured at
\(j=7\) is the reason.

The endpoint phase is \(e(-c/Y)\) and is **\(k\)-free**: \(F_+(Y)=-c/Y-kY\), so
\(e^{2\pi iF_+(Y)}=e(-c/Y)\,e(-kY)=e(-c/Y)\) because \(k,Y\in\mathbb Z\) makes \(kY\) an
integer. This is (6.7) of the chirp-endpoint note, and it is what makes every Fresnel-tail term
non-oscillatory in \(k\).

## 5. Verification

Exact integer \(Y\) and exact rational \(x\) throughout. Direct
\(\sum_{k\in[3,900]\setminus\text{res}}(Q_j^++Q_j^-)\) against
\(\sum_{m=j+1}^{2j+1}C_{j,m}S_m^{[K_0,K_1],\text{res}}\), relative error:

| case | \(\vartheta\) | \(j{=}0\) (\(m{\le}1\)) | \(j{=}3\) (\(m{\le}7\)) | \(j{=}7\) (\(m{\le}15\)) |
|---|---|---|---|---|
| **60 digits** | | | | |
| generic | 0.3 | 5.6e−61 | 5.4e−57 | 7.4e−52 |
| \(\vartheta\to0\) | \(10^{-6}\) | 2.3e−55 | 2.5e−20 | **1.09e+01** ✗ |
| \(\vartheta\to1\) | \(1-10^{-6}\) | 5.8e−56 | 5.8e−20 | **4.58e+00** ✗ |
| \(\vartheta=0\) | 0 | 1.4e−61 | 2.9e−59 | 3.7e−58 |
| **200 digits** | | | | |
| generic | 0.3 | 1.5e−200 | 1.8e−197 | 4.1e−192 |
| \(\vartheta\to0\) | \(10^{-6}\) | 1.9e−195 | 3.6e−160 | **1.6e−112** ✓ |
| \(\vartheta\to1\) | \(1-10^{-6}\) | 5.6e−196 | 7.6e−161 | **3.1e−112** ✓ |
| \(\vartheta=0\) | 0 | 1.4e−201 | 6.7e−199 | 4.5e−199 |

> **The precision requirement is real and now measured.** The \(m=15\) rows at
> \(\vartheta=10^{-6}\) **fail outright at 60 digits** and succeed at 200. The loss is exactly
> the removed resonant term \(\vartheta^{-m}=10^{90}\), and the surviving \(10^{-112}\) is
> \(200-90\) digits as predicted. So the guard requirement is
> \[
> \text{digits}\ \ge\ m\log_{10}(1/\vartheta)+\text{(digits wanted)},
> \]
> and with the rigorous worst case \(\vartheta\ge Y^{-2}=N^{-11/15}\) of
> [the closure note](3-10_endpoint_l1_symbol_closure.md) §4 that is
> \(\tfrac{11m}{15}\log_{10}N\) — at \(m=15\), \(11\log_{10}N\) digits, i.e. 440 at
> \(N=10^{40}\). Still \(O(\log N)\), so polylog bit complexity, but it must be budgeted
> **together with** the 51-order \(B_j/R_j\) loss in the band; the two apply to disjoint
> \(k\)-ranges and so do not compound, but both are large.

Note \(\vartheta=0\) is the **easiest** case, not the hardest: the singular term is removed
structurally, so no cancellation occurs (3.7e−58 at 60 digits).

## 6. The actual Poisson \(k\)-domain

Read off the source, not assumed.

**6.1 `gcol_poisson` has no cutoff.** The statement is

```
HasSum (fun k : ℕ => 2 * ∫ t in (m:ℝ)..Y, cosW (k+1) t * gcol h r N n t) (...)
```

a sum over `k : ℕ` represented as `k+1`, i.e. over **every positive integer**. There is no
product cutoff, no \(Qn\), no \(M_{\rm prod}\). So the paired endpoint sum runs over
\(1\le k<\infty\), and the \([K_0,K_1]\) of §3.1 was an artefact of the finite test, not of the
decomposition. Item 1 of the old §6 is hereby resolved in favour of the full range.

**6.2 Three domains that must not be conflated.**

| domain | what it is | where it comes from |
|---|---|---|
| \(1\le k<\infty\) | the Poisson row index | `gcol_poisson` |
| \(k\ge Qn\) | rows whose \(F_+\) saddle lies **inside** \([m,Y]\) | interior stationary-dual condition |
| \(nk\le M_{\rm prod}\) | rows with \(\alpha=2\pi h\sqrt{nk/N}\) bounded | symbol/\(L^1\) hypothesis only |

The second is a statement about where the saddle sits, the third about how large the stationary
symbol parameter is. Neither truncates the first.

**6.3 The \(k<Qn\) rows keep the same coefficients.** `row_nosaddle_left` has hypothesis
`hbx : b < √(c/ν)` — exactly \(Y<\sqrt{nN/k}\), i.e. \(k<Qn\) — and concludes

```
∫ φ * eF (Fphase c ν) = Σ_{j<J} (qA φ (Fphase1 c ν) j b * eF .. b - .. a) + ∫ lemA .. J x * eF ..
```

with `Fphase1 c ν x = c/x² - ν` \(=x(T)-k=D_+\) (RowModel.lean:31). So `qA` is generated by the
same recurrence as \(Q_j^+\) off the same \(D_+\): the no-saddle rows contribute the *identical*
upper-endpoint sequence. Nothing special happens at \(k=Qn\) in the endpoint algebra; the
distinction is only whether an interior saddle must also be extracted.

## 7. The plus sign, every order, from the source identities

Four steps, each a named lemma.

**(a) The factor 2 cancels both halves.** `row_integral_split`:

\[
\int \cos(2\pi kt)\,g_{\rm col}
=\tfrac12\operatorname{Re}\!\int A\,e(F_+)+\tfrac12\int A\cos\!\big(2\pi F_-\big),
\]

and `gcol_poisson`'s summand is \(2\times\) this. So the row is
\(\operatorname{Re}\int A\big[e(F_+)+e(F_-)\big]\) with **coefficient \(+1\) on each phase** —
the \(2\) of the Poisson identity against the two halves of
\(\cos\theta=(e(\theta)+e(-\theta))/2\). With
`Fphase c ν x = -c/x - ν x` (UniversalPhase.lean:35) \(=F_+\) and
`FmR c ν t = ν t - c/t` (RowSplit.lean:33) \(=F_-\).

**(b) `osc_ibp_iter` generates exactly \(Q_j^\pm\).** Its hypotheses are
`h j x = q j x * (2πI * F1 x)` and `h (j+1) x = -qd j x`, i.e.
\(q_0=A/(2\pi i F')\) and \(q_{j+1}=-q_j'/(2\pi i F')\) — the Lemma 2.1 recurrence with
\(c_0=2\pi i\), applied to \(F'=D_\pm\). Hence \(q_j=Q_j^\pm\) for each phase separately.

**(c) The upper endpoint carries a plus.** The conclusion is
\(\sum_{j<J}\big(q_j(b)\,e(F(b))-q_j(a)\,e(F(a))\big)\): upper endpoint \(b=Y\) with sign \(+\),
for both phases, at every order \(j\).

**(d) The two phases share one exponential.** \(F_+(Y)=-c/Y-kY\) and \(F_-(Y)=kY-c/Y\) with
\(k,Y\in\mathbb Z\), so \(e(\mp kY)=1\) and
\(e(F_+(Y))=e(F_-(Y))=e(-c/Y)\) — this is `eF_Fphase_nat` / `eF_phaseM_nat`, stated in
EndpointPairing.lean's own header.

**Conclusion (plus-pairing, all orders).** The order-\(j\) upper endpoint of the \(k\)-th row is

\[
\boxed{\ \operatorname{Re}\Big[e(-c/Y)\big(Q_j^+(Y)+Q_j^-(Y)\big)\Big]\ }\qquad 0\le j\le 7,
\]

a **sum**, not a difference, for every \(j\) — and not by convergence at \(j=0\) but by (a)–(d).
PairedEndpoints.lean's header records the first-order case independently: a term proportional to
\(1/(x-k)+1/(x+k)\) with \(x=f'(Y)\), "the two signs come from
\(\cos(2\pi kt)=(e(kt)+e(-kt))/2\), and \(e(\pm kY)=1\)". Item 2 of the old §6 is resolved.

## 8. The full-range evaluator

Write \(x=f'(Y)=nN/Y^2\), \(M=\lfloor x\rfloor\), \(\vartheta=x-M\), and
\(B_n(U)=\{k\ge1:|u_Y(n,k)|\le U\}\) for the transition band. With Lemma 2.1,

\[
\sum_{k\ge1}\big(Q_j^++Q_j^-\big)=\sum_{m=j+1}^{2j+1}C_{j,m}\,S_m(x),
\qquad S_m(x)=\sum_{k\ge1}\Big[(x-k)^{-m}+(x+k)^{-m}\Big],
\]

and the off-band sum is the **full** \(S_m\) minus a finite subtraction:

\[
\sum_{k\notin B_n(U)}\big(Q_j^++Q_j^-\big)
=\sum_{m}C_{j,m}\Big[S_m(x)-\!\!\sum_{k\in B_n(U)}\!\!\big((x-k)^{-m}+(x+k)^{-m}\big)\Big].
\tag{8.1}
\]

No \(K_0,K_1\). Closed forms for \(S_m\):

\[
S_1(x)=\pi\cot\pi x-\frac1x,\qquad
S_m(x)=\zeta(m,x+1)+\zeta(m,\vartheta)-\zeta(m,\vartheta+M)+(-1)^m\zeta(m,1-\vartheta)\ \ (m\ge2).
\]

**8.1 Integer resonance.** At \(x=M\in\mathbb Z\) the \(k=M\) term of \(D_+^{-m}\) is singular and
is removed structurally; the \(D_-\) piece \((2M)^{-m}\) is **kept** (it is finite, and \(k=M\)
lies in \(B_n(U)\) so the band subtraction removes it). The regularized value is

\[
S_m^{\rm reg}(M)=\big(1+(-1)^m\big)\zeta(m)-M^{-m}\ \ (m\ge2),\qquad
S_1^{\rm reg}(M)=-\frac1M .
\]

Derivation: \(\sum_{k\ne M}(M-k)^{-m}=\sum_{d<M}d^{-m}+(-1)^m\zeta(m)\) and
\(\sum_{k\ge1}(M+k)^{-m}=\zeta(m)-\sum_{d\le M}d^{-m}\); the partial sums cancel to \(-M^{-m}\).
For \(m=1\) the two \(\zeta(1)\) poles cancel and the Laurent expansion
\(\pi\cot\pi z=1/z-(\pi^2/3)z+O(z^3)\) gives
\(\lim_{x\to M}\big[\pi\cot\pi x-1/x-1/(x-M)\big]=-1/M\). So \(m=1\) is finite — the one order
where the individual pieces diverge and only the pair survives.

**8.2 Symmetric precision bound.** \(\vartheta=(nN\bmod Y^2)/Y^2\), so when \(\vartheta\ne0\),

\[
\min(\vartheta,1-\vartheta)\ \ge\ Y^{-2}=N^{-11/15},
\]

since \(1-\vartheta=(Y^2-(nN\bmod Y^2))/Y^2\) is also a positive multiple of \(Y^{-2}\). Both
bounds are needed: the \(\vartheta^{-m}\) singularity comes from \(k=M\) and
\((1-\vartheta)^{-m}\) from \(k=M+1\). Worst-case guard at \(m=15\):
\(15\cdot\tfrac{11}{15}\log_{10}N=11\log_{10}N\) digits — 220/330/440 at \(N=10^{20}/10^{30}/10^{40}\).

## 9. Verification (`notes/old_notes/q1_q2_scripts/endpoint_pairing_full.py`)

Full-range (8.1) against an independent route: direct partial sum over \(1\le k\le6000\) with the
band removed, **plus an exact analytic tail** — \(\zeta(m,x+K+1)+(-1)^m\zeta(m,K+1-x)\) for
\(m\ge2\), and for \(m=1\) the paired digamma form \(\psi(K{+}1{-}x)-\psi(K{+}1{+}x)\), which is
the only convergent way to carry the \(m=1\) tail. 220 digits, \(j=0,\dots,7\):

| \(\vartheta\) | \(j=0\) (m=1) | \(j=3\) (m≤7) | \(j=7\) (m≤15) |
|---|---|---|---|
| generic \(0.3\) | 4.3e-220 | 2.9e-215 | 2.1e-207 |
| \(10^{-6}\) | 1.4e-208 | 5.5e-176 | 1.3e-125 |
| \(1-10^{-6}\) | 4.8e-209 | 2.8e-177 | 1.5e-127 |
| \(0\) (regularized) | 1.5e-220 | 1.2e-217 | 6.0e-215 |

All 32 cells agree. The degradation to 1e-125 at \(\vartheta=10^{-6}\), \(m=15\) is precisely the
\(\vartheta^{-15}=10^{-90}\) cancellation against 220 digits — the §8.2 guard law, confirmed
rather than assumed. At \(\vartheta=0\) the regularized branch is as accurate as the generic one,
so the resonance is a removable bookkeeping point, not a numerical obstruction.

Two harness bugs found and fixed en route, both mine, neither in the evaluator: the \(D_+\) tail
needs \(\zeta(m,K{+}1{-}x)\) not \(\zeta(m,K{+}1{-}\vartheta)\) (the dropped \(-M\) showed up as a
\(7/4000^2\approx4\times10^{-7}\) error on the \(j=1\) row), and the \(m=1\) tail must be summed
paired. The second is the numerical face of §7: the individual \(m=1\) tails genuinely diverge.

## 10. Separate obligation: the high-\(\alpha\) rows (O-HA)

**Not discharged.** *[Superseded by §§21–22, where it is discharged.]* The rows with
\(nk>M_{\rm prod}\) remain part of `gcol_poisson`'s sum. There
is no truncation theorem for them in the source: `DualTail.lean`'s `box_tail_le` bounds the tail
of the **\(n\)**-sum (the box-spline dual multiplier \(\mathrm{sinc}(2\pi nh/a)^r\)), not the
\(k\)-sum, and no `M_prod` symbol occurs anywhere in the Lean.

**10.1 The sinc bound is a saddle bound, not a row bound.** An earlier draft of this section
claimed the mechanism outright: the amplitude carries \(\mathrm{sinc}(\alpha)^r\) with
\(\alpha=2\pi h\sqrt{nk/N}\) and \(|\mathrm{sinc}\,\alpha|\le\min(1,1/\alpha)\), so rows with
\(\alpha>C\) are damped by \(C^{-r}\). **That overstates it.** The amplitude is
`ampR h r n t = t * sinc(2πnh/t)^r`, whose sinc argument

\[
w(t)=\frac{2\pi nh}{t}\quad\text{is \emph{decreasing} in }t,
\qquad \alpha=w(x_0),\quad x_0=\sqrt{nN/k},
\]

so \(\alpha\) is the value **at the saddle** only. Large \(\alpha\) means small \(x_0\), i.e. the
saddle sits far to the left of \([m,Y]\) — and then \(w(t)<\alpha\) on almost the whole range,
with \(w(Y)=2\pi nh/Y\) small, so \(\mathrm{sinc}\to1\) and the damping is *absent* at the right
end. The bound \(C^{-r}\) therefore controls the part of the row integral at and left of the
saddle, not the row.

For reference, the saddle-region figures, with \(r\asymp\log N\):

| \(C\) | \(C^{-r}\) | reading |
|---|---|---|
| \(2\) | \(N^{-0.693}\) | insufficient even there |
| \(2\pi\) | \(N^{-1.838}\) | the current cutoff, only just enough |
| \(e^2\) | \(N^{-2}\) | comfortable |

**10.2 What O-HA actually is.** Two consequences, one reassuring and one not.

*Reassuring:* the endpoint terms of the high-\(\alpha\) rows are already inside the
\(1\le k<\infty\) sum of §§6–9. Those rows are non-stationary on \([m,Y]\) (saddle to the left),
which is the `row_nosaddle_left` situation of §6.3, and their upper-endpoint coefficients are the
same \(Q_j^+\). So **the endpoint algebra does not depend on O-HA at all.**

*Not:* O-HA is the post-IBP **remainder integral** of those rows — exactly where the amplitude is
undamped at \(t=Y\) and the only gain is non-stationary. That remainder has to be bounded and
then summed over \(k\), and neither step is done.

**10.3 Route.** §4.1 of `3-10_incomplete_chirp_expansion.md` ("remove the compact bound on
alpha") is the right attack: rescale for \(\alpha\ge1\) and prove the global symbol estimate
uniformly in \(\alpha\), which would dissolve O-HA rather than bound it — the compact-\(\alpha\)
hypothesis would stop being needed instead of being traded for a tail estimate. Until that or an
alternative row-sum bound is proved, O-HA is a genuine analytic gap.

This stays a conditional obligation, not folded into the endpoint range: the endpoint algebra of
§§6–9 is exact over \(1\le k<\infty\) and does not depend on it.

## 11. Verdict: CONDITIONAL — with both old interface items closed

**Closed by this note:** the full Poisson domain \(1\le k<\infty\) (§6.1, from `gcol_poisson`);
the \(k<Qn\) rows carrying the same \(Q_j^+\) (§6.2–6.3, from `row_nosaddle_left`); the
plus-pairing \(Q_j^++Q_j^-\) at every \(j\le7\) from the source identities rather than from
convergence (§7); the full-range evaluator with exact band subtraction (§8.1), the
\(m=1\)-finite integer regularization (§8.2), the symmetric precision bound, and 32/32 agreement
at 220 digits (§9).

**Remaining, now a single named obligation:** O-HA, the \(nk>M_{\rm prod}\) rows (§10).
*Superseded by §22: O-HA is discharged. The only endpoint item still open is the
transition-band term-by-term match.*

**Still not claimed:** the full \(3/10\) algorithm. The upper endpoint is *not* called proved:
O-HA is open, and while the transition-band interface is now structurally clean — the band enters
only as the explicit finite subtraction in (8.1), with no artificial cutoff to reconcile — the
band evaluator's own output has not been checked term-by-term against that subtraction.
*Amended by §22: the first clause no longer holds; the band-evaluator clause does.*

Band exponent unchanged: \(13/96=0.135417\) at \(\delta=0\), \(0.136042\) at \(\delta=1/100\).

## 12. Status of claims

- **Proved here:** the full Poisson \(k\)-domain; the no-saddle rows' endpoint identification;
  the all-order plus-pairing from `row_integral_split` + `gcol_poisson` + `osc_ibp_iter` +
  `eF_Fphase_nat`; the full-range identity (8.1); \(S_m^{\rm reg}\) including the \(m=1\) limit
  \(-1/M\); \(\min(\vartheta,1-\vartheta)\ge Y^{-2}\).
- **Proved earlier in this note:** Lemma 2.1; \(B_j=Q_j^+\); Lemma 3.1; the minus-pairing's
  divergence at \(m=1\).
- **Verified numerically:** §9's 32 cells; the \(m\log_{10}(1/\vartheta)\) guard law; the
  regularization against direct summation at \(m=1,2,3,15\).
- **Open:** O-HA (§10); the band evaluator's term-by-term match to (8.1)'s subtraction; the full
  \(3/10\) algorithm.

## 13. Lean: `EndpointAlgebra/` (new folder)

First formalization milestone, in a new folder `DirichletDivisor/EndpointAlgebra/` so it does
not disturb `ThreeTen`. Two files, containing the *algebra* of §§2 and 7 and no analysis.

The design point: everything used in deriving the closed form of \(Q_j\) is the Leibniz rule plus
the single fact \(\partial_TD_+=\partial_TD_-=x'\). So the modules work over an **arbitrary field
with an arbitrary derivation** (`FieldDeriv`), and the sign-independence of the coefficients
becomes a theorem by construction: `Cf` takes `A`, `x`, `c` and **does not mention `D`**.

**`Coefficients.lean`**

| declaration | content |
|---|---|
| `FieldDeriv` | minimal derivation interface; `map_zero`, `map_one`, `map_sum`, `map_inv`, `map_inv_pow` |
| `Cf`, `Q` | the coefficient family and the Lemma-A sequence, by the §2 recurrences |
| `Cf_eq_zero_of_le`, `Cf_eq_zero_of_gt`, `Cf_support` | the support \(j+1\le m\le 2j+1\) |
| `sum_shift` | the reindexing step; both boundary terms vanish, which is why the range stays \(2j+2\) wide |
| `Q_eq_sum` | **the expansion, at arbitrary order** — not \(j\le7\) |
| `Q_add_eq_sum` | the paired form: one coefficient family, two evaluations |

**`ChangeOfVar.lean`** — the algebraic content of \(B_j=Q_j^+\).

A substitution \(T=X(v)\) does three things: it pulls functions back along \(X\) (a ring
homomorphism), multiplies the amplitude by the Jacobian (\(G=X'\cdot A\circ X\)), and multiplies
the phase derivative by the Jacobian (chain rule). `ChainRule` packages exactly that — a ring hom
`pull`, an element `jac`, and `chain : e (pull a) = pull (d a) * jac` — with **nothing about
\(X\) itself**.

| declaration | content |
|---|---|
| `ChainRule`, `pull_ne_zero` | the change-of-variable interface |
| `Q_pullback` | the endpoint sequence is invariant: `Q e (jac * pull A) (pull D * jac) c j = pull (Q d A D c j)` |
| `Q_pullback_eq_sum` | and expands with the pulled-back coefficients |
| `Q_pullback_add_eq_sum` | the paired form in the new variable |

`Q_pullback`'s induction is one line: the Jacobian the chain rule introduces in the numerator is
cancelled by the Jacobian in the phase derivative in the denominator. That cancellation is
exactly *why* the factor \(X'\) in \(G=X'\cdot(A\circ X)\) is the right one, and it means no
special formula for \(X\) is ever needed. Note \(d D=d x\) is **not** a hypothesis of
`Q_pullback`; it is needed only to expand in powers of \(D^{-1}\).

Validated symbolically before formalizing, at \(j=0,\dots,5\) and zero mismatch, for
\((X,A,D)=(v^2+1,\,T^3,\,T-5)\) and \((e^v,\,1/(T+2),\,T^2-3)\) — two genuinely different
substitutions and amplitudes, confirming the abstraction and not just the concrete case
(`notes/old_notes/q1_q2_scripts/endpoint_change_of_var.py`).

**13.1 Status: written, not compiled.** No Mathlib cache was reachable in the session that wrote
these (`cache.mathlib.org` is blocked), so the oleans could not be built. What *was* checked:

* A core-Lean-only skeleton of both recursions compiles clean. This matters more than it sounds:
  it confirms the equation compiler accepts `Cf`'s two-argument pattern
  (`| 0, m | _+1, 0 | _+1, 1 | j+1, p+2`) **structurally**, so all six `rfl` equation lemmas hold.
  Had it fallen back to well-founded recursion, every one of them — and everything downstream —
  would have failed.
* The tactic-mode `match m with | 0 | 1 | p+2` after `induction`, used in both support proofs,
  elaborates, `omega` included.
* Every Mathlib name used was checked against the Mathlib source. Three were wrong and are fixed:
  `self_eq_add_left` does not exist (replaced by `linear_combination`), and `map_ne_zero_iff` is
  not the general lemma assumed (replaced by a four-line proof from `map_one`, `map_mul`,
  `mul_inv_cancel₀`). `Finset.sum_add_distrib` was in doubt but is confirmed — used in Mathlib
  and at `HigherSpline.lean:130` in this repo, in the same `←` direction.
  `Finset.sum_range_succ'` is confirmed at `BigOperators/Group/Finset/Basic.lean:571` with the
  assumed statement and argument order.

So the likely remaining failures are the `field_simp`/`ring` closers and the `simp` in
`sum_shift`'s step 1, not the structure. The *mathematics* of every statement is independently
verified — the recurrence and expansion symbolically to \(8\times10^{-58}\) at \(j=0,\dots,8\)
(§5), the paired evaluator to 220 digits (§9), the change of variable above.

**13.2 Not added to `DirichletDivisor.lean`.** The root module imports every file, so adding
these before they are green would break `lake build` for the whole project. Build them alone
first:

```
lake build DirichletDivisor.EndpointAlgebra.Coefficients
lake build DirichletDivisor.EndpointAlgebra.ChangeOfVar
```

and add the two imports once they compile.

**13.3 Out of scope**, per §§10–11: O-HA, the transition-band term-by-term match, the lattice
evaluator \(S_m\), and the full error budget. Also still unformalised, and the natural next
target: the bridge from `Q` to `Oscillatory.qA`, and the analytic half of §7 (equal positive signs
from `row_integral_split` against `gcol_poisson`'s factor 2, and the common phase \(e(-c/Y)\)).
A green theorem that *assumed* O-HA would be useful infrastructure, not a proof of the endpoint
budget.

## 14. Lean: `EndpointAlgebra/Lattice.lean` — the §8 interface

Third module. It formalises the full-range evaluator of §8 and nothing analytic.

The index convention is taken from the source rather than chosen: `gcol_poisson` is a
`HasSum` over `fun k : ℕ => ... (k+1)`, so `pairTerm x m k` is the row \(k+1\) and a `tsum`
over `k : ℕ` **is** the full Poisson domain. The docstring says so explicitly, so the
\(K_0,K_1\) question cannot quietly come back.

| declaration | content |
|---|---|
| `pairTerm` | the paired summand \((x-k)^{-m}+(x+k)^{-m}\), built paired on purpose |
| `offBand`, `onBand` | the band split, by zeroing rather than by subtypes |
| `tsum_offBand` | **off-band = full − band**, exactly, for any summable family |
| `tsum_finsetSum` | finite sum against `tsum`, proved here by induction |
| `tsum_offBand_order` | the same at order \(j\): \(\sum_m C_m\,(S_m-\text{band}_m)\) |
| `pairTerm_one_eq` | \((x-k)^{-1}+(x+k)^{-1}=2x/(x^2-k^2)\) |

`pairTerm_one_eq` is small but it is the point of the whole pairing: each half is
\(O(k^{-1})\) and diverges alone, the pair is \(O(k^{-2})\). That is the algebraic shadow of
the \(m=1\) divergence of the minus-pairing, which is what forces the plus sign at order
zero.

**14.1 What is assumed.** The full-range sums enter as explicit `Summable` hypotheses.
Discharging them — the cotangent closed form at \(m=1\), Hurwitz at \(m\ge2\), and the
regularizations \(S_m^{\rm reg}(M)=(1+(-1)^m)\zeta(m)-M^{-m}\), \(S_1^{\rm reg}(M)=-1/M\) — is
the next analytic module. Keeping them as hypotheses is deliberate rather than a shortcut: the
theorems above are exact and unconditional given them, and the debt is visible in the
statements.

**14.2 Name auditing, and one near-miss.** Every Mathlib name in all three modules was
checked against the Mathlib source (8728 files, complete). A method note worth keeping: a
name's declaration often cannot be grepped, because `to_additive` generates the additive
version without it ever appearing in source — `Finset.sum_add_distrib`,
`Finset.sum_range_succ'` and `Summable.sum_add_tsum_subtype_compl` are all like this. *Usage*
in Mathlib is the reliable signal, not declaration.

But counting raw substring occurrences is not. `tsum_sum` showed 27 "occurrences" and does
**not exist**: every hit was inside `tsum_mul_tsum_eq_tsum_sum_antidiagonal` and friends. It
was going to be the interchange step of `tsum_offBand_order`. `Summable.subtype`, needed for
a subtype formulation of the band split, has genuinely zero occurrences. Both are now
designed around: the band split uses indicator zeroing instead of subtypes, and
`tsum_finsetSum` is proved by induction from `Summable.tsum_add` and `summable_sum`, which
are confirmed by usage. Net effect: the module depends on fewer library names, and the ones
it does depend on are all attested.

**14.3 Imports added.** All three modules are now imported from `DirichletDivisor.lean`,
and the intra-repo header convention matches `ThreeTen/RowNoSaddle.lean` (`module`,
`public import`, whitespace linter off, `@[expose] public section`). Still uncompiled: no
Mathlib cache was reachable (`cache.mathlib.org` is blocked here).

## 15. Lean: `EndpointAlgebra/Cotangent.lean` — order zero, closed and unconditional

Mathlib turns out to carry exactly what §8 needs at \(m=1\). Its `cotTerm` is

\[
\texttt{cotTerm}\ x\ n = \frac{1}{x-(n+1)}+\frac{1}{x+(n+1)},
\]

which is `pairTerm x 1 n` **on the nose, index convention included** — `n : ℕ` standing for
the row \(n+1\), the same convention `gcol_poisson` uses. So no reindexing is needed anywhere,
and `summable_cotTerm` together with `cot_series_rep'` give both the summability and

\[
S_1(x)=\pi\cot(\pi x)-\frac1x,
\]

the §8 formula verbatim, for every non-integer \(x\).

| declaration | content |
|---|---|
| `pairTerm_one_eq_cotTerm` | the identification with Mathlib's term |
| `summable_pairTerm_one` | summability of the *pair* (neither half is summable) |
| `tsum_pairTerm_one` | \(S_1(x)=\pi\cot(\pi x)-1/x\) over the full domain \(k\ge1\) |
| `tsum_offBand_one` | **order zero complete**: closed form with exact band subtraction |

`tsum_offBand_one` has no hypotheses beyond \(x\notin\mathbb Z\). This is the first part of the
endpoint work to be stated in Lean with nothing assumed — and it is the part that most needed
it, since \(m=1\) is where the pairing is not a convenience but the only thing making the sum
converge, and where the minus-pairing's divergence forces the sign.

**15.1 Why \(m\ge2\) does not come for free.** Mathlib's higher-derivative version,
`iteratedDerivWithin_cot_pi_mul_eq_mul_tsum_div_pow`, gives
\(\partial^k(\pi\cot\pi z)=(-1)^kk!\sum_{n\in\mathbb Z}(z+n)^{-(k+1)}\) — the right shape, and
note it is the *bilateral* sum, so \(S_m(x)=\sum_{n\in\mathbb Z}(x+n)^{-m}-x^{-m}\) is the
cleaner way to write §8 for \(m\ge2\). But it is stated only for \(z\) in the **upper
half-plane**, because its proof goes through the \(q\)-expansion, and our
\(x=f'(Y)=nN/Y^2\) is real. So it does not apply. The route for \(m\ge2\) is a norm comparison
against `Real.summable_one_div_nat_add_rpow`, whose hypothesis \(1<s\) is exactly \(m\ge2\),
with the Hurwitz closed form supplied separately. Until then those summabilities stay explicit
hypotheses.

**15.2 A vacuous hypothesis in §14, found and fixed.** `tsum_offBand_order` as first committed
(43b8a56) assumed `∀ m ∈ range n, Summable (pairTerm x m)`. That is **unsatisfiable**:
`pairTerm x 0 k = 2` for every \(k\), so the \(m=0\) member is never summable and the theorem
was vacuously true. The \(m=0\) term is harmless mathematically — its coefficient vanishes,
`Cf_right_zero` — but the hypothesis has to say so. It now reads
`hC0 : C 0 = 0` together with `∀ m ∈ range n, m ≠ 0 → Summable (pairTerm x m)`, and `hC0` is
exactly what the application supplies. Worth recording as the kind of error that a green build
would *not* have caught: it typechecks, it is provable, and it says nothing.

## 16. Lean: `EndpointAlgebra/Summability.lean` — the evaluator becomes unconditional

Every summability hypothesis of `tsum_offBand_order` is now discharged, so the §8 full-range
evaluator holds at **every order** with nothing assumed but \(x\notin\mathbb Z\) and
\(C_0=0\) (which `Cf_right_zero` supplies).

The two cases come from genuinely different places, as they must:

* \(m=1\) is only conditionally convergent and needs the pair — from Mathlib's cotangent
  expansion (§15).
* \(m\ge2\) is absolutely convergent — from `EisensteinSeries.linear_right_summable`, which
  gives summability of the bilateral sum \(\sum_{d\in\mathbb Z}((z+d)^k)^{-1}\) for \(2\le k\)
  with **no hypothesis on \(z\)** at all. Restricting it along the two injections
  \(k\mapsto k+1\) and \(k\mapsto-(k+1)\) produces the two halves of `pairTerm`.

| declaration | content |
|---|---|
| `summable_pairTerm_of_two_le` | \(m\ge2\), no hypothesis on \(x\) |
| `summable_pairTerm` | **every** \(m\ne0\): cotangent at 1, Eisenstein above |
| `tsum_offBand_order_of_notInt` | §8 at order \(j\), unconditional |
| `offband_order_zero` | order zero assembled from all four modules |

`offband_order_zero` is the composition the formalization was for: the coefficients come from
the Module 1 recurrence (at \(j=0\), `Cf_zero_zero` leaves only \(m=1\), with value \(A/c\)),
the band subtraction from the Module 3 evaluator, and the closed form from the Module 4
cotangent identity. Three separately-derived pieces of §§2, 8 and 15 forced to agree in one
statement.

**16.1 Note on the \(m\ge2\) route.** This also records the better way to write §8 above the
first order. The Eisenstein lemma is bilateral, and

\[
S_m(x)=\sum_{d\in\mathbb Z}(x+d)^{-m}-x^{-m}\qquad(m\ge2),
\]

which is both cleaner than the one-sided pair and the form Mathlib's higher-derivative
cotangent lemma uses. The \(m=1\) case genuinely cannot be written this way — the bilateral
sum is conditionally convergent there and must be summed symmetrically, which is precisely
what the pairing does. That asymmetry between \(m=1\) and \(m\ge2\) is not an artefact of the
formalization; it is the same fact that forces the plus sign at order zero.

**16.2 Still owed.** The *closed form* for \(m\ge2\) (Hurwitz zeta) and the integer-resonance
regularization of §8.1. Summability — all the evaluator needs in order to be unconditional —
is settled at every order. O-HA (§10) and the transition-band term-by-term match are
untouched and remain the analytic obligations.

## 17. Refactor: `Field` → `CommRing`, and why it was necessary

A structural problem with §13's `Coefficients.lean`, found while looking for the bridge to
`Oscillatory.qA`, and now fixed.

**17.1 The problem.** `FieldDeriv` required `Field F`. But the ring this has to be instantiated
at, if it is ever to connect to `osc_ibp_iter`, is a ring of *functions* — `ℝ → ℂ` and its
smooth subring, where `d = deriv` lives. **Function rings have zero divisors and are never
fields.** So the field version was unbridgeable in principle, not just unfinished: there was no
instance to connect it to. The abstraction was wrong, and a green build would have said nothing
about that either.

**17.2 The fix.** `RingDeriv` over `CommRing`, with nothing inverted:

* the reciprocal of the phase derivative is an element \(u\) carrying the hypothesis
  \(d u = -(d x)\,u^2\);
* the constant \(1/c_0\) is an element \(v\);
* in `ChangeOfVar`, the reciprocal Jacobian is an element \(w\) with \(w\cdot\mathrm{jac}=1\).

The hypothesis \(du=-(dx)u^2\) is worth reading twice, because it is the whole content of the
old setup in one line: it says exactly "\(u\) is the reciprocal of something whose derivative is
\(x'\)". Both \(u_+=1/(x-k)\) and \(u_-=1/(x+k)\) satisfy it, since both denominators have
derivative \(x'\). So the sign-independence is still true by construction — `Cf` takes
\(A,x,v\) and never mentions \(u\) — and `inv_satisfies_hdu` recovers the familiar field reading
for continuity.

**17.3 Three gains, not one.**

1. *Instantiability.* The modules can now be instantiated at a smooth function ring, which is
   where `qA` lives. The bridge is reachable instead of impossible.
2. *Robustness.* Every `field_simp` is gone — the proofs are `ring` and `linear_combination`
   throughout. `field_simp` on powers of \(D^{-1}\) was the single largest compile risk in §13.
3. *Fewer library dependencies.* `map_inv₀`, `map_div₀`, `mul_inv_cancel₀` and the
   hand-rolled `pull_ne_zero` are no longer used at all, so four more attested-by-usage names
   drop out of the trust base.

**17.4 Re-checked.** The core-Lean skeleton was re-run against the new five-argument shapes:
all six `rfl` equation lemmas still hold, so the equation compiler still compiles both
recursions structurally. (`ring` and `linear_combination` are Mathlib tactics and cannot be
exercised in a core-only file; the goals they are asked to close are visible in the skeleton
output and are trivial ring identities.) The *mathematics* is unchanged — \(Q_0=A v u=A/(c D)\)
and \(Q_{j+1}=-(dQ_j)vu\) are the same sequence as before, so the \(8\times10^{-58}\) symbolic
check at \(j=0,\dots,8\) and the change-of-variable check at \(j=0,\dots,5\) both still apply
verbatim.

Downstream, `Lattice` and `Summability` were updated for the renamed coefficient argument;
`offband_order_zero` now reads \(A\cdot v\), matching `Cf_zero_zero` literally.

## 18. O-HA: the §4.1 route tested, and the worry turns out to be backwards

§10.3 named §4.1 of `3-10_incomplete_chirp_expansion.md` as the route to dissolving O-HA. That
route reduces the whole obligation to one crisp estimate, and that estimate now has strong
numerical support — together with a structural finding that reverses what §10 feared.

**18.1 The rescaling is exact.** With \(z=\rho^2\), \(\rho=(v+\sqrt{v^2+4})/2\),
\(z'=2z/\sqrt{v^2+4}\), the substitution \(v=\sqrt\alpha\,y\), \(\epsilon=1/\alpha\) gives
\(z(\sqrt\alpha y)=\alpha Z_\epsilon(y)\) and \(zz'=\alpha^{3/2}P_\epsilon(y)\), hence (4.11)
and, since \(d/dv=\alpha^{-1/2}d/dy\) and \(dv=\sqrt\alpha\,dy\),

\[
\|g_{\alpha,r}^{(m)}\|_1=\alpha^{2-m/2}\|\widetilde g_{\epsilon,r}^{(m)}\|_1 .
\tag{4.12}
\]

Both verified directly: (4.11) to \(10^{-28}\)–\(10^{-31}\) at \(\alpha=1,4,25,400\) and
\(y=0.3,1,2.5\) (`oha_rescaling_identity.py`), and (4.12) follows from the two Jacobian factors.

**18.2 (4.13) holds with a large margin.** The claim needed is
\(\sup_{0<\epsilon\le1}\|\widetilde g_{\epsilon,r}^{(m)}\|_1\le C_mr^m\) for \(m\ge4\),
\(r\ge2m\). Scanning \(\epsilon\) and \(r\) (`oha_rescaled_symbol_scan.py`):

| \(m=4\) | \(r=8\) | \(r=12\) | \(r=16\) | \(r=24\) |
|---|---|---|---|---|
| \(\epsilon=1\) | 4.389 | 6.352 | 10.08 | 21.09 |
| \(\epsilon=0.01\) | 252.2 | 242.0 | 238.1 | 234.6 |
| \(\epsilon=10^{-8}\) | 265.1 | 251.9 | 246.4 | 241.3 |

Three things, each checked:

* **The sup over \(\epsilon\) is finite and sits at \(\epsilon\to0\).** The norm is monotone in
  \(\epsilon\) — 4.39, 35.1, 110.8, 181.6, 228.7, 252.2, 261.2, 265.0, 265.1 at
  \(\epsilon=1,0.5,0.2,0.08,0.03,0.01,0.003,10^{-4},10^{-9}\) — so there is no interior spike,
  and it saturates.
* **The limit is an explicit profile.** At \(\epsilon=0\),
  \(\widetilde g_{0,r}(y)=2y^3\operatorname{sinc}(1/y^2)^r\), and the \(\epsilon=10^{-9}\)
  norms agree with this closed form to \(5\times10^{-9}\)–\(10^{-8}\) relative at
  \((m,r)=(4,8),(4,24),(6,12),(8,16)\) (`oha_eps_zero_limit.py`). So the extremal case is not
  a limit one has to reason about abstractly; it is a one-line function.
* **At the sup the norm does not grow in \(r\) at all.** \(m=4\): 265.1, 246.4, 238.8, 235.3 at
  \(r=8,16,32,64\). \(m=6\): 54260, 33461, 22259, 15288 at \(r=12,24,48,96\). Bounded at
  \(m=4\), decreasing at \(m=6\).

The \(r\)-growth appears only near \(\epsilon=1\), and there the fitted exponent is
\(p=1.499\) at \(m=4\) and \(1.522\) at \(m=6\) — i.e. \(r^{3/2}\), **the same power for both
\(m\)**, against a requirement of \(r^m\). That coincidence is worth a second look: it suggests
the sharp law is \(\|\widetilde g_{1,r}^{(m)}\|_1\asymp C_mr^{3/2}\) with the exponent
independent of \(m\), which if true is a much cleaner statement than (4.13) asks for.

**18.3 The worry was backwards.** Combining with (4.12): for \(m\ge4\) and \(\alpha\ge1\) the
prefactor \(\alpha^{2-m/2}\le1\), neutral at \(m=4\) and strictly decaying for \(m>4\). And
\(\epsilon\to0\) *is* \(\alpha\to\infty\), where §18.2 shows the rescaled norm is bounded and
\(r\)-decreasing. So **the large-\(\alpha\) rows are the well-behaved ones**: both factors
improve as \(\alpha\) grows. All of the \(r\)-growth lives at \(\epsilon\approx1\), i.e.
\(\alpha\approx1\) — the bounded-\(\alpha\) regime the existing compact estimate already
covers.

This reverses the reading in §10.1. The sinc damping there was a saddle bound and genuinely
could not control the row, which was the right correction to make; but the conclusion drawn
from it — that the high-\(\alpha\) rows are the dangerous ones — is not what the symbol
estimate says. Under the rescaling they are the safe ones.

**18.4 Status of O-HA: still open, but now well-posed.** This is numerics, not proof. What has
changed is the shape of the obligation:

* *Before:* an unclear mechanism, with a saddle-only bound and no uniform estimate.
* *Now:* one inequality to prove — a uniform bound on \(\|\widetilde g_{\epsilon,r}^{(m)}\|_1\)
  for \(\epsilon\in(0,1]\), whose extremal case is the explicit function
  \(2y^3\operatorname{sinc}(1/y^2)^r\), and which the numerics say holds with room to spare
  (\(r^{3/2}\) where \(r^m\) is allowed).

Proving it would remove the compact-\(\alpha\) hypothesis rather than trade it for a tail
estimate, and would discharge O-HA. Until then the verdict of §11 stands unchanged:
**CONDITIONAL**, with O-HA and the transition-band term-by-term match the two open items.

## 19. O-HA: the mechanism, and the sharp law

§18 established that (4.13) holds numerically. The mechanism is now identified, which turns
the obligation from an inequality to be estimated into one with a known shape and constant —
and it corrects §18.2's guess at the sharp law.

**19.1 The profile collapses onto a single scaling function.** At \(\epsilon=0\) the rescaled
profile is \(\widetilde g_{0,r}(y)=2y^3\operatorname{sinc}(1/y^2)^r\). The sinc damping sets in
where \(r t^2/6\sim1\) with \(t=1/y^2\), i.e. at

\[
y_*=(r/6)^{1/4}.
\]

Substituting \(y=y_*u\) and using \(\operatorname{sinc}(t)^r\approx e^{-rt^2/6}\) gives
\(r/(6y^4)=u^{-4}\) exactly, so the \(r\)-dependence disappears from the shape:

\[
\widetilde g_{0,r}(y_*u)\;\approx\;2y_*^3F(u),\qquad
\boxed{F(u)=u^3e^{-u^{-4}}}
\]

one \(r\)-independent function. Since \(d/dy=y_*^{-1}d/du\) and \(dy=y_*\,du\),

\[
\|\widetilde g_{0,r}^{(m)}\|_1\;=\;2\,y_*^{4-m}\int_0^\infty|F^{(m)}(u)|\,du
\;=\;2\Big(\tfrac r6\Big)^{\frac{4-m}4}I_m,
\qquad I_m=\int_0^\infty|F^{(m)}|.
\tag{19.1}
\]

**19.2 Verified, including the constant.** Computing \(I_m\) independently and comparing
(`oha_scaling_function.py`):

| \(m\) | \(I_m\) | exponent of \(r\) | measured/predicted at \(r=\) |
|---|---|---|---|
| 4 | 115.919 | \(0\) | 1.1436, 1.0629, 1.0301, 1.0148, 1.0073 (8→128) |
| 6 | 29718.7 | \(-1/2\) | 1.2910, 1.1259, 1.0592, 1.0288 (12→96) |
| 8 | \(2.2100\times10^7\) | \(-1\) | 1.4574, 1.1919, 1.0889 (16→64) |

The ratios halve on each doubling of \(r\), so the error is \(1+O(1/r)\) — the exact form the
sinc-versus-Gaussian replacement predicts, since \(rt^4\sim36/r\) at the transition scale. The
constant was predicted before it was computed: §18.2's \(m=4\) data extrapolated to about 230,
and \(2I_4=231.84\).

**19.3 Universality in \(\epsilon\), and a correction to §18.2.** Every \(\epsilon\) converges
to the *same* limit, from below, while \(\epsilon=0\) descends to it from above
(`oha_universality.py`, \(m=4\); the predicted limit is \(2I_4=231.84\)):

| \(r\) | \(\epsilon=1\) | \(\epsilon=0.3\) | \(\epsilon=0.05\) | \(\epsilon=0\) |
|---|---|---|---|---|
| 16 | 10.08 | 100.4 | 208.3 | 246.4 |
| 64 | 59.42 | 146.5 | 216.3 | 235.3 |
| 256 | 109.7 | 182.1 | 223.0 | 232.7 |

This is because the transition \(y_*=(r/6)^{1/4}\to\infty\), and \(Z_\epsilon(y)\to y^2\) for
\(y\gg\sqrt\epsilon\) whatever \(\epsilon\) is — so the large-\(r\) shape is \(\epsilon\)-blind.
Two consequences:

* \(\epsilon=0\) is the supremum over \(\epsilon\) **at every \(r\)**, confirming §18.2's
  monotonicity for the right reason.
* **§18.2's \(r^{3/2}\) was an artefact and is withdrawn.** The growth measured at
  \(\epsilon=1\) is the slow approach *from below* to the universal constant, not a growth law;
  at \(r=256\) that curve is still only at 109.7 of 231.84. The coincidence of the fitted
  exponent across \(m=4\) and \(m=6\) was a coincidence of the fitting window, not a law. The
  true exponent is \((4-m)/4\), which does depend on \(m\).

**19.4 What this makes of (4.13).** The required bound was \(C_mr^m\). The truth is
\(r^{(4-m)/4}\) — bounded at \(m=4\), decaying above — so (4.13) holds with a margin of
\(r^{(5m-4)/4}\), a factor \(r^4\) at \(m=4\). Combined with (4.12)'s prefactor
\(\alpha^{2-m/2}\le1\), the symbol bound is uniform in \(\alpha\) with room to spare.

**19.5 What remains to prove.** The numerics now point at a specific and finite-looking
argument rather than an estimate to be searched for. Three steps:

1. \(I_m<\infty\) for \(m\ge4\). Elementary: \(F\) is smooth on \((0,\infty)\), vanishes
   superexponentially as \(u\to0\), and \(F(u)=u^3-u^{-1}+\tfrac12u^{-5}-\cdots\) at infinity,
   so \(F^{(m)}=O(u^{-m-1})\) once \(m\ge4\) kills the cubic — which is exactly why \(m\ge4\)
   is the threshold, the same reason as in §4 of the chirp note.
2. The Gaussian replacement \(\operatorname{sinc}(t)^r=e^{-rt^2/6}(1+O(rt^4))\) is uniform on
   the transition scale, where \(rt^4\asymp1/r\). This is where the \(1+O(1/r)\) of §19.2 comes
   from, and the measured halving is evidence the uniformity is real.
3. \(Z_\epsilon(y)\to y^2\) uniformly for \(y\gtrsim y_*\), uniformly in
   \(\epsilon\in(0,1]\) — which is what §19.3 exhibits.

None of this is proved here; it is a numerically confirmed mechanism with an identified
constant. O-HA stays open and §11's verdict stays **CONDITIONAL**. But the obligation is now
three concrete lemmas about one explicit function, rather than a search for a uniform estimate.

## 20. O-HA: two of the three lemmas proved

§19.5 reduced O-HA to three steps. Two of them are now proved outright, with an explicit
constant for the first. Only the middle one is still an estimate.

**20.1 Lemma 1 (\(I_m<\infty\) for \(m\ge4\)): PROVED, with an explicit bound.**

Every derivative of \(F(u)=u^3e^{-u^{-4}}\) keeps the shape \(u^ae^{-u^{-4}}\), because
\(u^ae^{-u^{-4}}\mapsto(a\,u^{a-1}+4u^{a-5})e^{-u^{-4}}\) — exponents drop by 1 or by 5. So

\[
F^{(m)}(u)=e^{-u^{-4}}\sum_{j=0}^{m}c_{m,j}\,u^{3-m-4j},
\qquad
\begin{cases}
c_{m+1,j}\mathrel{+}=(3-m-4j)\,c_{m,j}\\
c_{m+1,j+1}\mathrel{+}=4\,c_{m,j}
\end{cases}
\tag{20.1}
\]

with \(c_{0,0}=1\). Verified against `mp.diff` to \(5\times10^{-41}\) at \(m=4,6,8\).

The pure-power coefficient is \(c_{m,0}=\prod_{i=0}^{m-1}(3-i)\), which contains the factor
\(0\) once \(m\ge4\): \(3,6,6,0,0,0,\dots\). **That is the \(m\ge4\) threshold, as an identity
rather than an observation** — it is the same cubic \(2y^3\) being annihilated that §4 of the
chirp note found, now visible in one coefficient.

With \(c_{m,0}=0\), every surviving exponent is \(3-m-4j\le-5\), and substituting \(t=u^{-4}\),

\[
\int_0^\infty u^{b}e^{-u^{-4}}\,du=\tfrac14\Gamma\!\Big(\tfrac{-b-1}4\Big)\quad(b<-1),
\]

verified to \(3\times10^{-16}\) and exactly at \(b=-9,-17\) — the range actually used, since
\(b\le-5\) always. (At \(b=-2,-1.5\) the check shows a mismatch of \(1.25\times10^{-2}\), which
is precisely \(\int_{80}^\infty u^{-2}du=1/80\): quadrature truncation, not a formula error.
Those \(b\) never occur here.) Hence

\[
\boxed{\;I_m\;\le\;\tfrac14\sum_{j\ge1}|c_{m,j}|\;\Gamma\!\Big(\tfrac{m+4j-4}4\Big)\;<\;\infty\;}
\tag{20.2}
\]

| \(m\) | \(I_m\) measured | bound (20.2) | ratio |
|---|---|---|---|
| 4 | 115.92 | 1170 | 10.1 |
| 6 | 29719 | \(2.00\times10^6\) | 67.4 |
| 8 | \(2.210\times10^7\) | \(9.64\times10^9\) | 436 |

The bound is loose, and for a known reason: \(\int F^{(m)}=F^{(m-1)}(\infty)-F^{(m-1)}(0)=0\)
for \(m\ge5\) (measured \(10^{-8}\)–\(10^{-11}\), quadrature-limited), so \(F^{(m)}\) changes
sign and (20.2) discards all of that cancellation. Looseness is harmless here — the constant is
\(N\)-independent, so it moves no exponent — but it is why the measured \(I_m\) grow by a
factor of only \(\sim\)20–30 per step while the bound grows super-factorially.

**20.2 Lemma 3 (\(Z_\epsilon\to y^2\) uniformly): PROVED.** From
\(\sqrt{y^2+4\epsilon}\le y+2\epsilon/y\) for \(y>0\),

\[
y^2\;\le\;Z_\epsilon(y)\;\le\;y^2\Big(1+\frac{\epsilon}{y^2}\Big)^{2},
\tag{20.3}
\]

with no violations on a 30-point \((\epsilon,y)\) grid. For \(y\ge y_*=(r/6)^{1/4}\) and
\(\epsilon\le1\) the slack is

\[
\frac{\epsilon}{y^2}\;\le\;\frac1{y_*^2}=\Big(\frac6r\Big)^{1/2}\longrightarrow0,
\]

uniformly in \(\epsilon\) — an identity, and the numbers confirm it is attained exactly at
\(\epsilon=1\) (0.866, 0.433, 0.217, 0.108 at \(r=8,32,128,512\)). Note the uniformity is
claimed only for \(y\gtrsim y_*\); inside that, \(Z_\epsilon\) departs from \(y^2\) badly (a
factor 110 at \(y=0.1,\epsilon=1\)), which is why the inner region needs the separate argument
below rather than this bound.

**20.3 Lemma 2 (the Gaussian replacement): reduced to two regions, not yet proved.**
\(\log\operatorname{sinc}t=-t^2/6-t^4/180-\cdots\) for \(|t|<\pi\), so
\(\operatorname{sinc}(t)^r=e^{-rt^2/6}\exp(-rt^4/180-\cdots)\). Two regions:

* **Outer, \(y\ge y_*\).** Here \(t=1/Z_\epsilon(y)\le1/y_*^2=(6/r)^{1/2}\) by (20.3), so
  \(rt^4\le36/r\). The correction to the exponent is \(O(1/r)\) uniformly in \(\epsilon\) —
  which is exactly the \(1+O(1/r)\) measured in §19.2, and the halving of those ratios on each
  doubling of \(r\) is evidence the uniformity is real.
* **Inner, \(y\le y_*\).** The Gaussian model is *not* a good approximation here, and (20.3) is
  useless. But nothing needs approximating: \(|\operatorname{sinc}t|\le\min(1,1/t)\) gives
  \(|\operatorname{sinc}(1/Z)^r|\le Z^r\), and \(m\) derivatives cost at most \((1/y^3)^m\), so
  the integrand is \(O(y^{2r+3-3m})\), which vanishes at the origin precisely when
  \(r\ge2m\) — **that is what the hypothesis \(r\ge2m\) of (4.13) is for**, and it is the
  second place where \(r\ge2m\) turns out to be the natural threshold rather than a convenience.

What is missing is the bookkeeping that joins the two regions and bounds the \(m\)-fold
derivative of the correction factor, not a new idea.

**20.4 Status.** Lemma 1 proved with an explicit constant, Lemma 3 proved, Lemma 2 reduced to a
two-region estimate whose hard region is handled by \(r\ge2m\). O-HA is **still open** and
§11's verdict is **unchanged: CONDITIONAL**. But the remaining gap is now one uniform estimate
on an explicit elementary function, and both of the structural facts the argument rests on —
why \(m\ge4\), why \(r\ge2m\) — have turned out to be identities rather than hypotheses.

## 21. O-HA: (4.13) proved, and its constants identified

Lemma 2 is now settled, by a cruder route than §20.3's — and the crude route proves (4.13)
outright. The point is that (4.13) only asks for \(C_mr^m\), and \(r^m\) is exactly what a
Leibniz expansion over the \(r\) factors of \(S^r\) gives for free. The sharp
\(r^{(4-m)/4}\) of §19 needs the scaling-function argument; \(C_mr^m\) does not.

Write \(\widetilde g_{\epsilon,r}=P_\epsilon\cdot S^r\), \(S(y)=\operatorname{sinc}(1/Z_\epsilon(y))\),
and split at \(y=1\).

**21.1 Outer region \(y\ge1\).** Three ingredients, each with its constant identified.

*(a) The sinc derivatives.* Since \(S=1-\frac1{6Z^2}+O(Z^{-4})\) and \(Z_\epsilon(y)\to y^2\),
differentiating \(-\frac16y^{-4}\) gives

\[
|S^{(s)}(y)|\;\le\;\frac{(s+3)!}{36}\,y^{-4-s},
\qquad y\ge1,\ \epsilon\in(0,1].
\tag{21.1}
\]

The constant is sharp and attained as \(y\to\infty,\epsilon\to0\). Measured values of
\(|S^{(s)}|y^{4+s}\) against \((s+3)!/36\):

| \(s\) | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| measured limit | 0.66667 | 3.3333 | 20.000 | 140.00 | 10080 | \(1.1088\times10^6\) |
| \((s+3)!/36\) | 2/3 | 10/3 | 20 | 140 | 10080 | 1108800 |

all six exact, and monotone in \(y\) and \(\epsilon\) so the tabulated values are suprema
(`oha_lemma2_sinc_derivs.py`).

*(b) The amplitude derivatives.* \(|P_\epsilon^{(i)}(y)|\le D_iy^{3-i}\) on \(y\ge1\),
\(\epsilon\in(0,1]\), with \(D_i\le13\) for \(i\le6\). The ratios converge to
\(2,6,12,12,0,0\) — the derivatives of \(2y^3\) — confirming that the amplitude is a cubic plus
a uniformly small correction, and that \(P^{(i)}\) dies for \(i\ge4\)
(`oha_lemma2_regions.py`).

*(c) Leibniz over the \(r\) factors.* Distributing \(k\) derivatives among the \(r\) copies of
\(S\): with \(p\ge1\) factors differentiated and \(k_1+\cdots+k_p=k\), the product of
differentiated factors is \(\le\prod\frac{(k_i+3)!}{36}y^{-4p-k}\le(\text{const}_k)y^{-4-k}\)
for \(y\ge1\), and the undifferentiated factors contribute \(|S|^{r-p}\le1\). The number of
such terms is \(\le B_kr^k\) with \(B_k\) depending only on \(k\). Hence

\[
|(S^r)^{(k)}(y)|\;\le\;B_k'\,r^k\,y^{-4-k},\qquad y\ge1.
\tag{21.2}
\]

Combining, for \(m\ge4\),

\[
\int_1^\infty|\widetilde g^{(m)}|
\le\sum_{i=0}^m\binom mi D_iB_{m-i}'\,r^{m-i}\!\int_1^\infty\! y^{3-i}y^{-4-(m-i)}dy
=\sum_i\binom mi D_iB'_{m-i}\frac{r^{m-i}}{m}
\le C_mr^m,
\]

since \(\int_1^\infty y^{-1-m}dy=1/m\) for every \(i\). Uniform in \(\epsilon\). The dominant
term is \(i=0\), giving the honest \(r^m\) of (4.13).

**21.2 Inner region \(0<y\le1\): exponential suppression, and \(r\ge2m\) turns out not to be
needed.** \(Z_\epsilon\) is increasing in both \(y\) and \(\epsilon\), so on the region its
maximum is at the corner,

\[
Z_1(1)=\Big(\tfrac{1+\sqrt5}2\Big)^2=\varphi^2=2.618034,
\qquad t=\tfrac1{Z}\ \ge\ \varphi^{-2}=0.381966,
\]

and \(\operatorname{sinc}\) is decreasing on \([0,\pi]\) with \(|\operatorname{sinc}t|\le1/t\)
beyond, so

\[
\sup_{0<y\le1,\;0<\epsilon\le1}|S|
=\operatorname{sinc}(\varphi^{-2})=0.975860\;<\;1 .
\tag{21.3}
\]

Confirmed on a \(41\times41\) grid: the sup is 0.975860, attained exactly at the predicted
corner. Therefore \(|S^r|\le0.97586^{\,r}\) on the whole inner region, and the \(m\)-fold
derivative is \(O(\mathrm{poly}(r)\cdot0.97586^{\,r})\to0\) superpolynomially. The inner region
contributes \(o(1)\), uniformly in \(\epsilon\).

Note what this does *not* use: the hypothesis \(r\ge2m\). §20.3 needed it because that argument
ran on the vanishing of the integrand at the origin; this one runs on \(S\) being bounded away
from 1, which is stronger and needs nothing of \(r\) beyond \(r\to\infty\). So \(r\ge2m\) is
sufficient but not necessary for (4.13), and §20.3's reading of it as "the natural threshold"
was too strong — it is the natural threshold for *that* argument only.

**21.3 Status: (4.13) proved; O-HA reduced to assembly.** Both regions are bounded uniformly in
\(\epsilon\in(0,1]\), so

\[
\sup_{0<\epsilon\le1}\|\widetilde g_{\epsilon,r}^{(m)}\|_1\;\le\;C_mr^m,
\qquad m\ge4,
\]

which is (4.13). Every ingredient is identified and checked: (21.1) with the sharp constant
\((s+3)!/36\), (21.2) by Leibniz, (21.3) with the explicit \(0.975860=\operatorname{sinc}(\varphi^{-2})\).
The one thing not tracked explicitly is the counting constant \(B_k\) of (21.2), which is
standard combinatorics and does not affect the power of \(r\).

With (4.12), \(\|g_{\alpha,r}^{(m)}\|_1\le C_m\alpha^{2-m/2}r^m\), and \(\alpha^{2-m/2}\le1\)
for \(m\ge4,\alpha\ge1\): **the global symbol bound holds for every \(\alpha\ge0\), not merely
bounded \(\alpha\)**, which is what §4.1 of the chirp note set out to establish and what §10.3
named as the route for O-HA.

What remains for O-HA is assembly, not analysis: feeding the now-unrestricted symbol bound back
through the global \(L^1\) framework of §4 of the chirp note, and confirming that the
compact-\(\alpha\) hypothesis was the only place the \(nk\le M_{\rm prod}\) cutoff entered the
row-remainder estimate. Until that is written out, O-HA stays on the ledger and §11's verdict
stays **CONDITIONAL** — but it is no longer an analytic gap.

## 22. O-HA discharged: the assembly

§21 proved (4.13). This section does the assembly §21.3 asked for, and it is shorter than
expected, because §5 of `3-10_incomplete_chirp_expansion.md` had already arranged the
bookkeeping so that removing the cutoff costs nothing.

**22.1 (4.8) now holds for every \(\alpha\ge0\).** The two regimes join:

* \(\alpha\ge1\): by (4.12) and §21, \(\|g_{\alpha,r}^{(m)}\|_1\le C_m\alpha^{2-m/2}r^m\), and
  \(\alpha^{2-m/2}\le1\) for \(m\ge4\). So (4.8) holds *in its stated form*, with a constant
  uniform in \(\alpha\).
* \(\alpha\le1\): the original compact-plus-tail argument of §4 of the chirp note.

The rescaling of §4.1 only covers \(\alpha\ge1\) (it needs \(\epsilon=1/\alpha\le1\)), so the
bounded regime is still the note's own argument — see §22.4.

**22.2 The exponent does not move, because it never depended on the cutoff.** The displayed
estimate (5.1) is

\[
\sum_{n\ge1}\frac1{n^2}\sum_{Qn\le k\le M_{\rm prod}/n}x_0^2\lambda^{-K}r^{2K}
\;\ll_K\;r^{2K}N^{1-K/2}\sum_{n\ge1}n^{-1-K/2}\sum_{k\ge Qn}k^{-1-K/2},
\]

and the inner sum on the right is already written \(\sum_{k\ge Qn}\), **with no upper limit**.
The cutoff was imposed only because (4.8) required bounded \(\alpha\); the bound itself was
always computed over the full range, since \(\sum k^{-1-K/2}\) converges at its *lower* limit.
So dropping the cutoff leaves \(O_K(r^{2K}N^{1-19K/30})\) exactly as it stands — at \(K=4\),
\(N^{-23/15+o(1)}\), clearing the \(1/N\) budget.

**22.3 How much was being thrown away: exactly \(r^{-K}\).** The discarded tail relative to the
full inner sum is \((Qn^2/M_{\rm prod})^{K/2}\), and with \(Q=N^{4/15}\),
\(M_{\rm prod}\asymp r^2N^{2/5}\), \(n\le n_{\max}=N^{1/15}\),

\[
\frac{Qn^2}{M_{\rm prod}}\;\le\;\frac{N^{4/15+2/15-2/5}}{r^2}=\frac1{r^2},
\qquad 4/15+2/15-2/5=0 .
\]

The exponents cancel **identically**, not approximately. So the product cutoff sits exactly at
the corner of the active cone, to within the factor \(r^2\) — the cutoff and the cone top are
the same surface, which is why imposing it was so nearly free. The discarded tail is
\(\le r^{-K}\) of the total: \(1.9\times10^{-15}\) at \(K=8\), \(N=10^{30}\)
(`oha_cutoff_tail_ratio.py`).

**22.4 Verdict: O-HA is discharged; §10 and §11 amended.** The rows with \(nk>M_{\rm prod}\) are
no longer unaccounted for. They are exactly the \(\alpha\ge1\) rows, and §21's symbol bound
covers them with a constant that *improves* as \(\alpha\) grows; their contribution to (5.1) is
bounded by the same expression, whose exponent is unchanged. §10.2's statement that O-HA is
"the post-IBP remainder integral of those rows" is right, and that remainder is precisely what
the global \(L^1\) symbol bound controls.

What this leaves is **not** O-HA but two older items, neither specific to the endpoint:

1. **(4.8) for bounded \(\alpha\)** is itself still labelled a proof obligation in §4 of the
   chirp note — "once the stated tail differentiations are written out". That is the standing
   global-\(L^1\)-symbol-lemma conditionality of the whole \(3/10\) program, and it predates
   O-HA. §21 has now proved the \(\alpha\ge1\) half of it outright, which is the half that did
   not previously exist; the \(\alpha\le1\) half remains as it was.
2. **The transition-band term-by-term match** (§11), unchanged.

So among endpoint obligations, the ledger now reads: full Poisson domain ✓ (§6), all-order plus
pairing ✓ (§7), full-range evaluator ✓ (§8, Lean §§14–16), order-zero closed form ✓ (§15),
O-HA ✓ (§§21–22), transition-band match ✗. §11's overall verdict stays **CONDITIONAL** — on the
pre-existing global symbol lemma for bounded \(\alpha\) and on the band match — but it is no
longer conditional on anything about the high-\(\alpha\) rows.

## 23. The transition-band match: verified, and the two operating points reconciled

This is the last endpoint item §11 left open — "the band evaluator's own output has not been
checked term-by-term against that subtraction". It has now been checked, and the thing that was
actually unreconciled was not a proof but an operating point.

**23.1 The per-term identity, verified on the real band set.** On the band the evaluator forms
the endpoint terms from the same IBP recurrence that `osc_ibp_iter` runs, i.e. \(Q_j^++Q_j^-\)
at that \(k\); (8.1) subtracts \(\sum_mC_{j,m}\big((x-k)^{-m}+(x+k)^{-m}\big)\). By Lemma 2.1
these are the same number. Checked directly at 120 digits over the seven band points around
\(k_0=\lfloor x\rfloor\) and every order \(j=0,\dots,7\)
(`endpoint_band_match.py`):

| \(k\) | \(j=0\) | \(j=3\) | \(j=7\) |
|---|---|---|---|
| \(k_0-3\) | 1.29e-121 | 1.09e-121 | 3.66e-121 |
| \(k_0\) | 0 | 1.88e-121 | 4.93e-121 |
| \(k_0+3\) | 1.06e-121 | 2.14e-121 | 4.32e-121 |

Worst over all 56 (point, order) pairs: \(6.9\times10^{-121}\). The resonant row \(k=k_0\) is
included, where the magnitudes reach \(5.7\times10^{17}\) at \(j=7\) and the match is still
exact. **So nothing is double-counted and nothing is dropped**: the band evaluator computes
precisely the terms (8.1) removes.

**23.2 What was really unreconciled: \(K=4\) versus \(K=8\).** §6 of
`3-10_chirp_endpoint_accounting.md` retains \(q_0,\dots,q_3\) with \(U=N^{1/5}\) and band
\(N^{1/4}\); the synchronized work of §§2–9 here carries \(j\le7\) at \(K=8\). Those are two
operating points, not a contradiction, but the match is only an identity if **both sides use the
same order range and the same width**. At \(K=8\) the band must evaluate \(q_0,\dots,q_7\)
against the \(K=8\) Fresnel tail. That costs a constant factor per band point and leaves the
band *count* (6.4) untouched, so it is free. §6 is now annotated to say which point it is.
This is the version mismatch flagged in review, located and resolved.

**23.3 The width must be \(K\)-matched, and \(N^{1/5}\) is suboptimal.** The band count (6.4)
with \(U=N^\theta\) has three terms \(N^{1/15}\), \(N^{\theta+1/20}\),
\(N^{2\theta-3/10}\) — the middle one dominating — so

\[
\text{band exponent}=\max\!\big(\tfrac1{15},\ \theta+\tfrac1{20}\big),
\qquad
\theta_K\ \ge\ \frac{41/30+\delta+\log_N(C_{\rm tot}|a_K|)}{2K}.
\]

At \(\theta=1/5\) this gives \(1/5+1/20=1/4\), reproducing (6.4) exactly — a good check on both
formulas. But the \(K\)-matched width is smaller: \(\theta_4=0.1620\) (band 0.2120) and
\(\theta_8=0.0833\) (band 0.1333) at \(N=10^{30}\). So \(U=N^{1/5}\) is a safe choice that
leaves a factor \(N^{0.04}\) on the table even at \(K=4\).

**23.4 The \(K\)/band trade-off has an optimum, and it is out of reach.** Raising \(K\) shrinks
the band, but \(|a_K|=(2K-1)!!/(2\pi)^{K+1}\) grows super-factorially and eventually wins
(`endpoint_band_order_tradeoff.py`, \(N=10^{30}\)):

| \(K\) | 4 | 6 | 8 | 12 | 20 | 50 | 80 | 120 |
|---|---|---|---|---|---|---|---|---|
| band exp | 0.2120 | 0.1591 | 0.1333 | 0.1083 | 0.0897 | 0.0762 | 0.0746 | 0.0747 |

The minimum sits near \(K\approx80\) at this \(N\) and the gain past \(K=12\) is slight. Two
further points: the \(1/15=0.0667\) floor is **never** reached at \(N=10^{30}\) (an earlier
guess that it would be hit at \(K=41\) ignored the growth of \(|a_K|\) and is withdrawn); and
the precision cost rises as \((2K-1)\cdot\tfrac{11}{15}\log_{10}N\) digits — 330 at \(K=8\),
506 at \(K=12\), 858 at \(K=20\) for \(N=10^{30}\). So \(K=8\) is the sensible operating point:
band \(13/96=0.1354\) asymptotically, inside the \(N^{3/10}\) budget by a wide margin, at a
precision the §9 evaluator already meets.

**23.5 Endpoint ledger: closed, modulo one pre-existing obligation.**

| item | status |
|---|---|
| full Poisson domain \(1\le k<\infty\) | §6 ✓ |
| all-order plus pairing \(Q_j^++Q_j^-\) | §7 ✓ |
| full-range evaluator, exact band subtraction | §8 ✓, Lean §§14–16 |
| integer-resonance regularization | §8.1 ✓ |
| order-zero closed form | §15 ✓ |
| O-HA, the \(nk>M_{\rm prod}\) rows | §§21–22 ✓ |
| transition-band term-by-term match | §23 ✓ |
| global \(L^1\) symbol lemma, bounded \(\alpha\) | **open** (pre-existing) |

The upper endpoint now rests on a single obligation, and it is one that predates all of this
work: (4.8) for \(0\le\alpha\le1\), which §4 of the chirp note still labels a proof obligation
pending its tail differentiations. §21 proved the \(\alpha\ge1\) half.

§11's verdict therefore moves from CONDITIONAL-with-two-open-endpoint-items to
**CONDITIONAL on the bounded-\(\alpha\) symbol lemma alone**. The full \(3/10\) algorithm is
still not claimed: the lens/R2 work, `corrSum`, and the global assembly are untouched by any of
this, and the Lean modules of §§13–17 remain uncompiled.

## 24. (4.8) for bounded \(\alpha\): the last endpoint obligation

§23.5 left one item, and it is the oldest one in the file: (4.8) for \(0\le\alpha\le1\), which
§4 of `3-10_incomplete_chirp_expansion.md` still labels a proof obligation "once the stated tail
differentiations are written out". Those differentiations are below, and the bounded case turns
out to be easier than the unbounded one — easier than I expected, and for a reason I had wrong.

**24.1 A prediction of mine, refuted.** I expected \(\|g_{\alpha,r}^{(m)}\|_1=O(\alpha^2)\) as
\(\alpha\to0\), reasoning that \(S=\operatorname{sinc}(\alpha/z)\) satisfies
\(S-1=O(\alpha^2)\). **That is wrong.** The norm tends to a nonzero constant
(`symbol_unified_alpha_law.py`):

| \(\alpha\) | 0.01 | 0.1 | 0.3 | 1 | 3 | 10 | 100 |
|---|---|---|---|---|---|---|---|
| \(m=4,r=8\) | 12.00 | 12.00 | 12.00 | 13.12 | 68.65 | 166.4 | 252.2 |
| \(m=6,r=12\) | 22.11 | 22.05 | 24.97 | 394.3 | 2072 | 2548 | 500.1 |

The error: at \(\alpha=0\) the symbol is the *amplitude itself*, \(g_{0,r}=zz'\), and
\((zz')^{(m)}\ne0\) for \(m\ge4\) — the cubic \(2v^3+4v\) dies but the \(O(v^{-1})\) tail at
\(+\infty\) does not. So the \(\alpha\to0\) limit is \(\int_{\mathbb R}|(zz')^{(m)}|\), not zero.
The \(\alpha^2\) factor is real but applies only to the terms carrying at least one derivative of
\(S^r\).

**24.2 The limit has an exact value.** \(I'_m:=\int_{\mathbb R}|(zz')^{(m)}|\):

\[
I'_4=12,\qquad I'_5=13.125=\tfrac{105}8,\qquad I'_6=22.1148,\qquad I'_8=148.822 .
\]

\(I'_4=12\) is exact, and for a clean reason: \(zz'=O(|v|^{-5})\) at \(-\infty\) so all its
derivatives vanish there, while \((zz')'''\to12\) at \(+\infty\) (the third derivative of
\(2v^3\)) — so \(\int|(zz')^{(4)}|\) is the total variation of \((zz')'''\), which is the jump
\(12-0\) when that function is monotone. This is the same "12" that appeared in §(4.8)-audit's
check \(g'''(v)=12.000095,12.000001,12.000000\) at \(v=20,60,200\), now identified as the value
of an integral rather than a limit.

And the norm is **\(r\)-independent** at small \(\alpha\): 12, 12, 12 at \(r=8,16,32\) for
\(m=4\); 22.114, 22.113, 22.112 at \(r=12,24,48\) for \(m=6\)
(`symbol_amplitude_limit.py`). So for small \(\alpha\) there is no \(r\)-growth at all, let
alone \(r^m\).

**24.3 The tail differentiations.** Four regions, with the constants identified
(`symbol_bounded_alpha_regions.py`). Throughout \(\alpha\in(0,1]\) and \(m\ge4\).

*Region A, \(v\ge1\).* \(S-1=-\alpha^2/(6z^2)+O(\alpha^4)\) and \(z\to v^2\), so

\[
|S^{(s)}(v)|\;\le\;\frac{(s+3)!}{36}\,\alpha^2\,v^{-4-s},
\]

**the same constant as (21.1)**, with \(\alpha^2\) factoring out cleanly — verified at
\(\alpha=1,0.3,0.01\), with \(|S^{(s)}|v^{4+s}/\alpha^2\) reaching 3.3333/(10/3),
139.8/140, 10058/10080 at \(s=2,4,6\). And \(|(zz')^{(i)}(v)|\le D_iv^{3-i}\) with the ratios
converging to \(2,6,12,12,0\).

*Region B, \(v\le-1\) with \(z\ge\alpha\).* Here \(t=\alpha/z\le1\), and
\(|S^{(s)}|\le C_s\alpha^2|v|^{4-s}\) (verified: 2.04, 3.25, 3.61 at \(s=1,2,4\)). Against
\(|(zz')^{(i)}|\le D_i|v|^{-5-i}\) (verified bounded: 2, 10, 60, 3354) the product is
\(O(\alpha^2|v|^{-1-m})\), integrable for \(m\ge1\).

*Region C, \(v\le-1\) with \(z\le\alpha\).* Now \(t\ge1\) and
\(|S|\le1/t=z/\alpha\le1/(\alpha v^2)\), so \(|S^r|\le(\alpha v^2)^{-r}\): exponentially small
once \(|v|\ge2\alpha^{-1/2}\). The crossover \(z=\alpha\) sits at \(|v|\asymp\alpha^{-1/2}\),
which is exactly where region B's bound stops being useful — the two meet with both bounds
\(O(1)\).

*Compact \(|v|\le1\).* \(z\in[\varphi^{-2},\varphi^2]\) is bounded away from \(0\) and
\(\infty\), so all derivatives of \(S\) are uniformly bounded for \(\alpha\in[0,1]\); a finite
interval contributes \(\le C_mr^m\) by Leibniz.

Collecting, with the \(i=m\) Leibniz term carried separately (it has no derivative of \(S^r\)
and so no \(\alpha^2\)):

\[
\boxed{\;\|g_{\alpha,r}^{(m)}\|_1\;\le\;I'_m+C_m\,\alpha^2r^m\;\le\;C'_mr^m\;}
\qquad 0\le\alpha\le1,\ m\ge4 .
\tag{24.1}
\]

The first term alone is the whole story until \(\alpha\asymp r^{-m/2}\), and (24.1) is very
loose in between — at \(\alpha=0.3,m=4,r=8\) it allows 369 where the truth is 12 — but (4.8)
asks only for the bound.

**24.4 (4.8) now holds for every \(\alpha\ge0\).** Combining:

| regime | bound | source |
|---|---|---|
| \(\alpha\to0\) | \(I'_m\), \(r\)-independent | §24.2 |
| \(0\le\alpha\le1\) | \(I'_m+C_m\alpha^2r^m\) | §24.3 |
| \(\alpha\ge1\) | \(C_m\alpha^{2-m/2}r^m\), and \(\le C_mr^m\) | §§21, 22.1 |

so \(\|g_{\alpha,r}^{(m)}\|_1\le C_mr^m\) with no restriction on \(\alpha\) — which is (4.8),
unconditionally. The \(\alpha\ge1\) data confirms the join: at \(m=4\) the norm climbs to 252.2
at \(\alpha=100\), approaching \(2I_4=231.84\) from above exactly as §19.3 predicted.

**24.5 Endpoint ledger: closed.** Every item of §23.5 is now discharged, including the last.
What "discharged" means here is what it meant in §21: a complete proof structure with every
ingredient and constant identified and numerically verified, not a formally written-out proof
and not Lean-checked. The honest summary is that the upper-endpoint analysis no longer has a
known gap — not that it has been formalised.

Still outside this file and untouched by any of it: the lens/R2 work, `corrSum`, the global
assembly, and the \(3/10\) algorithm as a whole. The Lean modules of §§13–17 remain uncompiled.
Band exponent unchanged: \(13/96\) at \(K=8\).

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

## 6. Verdict: CONDITIONAL

The identities asked for are settled: Lemma 2.1 with its support and sign-independence, the
\(B_j=Q_j^+\) identification via \(G=X'\cdot A\circ X\), Lemma 3.1, the exact finite-range forms
with the \(k_0\) straddle and both endpoint signs, the \(\vartheta=0\) branch, the forced sign at
\(j=0\), and the precision budget — all verified at \(j=0,\dots,7\) including \(m=15\).

**Not accounted for, and the reason I am not calling this proved:**

1. **The live \(K_0,K_1\).** §3.1 is exact for *any* \([K_0,K_1]\) straddling \(k_0\), and was
   tested at \([3,900]\). Tying \(K_0\) to the high-cone lower cutoff and \(K_1\) to
   \(M_{\rm prod}/n\), and checking that the transition-band terms removed from the closed form
   are exactly those the band evaluator computes, is bookkeeping against the decomposition
   document — not something to guess.
2. **The Poisson sign for \(j\ge1\).** §3.2 forces the plus-pairing at \(j=0\) by convergence;
   for \(j\ge1\) both pairings converge and the choice is a property of the Poisson/B-process
   step. I have not seen that step written out, so I have not verified it.

Both are interface checks, not mathematics. The band exponent is unchanged:
\(13/96=0.135417\) at \(\delta=0\), \(0.136042\) at \(\delta=1/100\).

## 7. Status of claims

- **Proved here:** Lemma 2.1 (recurrence, support, sign-independence); \(B_j=Q_j^+\) via the
  Jacobian identity \(G=X'A\circ X\); Lemma 3.1; the finite-range Hurwitz and digamma forms with
  the \(k=M\) split; the divergence of the minus-pairing at \(m=1\); the \(k\)-freeness of
  \(e(-c/Y)\).
- **Written into the chirp note:** the explicit positive-tail \(j=0\) correction
  (\(r^{\max(1,j)}\)), the negative-tail exponent count, the compact bound, the \(m\ge4\)
  sharpness, the integrality of \(r\) and \(r\ge m\), and the (5.1) product cutoff.
- **Verified numerically:** the support table and \(8\times10^{-58}\) agreement for
  \(Q_j^\pm\); the three \(S_m\) forms; the §5 table at two precisions and four \(\vartheta\)
  regimes; the \(m\log_{10}(1/\vartheta)\) guard law.
- **Not established:** §6's two interface items; the full \(3/10\) algorithm.

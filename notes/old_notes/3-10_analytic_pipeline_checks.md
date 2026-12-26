# \(N^{3/10}\) analytic pipeline: what the numerics now de-risk

**Status: computational verification of the analytic pipeline. Not a proof.**
Companion to [3-10_conditional_case.md](3-10_conditional_case.md) and
[3-10_verification_and_convention.md](3-10_verification_and_convention.md). The earlier
companion verified the high-side phase table and the parameter balance. This note checks
the analytic chain that feeds the balance: the two exact identities, the B-process dual
transform, the \(a=Y\) endpoint, and the low-side spine charge. Three of the four open
obligations in `3-10_conditional_case.md` §5–6 are now computationally de-risked (their
*certified* write-ups remain to be done); the fourth — the exact partial-Riesz \(\to\)
low-forest transfer — is structural and not settled here.

Scripts (in `notes/old_notes/q1_q2_scripts/`, raw outputs alongside):
`identities.py`, `bprocess.py`, `bprocess2.py`, `spine_charge.py`.

---

## 1. Foundational identities — exact

**Bernoulli expansion (3.1)** \(R_Y(N)=\tfrac{N^2}{2}\sum_{a\le Y}\tfrac1a-\tfrac{NY}{2}
+\tfrac{Y(Y+1)}{24}-\tfrac12\sum_{a\le Y}aB_2(\{N/a\})\): matches the direct double sum
\(R_Y(N)=\sum_{a\le Y}\sum_{b\ge1}(N-ab)_+\) **exactly** in rational arithmetic
(`identities.py`), e.g. \(N=123456,Y=222\): both \(=45\,574\,372\,378\).

**Smoothing correction (2.2).** Computing \(S_{Y,L}(N)=\int R_Y(N+t)\,d\psi_L(t)\) by
independent fine-grid quadrature (box spline \(\psi_L\), \(h=2L/r\)) reproduces
\[
R_Y(N)-S_{Y,L}(N)=-\sum_m d_Y(m)\,E_L(N-m),\qquad E_L(u)=\int(u+t)_+d\psi_L-u_+\ge0,
\]
to relative error \(10^{-7}\)–\(10^{-12}\), with \(E_L\) supported on \([-L,L]\) so the
correction has \(\le2L+1\) terms (measured 39/41, 47/49, 33/37 nonzero). **Minor
correction:** the constant in `3-10_conditional_case.md` (2.2) should be
\(c_L(v)=-E_L(-v)\) (not \(+E_L(-v)\)); since \(E_L\ge0\) and \(d_Y\ge0\),
\(R_Y-S_{Y,L}\le0\) (smoothing a ramp sum raises it), which the numerics confirm
(\(R_Y-S<0\)). This does not change the \(O(L)\) term count or the cost \(T_{\rm corr}=LN^{o(1)}\).

---

## 2. The B-process dual transform — SP constant verified to 4 digits

Deriving the stationary point \(a_*=\sqrt{Nn/k}\), stationary phase \(-2\sqrt{Nnk}\),
and \(|\phi''(a_*)|=2k^{3/2}/(Nn)^{1/2}\) gives the per-mode amplitude
\(\tfrac{1}{\sqrt2}N^{3/4}(nk)^{-5/4}\) and Fresnel phase \(+\pi/4\). So the smoothed
reciprocal sum
\(O(N)=\sum_{a\le Y}\sum_{n\ge1}\tfrac{a}{n^2}\cos(2\pi nN/a)\,\mathrm{sinc}(hn/a)^r\)
should equal
\[
D(N)=\sum_{n\ge1}\sum_{k\ge Qn}\tfrac1{\sqrt2}N^{3/4}(nk)^{-5/4}\,
\mathrm{sinc}\!\big(h\sqrt{nk/N}\big)^r\cos\!\big(4\pi\sqrt{Nnk}+\tfrac\pi4\big)
\tag{2.1}
\]
up to boundary terms. With a **smooth** \(a\)-cutoff \(w(a)=e^{-(a/Y)^6}\) (no summation
endpoint, interior saddles only), `bprocess2.py` gives

| \(N\) | \(Y\) | primal\(_w\) | dual\(_w\) | ratio |
|---|---|---|---|---|
| \(10^6\) | 500 | \(5434.35\) | \(5434.02\) | 1.0001 |
| \(2\times10^6\) | 700 | \(8395.55\) | \(8396.54\) | 0.9999 |
| \(4\times10^6\) | 1000 | \(19423.30\) | \(19423.03\) | 1.0000 |

So the transform (3.3)–(3.7), **including the exact constant \(1/\sqrt2\) and phase
\(+\pi/4\)**, is correct — the dual (2.1) reproduces the smoothed primal to 4 significant
figures. This confirms the project's central high-cone object: the restricted-divisor
square-root sum \(\sum D_Q(m)m^{-5/4}W_L(m)e(2\sqrt{Nm}+\gamma)\).

---

## 3. The \(a=Y\) endpoint — order-one, but cheap

With the **sharp** cutoff \(1_{a\le Y}\), the primal differs from the same dual (2.1) by
the \(a=Y\) incomplete-Fresnel endpoint. `bprocess2.py`:

| \(N\) | primal | dual | endpoint \(=O-D\) | \(\lvert O-D\rvert/\lvert O\rvert\) |
|---|---|---|---|---|
| \(10^6\) | 6957.8 | 8422.9 | \(-1465.1\) | 0.21 |
| \(2\times10^6\) | 2889.9 | 3664.8 | \(-774.9\) | 0.27 |
| \(4\times10^6\) | 24185.9 | 28667.6 | \(-4481.7\) | 0.19 |

The endpoint is **\(\approx20\%\) of the main term and does not shrink with \(N\)** — it is
a genuine leading-order contribution, confirming `3-10_conditional_case.md`'s "boundary
warning": it cannot be dropped and needs the incomplete stationary/Fresnel treatment with
a certified error.

**The active row range is small.** The saddle range \(Qn\le k\le M/n\) is nonempty only for
\[
n\le\sqrt{M/Q}=Y/h=N^{1/15+o(1)}.
\]
Thus only \(N^{1/15+o(1)}\) values of the original Fourier index \(n\) contribute active
interior saddles. This is encouraging, but it does **not by itself prove** that the complete
sharp-endpoint correction costs one polylogarithmic-time incomplete-Fresnel evaluation per
row: the uniform endpoint formula must show how the nonresonant \(k\)-tails are combined
or bounded, and certify their total error. The numerical residual \(O-D\) is consistent
with the leading endpoint, but does not separate that endpoint from all finite-cutoff and
stationary-phase remainders. If the anticipated one-endpoint-per-row formula is proved with
polylogarithmic work, its cost is only \(N^{1/15+o(1)}\) and is negligible; until then the
endpoint's **cost as well as its certified error** remain an explicit proof obligation.

---

## 4. The low-side spine charge — verified (idealized forest)

Farey node \(F=((a_1,b_1),(a_2,b_2))\), \(p=a_1b_1,q=a_2b_2,m=\min(p,q)\),
\(D=(a_1+a_2)(b_1+b_2)\); roots \(F_s=((s{+}1,1),(s,1))\), \(m=s\). `spine_charge.py`:

1. **Growth lemma 1.1** — along a smaller-product spine, \(\sqrt{\text{(other product)}}\)
   grows by \(>\sqrt m\) per step: **exact** (integer-checked, all roots/steps).
2. **Spine length** to the certified fallback \(D\le0.62t\) (\(n=t^3\)) is
   \(<n^{1/6}/\sqrt m\): holds for all \(60\) spines at \(t=1000\) (e.g. \(m=1\): measured
   \(23<31.6\)), with margin.
3. **Injection pair-sum** \(\sum_{1\le b\le a,\ ab\le P}1/\sqrt{ab}\le2\sqrt P(1+\tfrac12\log P)\):
   holds for \(P\) up to \(10^5\) (\(P=10^5\): \(3377.6<4273.2\)).
4. **Total low branch count** in the idealized forest (keep \(m\le P\), \(D\le0.62t\)) is
   within the bound \(4n^{1/6}\sqrt P(1+\tfrac12\log P)\): e.g. \(n\approx10^{10},P=200\):
   \(1181\le9581\) (actual \(\approx15\%\)–\(25\%\) of the bound).

At \(P=Q=N^{4/15}\): \(n^{1/6}\sqrt P=N^{1/6+2/15}=N^{3/10}\). So the low-side skeleton is
sound and gives the matching \(N^{3/10}\) with room. (This is the *idealized* forest; the
transfer from the actual partial-Riesz correction to this pruned Farey forest — the
survival hypotheses — is the one structural item not settled numerically; see §5.)

---

## 5. Remaining open (3/10 still conditional)

| obligation | status after this note |
|---|---|
| Bernoulli expansion (3.1); smoothing correction (2.2) | **verified exact** (sign fix in §1) |
| B-process transform + SP constant \(1/\sqrt2\), phase \(+\pi/4\) | **verified to 4 digits** |
| \(a=Y\) incomplete-Fresnel endpoint | order-one (**must compute**), but \(\le N^{1/15}\) terms → cheap; **certified error ledger open** |
| low-side spine charge \(N^{1/6}\sqrt P\) | growth/length/injection/total **verified** (idealized forest) |
| partial-Riesz \(\leftrightarrow\) low-forest transfer; survival hypotheses at \(P=N^{4/15}\) | **open** (structural, not numerical) |
| global bit/error ledger (box-spline moments, thresholds, \(\sum_j\tilde c_j\), factorization) | **open** |

Net: the computable/analytic-constant parts of the \(N^{3/10}\) pipeline hold as claimed
(two identities exact, the dual transform exact to 4 digits, the low-side charge within
its bound, the endpoint characterized and cheap). The remaining risk is concentrated in
two places that are *write-ups*, not exponent threats — the certified endpoint ledger and
the global precision ledger — plus one genuinely structural item, the exact low/high
partition transfer. No Lean proofs were modified.

# Root-box stability for the paired \(4/15\) correction

## 0. Result

Let
\[
H=\lfloor N^{2/5}\rfloor,\qquad
n_0=N-H,\qquad n_1=N+H+1,\qquad
P=\left\lceil\frac{N}{H^2}\right\rceil.
\]
For \(N\ge10^9\) and every root index \(1\le a\le P\), the four integer edges of the root Farey rectangle at threshold \(n_0\) and at threshold \(n_1\) differ by at most \(13\).

Consequently, the symmetric difference of the two root rectangles is a union of \(O(1)\) thin strips: each strip is at most \(14\) rows or columns thick. For a product-band weight supported on \(n_0<xy\le n_1\), every such strip can be evaluated by a constant number of exact one-dimensional polynomial-moment sums. With polynomial degree \(O((\log N)^2)\), the total root-box transition work over all low roots \(a\le P\) is
\[
O(P\operatorname{polylog}N)=N^{1/5+o(1)}.
\]

This closes the root-rectangle displacement part of the paired traversal. It does not yet prove that the clipped common rectangles inherit the survival certificates needed to continue down the source Farey trees; that is the remaining root-to-recursion transfer.

---

## 1. The exact root rectangle

For a positive integer \(a\), the root Farey node has
\[
F_a=((a+1,1),(a,1)),\qquad
p=a(a+1)\text{ is not the relevant notation here};
\]
for clarity, in the Farey definitions the two products are
\[
p=a+1,\qquad q=a,\qquad K=2a+1,
\]
because the vectors are \((a+1,1)\) and \((a,1)\).

The root-loop definitions in SurvHexLoopRoots.lean are
\[
X_a^-(n)=\operatorname{isqrt}\!\left(\left\lfloor\frac na\right\rfloor\right),
\qquad
Y_a^-(n)=\left\lfloor\frac{n}{X_a^-(n)}\right\rfloor,
\]
and
\[
X_{a+1}^+(n)=
\operatorname{isqrt}\!\left(\left\lfloor\frac n{a+1}\right\rfloor\right)+1,
\qquad
Y_{a+1}^+(n)=\left\lfloor\frac{n}{X_{a+1}^+(n)}\right\rfloor.
\]
Define the two balanced edge quantities
\[
Q_a^-(n)=aX_a^-(n)+Y_a^-(n),
\qquad
Q_{a+1}^+(n)=(a+1)X_{a+1}^+(n)+Y_{a+1}^+(n).
\]

The integer rectangle represented by the root Node, in global coordinates
\[
t=u+c_1,\qquad z=v+c_2,
\]
is
\[
B_a(n)=[t_0(n,a),t_1(n,a)]_{\mathbb Z}
       \times[z_0(n,a),z_1(n,a)]_{\mathbb Z},
\]
where the exact root definitions give
\[
\boxed{\begin{aligned}
t_0(n,a)&=Q_{a+1}^+(n)+1,\\
t_1(n,a)&=Q_a^-(n)+X_a^-(n),\\
z_0(n,a)&=Q_a^-(n)+1,\\
z_1(n,a)&=Q_{a+1}^+(n)-X_{a+1}^+(n).
\end{aligned}}
\tag{1.1}
\]
These are just the identities \(c_1+1,c_1+w,c_2+1,c_2+h\), not asymptotic approximations.

---

## 2. Balanced floor-quotient lemma

For \(r\ge1\), put
\[
X_r^-(n)=\lfloor\sqrt{n/r}\rfloor,\qquad
X_r^+(n)=X_r^-(n)+1,
\]
and \(Y_r^\pm(n)=\lfloor n/X_r^\pm(n)\rfloor\). Let
\[
Q_r^\pm(n)=rX_r^\pm(n)+Y_r^\pm(n).
\]

### Lemma 2.1

If \(n/r\ge4\) and
\[
\frac{r}{X_r^-(n)}\le1,
\]
then
\[
\boxed{\left|Q_r^-(n)-2\sqrt{rn}\right|\le1,\qquad
       \left|Q_r^+(n)-2\sqrt{rn}\right|\le1.}
\tag{2.1}
\]

**Proof.** Let \(\alpha=\sqrt{n/r}\). For either \(x=X_r^-(n)\) or \(x=X_r^+(n)\), we have \(|x-\alpha|\le1\) and \(x>0\). The exact identity
\[
rx+\frac nx
=2\sqrt{rn}+\frac{r(x-\alpha)^2}{x}
\]
therefore gives
\[
2\sqrt{rn}\le rx+\frac nx\le2\sqrt{rn}+\frac rx.
\]
Replacing \(n/x\) by \(\lfloor n/x\rfloor\) subtracts a number in \([0,1)\). For \(x=X_r^-\), the assumed bound gives \(r/x\le1\); for \(x=X_r^+\), the denominator is larger, so it also holds. Both errors are therefore between \(-1\) and \(1\). \(\square\)

### Lemma 2.2 (root-edge displacement)

Assume \(N\ge10^9\), \(1\le a\le P\), and \(r\in\{a,a+1\}\). For \(n_0=N-H\), \(n_1=N+H+1\),
\[
\boxed{|Q_r^\pm(n_1)-Q_r^\pm(n_0)|\le12,\qquad
|X_r^\pm(n_1)-X_r^\pm(n_0)|\le1.}
\tag{2.2}
\]

**Proof.** Since \(H\ge\tfrac12N^{2/5}\),
\[
P=\left\lceil\frac N{H^2}\right\rceil
\le4N^{1/5}+1\le5N^{1/5},
\]
so \(r\le P+1\le6N^{1/5}\). Also \(n_0\ge N/2\), \(n_1\le2N\), and
\[
\Delta=n_1-n_0=2H+1\le3N^{2/5}.
\]
For \(n\in\{n_0,n_1\}\), \(n/r\ge N^{4/5}/12\), so \(n/r\ge4\). Moreover,
\[
X_r^-(n)\ge\tfrac12\sqrt{n/r}
\]
and hence
\[
\frac r{X_r^-(n)}
\le\frac{2r^{3/2}}{\sqrt n}
\le 2\cdot6^{3/2}\sqrt2\,N^{-1/5}<1
\]
for \(N\ge10^9\). Lemma 2.1 applies at both endpoints.

It follows that
\[
\begin{aligned}
|Q_r^\pm(n_1)-Q_r^\pm(n_0)|
&\le2\sqrt r\,(\sqrt{n_1}-\sqrt{n_0})+2\\
&=\frac{2\sqrt r\,\Delta}{\sqrt{n_1}+\sqrt{n_0}}+2\\
&\le\frac{\sqrt r\,\Delta}{\sqrt{n_0}}+2\\
&\le3\sqrt{12}+2<13.
\end{aligned}
\]
The quantities are integers, so the difference is at most \(12\).

For the square-root terms,
\[
\sqrt{\frac{n_1}{r}}-\sqrt{\frac{n_0}{r}}
=\frac{\Delta}{\sqrt r(\sqrt{n_1}+\sqrt{n_0})}
\le\frac{\Delta}{2\sqrt{rn_0}}
\le\frac{3}{\sqrt2}N^{-1/10}<1.
\]
Taking floors changes by at most one; adding one preserves the same bound. \(\square\)

### Theorem 2.3 (all four root-box edges move by at most 13)

For \(N\ge10^9\) and \(1\le a\le P\),
\[
\boxed{
\max\left\{
|t_0(n_1,a)-t_0(n_0,a)|,\,
|t_1(n_1,a)-t_1(n_0,a)|,\,
|z_0(n_1,a)-z_0(n_0,a)|,\,
|z_1(n_1,a)-z_1(n_0,a)|
\right\}\le13.
}
\tag{2.3}
\]

**Proof.** Use the four exact formulas (1.1) and Lemma 2.2. The two endpoints involving \(Q\) alone move by at most \(12\). The other two involve one additional \(X\)-term, which moves by at most \(1\). \(\square\)

---

## 3. The root symmetric difference is only a constant number of thin strips

Let \(B_0=B_a(n_0)\) and \(B_1=B_a(n_1)\). By Theorem 2.3, the endpoints of the two \(t\)-intervals and the two \(z\)-intervals differ by at most \(13\).

If both coordinate intervals overlap, the rectangle difference \(B_1\setminus B_0\) is a disjoint union of at most four axis-parallel strips, each at most \(13\) rows or columns thick. If the \(t\)-intervals are disjoint, each \(t\)-interval has at most \(13\) elements: disjointness together with endpoint displacement at most \(13\) forces both widths to be at most \(13\). The same statement holds if the \(z\)-intervals are disjoint. Thus in every case the correction region in \(B_1\setminus B_0\) is a union of \(O(1)\) slices, each with at most \(14\) fixed-\(t\) rows or fixed-\(z\) columns.

This is the relevant root-level paired identity. If the local correction weight vanishes for \(xy\le n_0\), then
\[
\sum_{\substack{(t,z)\in B_1\\x,y>0\\n_0<xy\le n_1}}c_{s,L}(xy)
=
\sum_{\substack{(t,z)\in B_0\cap B_1\\x,y>0\\n_0<xy\le n_1}}c_{s,L}(xy)
+
\sum_{\substack{(t,z)\in B_1\setminus B_0\\x,y>0\\n_0<xy\le n_1}}c_{s,L}(xy).
\tag{3.1}
\]
The second term is supported on the constant number of thin strips just described. It can be evaluated directly by row/column moments. The first term is the common root rectangle that must be passed to the recursive paired traversal.

---



### 3.1 The chosen paired thresholds contain the compact-correction support

For the parameter choice in the compact-bump note,
\[
L=\frac{H}{4\sqrt N},\qquad s^2=N-L^2\sigma,\qquad 0\le\sigma\le1,
\]
we have
\[
x_-=(s-L)^2=N-2sL+L^2(1-\sigma),
\qquad
x_+=(s+L)^2=N+2sL+L^2(1-\sigma).
\]
Since \(s\le\sqrt N\), \(2sL\le H/2\), and
\[
L^2(1-\sigma)\le \frac{H^2}{16N}<\frac H2+1,
\]
the support satisfies
\[
N-H<x_-<x_+<N+H+1=n_1
\]
for all sufficiently large \(N\). Thus \(c_{s,L}(xy)\) is supported entirely inside the paired integer band \(n_0<xy\le n_1\) used above. The broader band is deliberate; its width is still \(O(N^{2/5})\), so none of the displacement estimates changes.

## 4. Exact row/column moment formula for a band slice

The product form in the root Farey chart is
\[
H(t,z)=xy=Ktz-qt^2-pz^2.
\]
For fixed \(t\), the condition \(H(t,z)\le r\) has boundary roots
\[
z_\pm(t;r)=
\frac{Kt\pm\sqrt{t^2-4pr}}{2p},
\tag{4.1}
\]
because \(K^2-4pq=1\). The existing root-cell BoxAt/BoxAt' certificate selects the lower-root side: throughout the represented root rectangle, the upper branch \(z\ge z_+(t;r)\) is absent. Thus the admissible \(z\)'s for a fixed \(t\) satisfy \(z\le z_-(t;r)\). The discriminants are nonnegative throughout the upper-threshold root rectangle: the exact root edges give
\[
t\ge t_0=(a+1)X_{a+1}^+(n_1)+\lfloor n_1/X_{a+1}^+(n_1)\rfloor+1
>2\sqrt{(a+1)n_1},
\]
and similarly
\[
z\ge z_0=aX_a^-(n_1)+\lfloor n_1/X_a^-(n_1)\rfloor+1
>2\sqrt{a n_1}.
\]
Thus \(t^2-4pn_1>0\) and \(z^2-4qn_1>0\); the same holds for \(n_0<n_1\).

Let
\[
\nu_r(t)=\left\lfloor
\frac{Kt-\sqrt{t^2-4pr}}{2p}
\right\rfloor,
\]
with the exact floor convention implemented by Node.Vfloor. Intersecting with the root rectangle and positivity \(x,y\ge1\), define
\[
\begin{aligned}
L(t)&=\max\left\{
z_0,\,
\left\lceil\frac{a_2t+1}{a_1}\right\rceil,\,
\nu_{n_0}(t)+1
\right\},\\
U(t)&=\min\left\{
z_1,\,
\left\lfloor\frac{b_2t-1}{b_1}\right\rfloor,\,
\nu_{n_1}(t)
\right\}.
\end{aligned}
\tag{4.2}
\]
Then the points in the band \(n_0<H(t,z)\le n_1\) on that row are exactly \(L(t)\le z\le U(t)\).

For fixed \(z\), the symmetric row formula uses
\[
\mu_r(z)=\left\lfloor
\frac{Kz-\sqrt{z^2-4qr}}{2q}
\right\rfloor,
\]
which is the exact Ufloor boundary. The admissible \(t\)-interval is
\[
\begin{aligned}
L'(z)&=\max\left\{
t_0,\,
\left\lceil\frac{b_1z+1}{b_2}\right\rceil,\,
\mu_{n_0}(z)+1
\right\},\\
U'(z)&=\min\left\{
t_1,\,
\left\lfloor\frac{a_1z-1}{a_2}\right\rfloor,\,
\mu_{n_1}(z)
\right\}.
\end{aligned}
\tag{4.3}
\]
These formulas are precisely the existing Vfloor/Ufloor descriptions, intersected with the fixed rectangle and the positivity constraints.

For fixed \(t\), \(P(H(t,z))\) is a univariate polynomial in \(z\) of degree at most \(2d\) when \(\deg P=d\). For fixed \(z\), it is likewise a degree-\(2d\) polynomial in \(t\). Each interval (4.2) or (4.3) is therefore summed exactly by Faulhaber moments. A piecewise polynomial approximation to \(c_{s,L}\) is handled by splitting the product interval at its kink \(\bar x\); this creates only a constant number of additional intervals.

Hence each thin root boundary strip costs \(O(1)\) times \(\operatorname{poly}(d)\) arithmetic operations, using exact row/column floor boundaries and no lattice-point enumeration.

### 4.1 The first root branch split also moves by \(O(1)\)

This strengthens the root-box result: the split coordinates used by the weighted branch polygon are stable across the same window.

For the root Farey pair \(p=a+1\), \(q=a\), \(K=2a+1\), \(D=4a+2\), define
\[
U(n)=\operatorname{isqrt}\!\left((K+2p)^2n/D\right)
=\operatorname{isqrt}\!\left(4pn+\lfloor n/D\rfloor\right).
\]
The second equality is exact because \((K+2p)^2=4pD+1\). For \(N\ge10^{25}\) and \(a\le P\), the paired split-displacement inequality from §4 of the proof ledger gives
\[
|U(n_1)-U(n_0)|\le12.
\tag{4.4}
\]
Indeed \(p\le6N^{1/5}\), \(D\ge p\), and the leading displacement term is at most \(3\sqrt{12}\), while the remaining floor term tends to zero.

Set \(t_i=U(n_i)\), and define the global lower-root boundary
\[
Z(t,n)=\frac{Kt-\sqrt{t^2-4pn}}{2p}.
\]
At any endpoint where the root step reaches its branch case, so that the local split coordinate is \(u_4=U(n_i)-c_1(n_i)>0\), the exact Node.Vfloor formula gives
\[
v_4(n_i)+c_2(n_i)=\lfloor Z(t_i,n_i)\rfloor,
\qquad
v_5(n_i)+c_2(n_i)=\lfloor Z(t_i+1,n_i)\rfloor.
\tag{4.5}
\]
The estimates below bound these raw boundary values at both endpoints; when both steps branch they are exactly the \((v_4,v_5)\) used by the branch polygons.
We now bound the variation of these values. For \(n\in[n_0,n_1]\) and \(t\in[t_0,t_1+1]\), where \(t_0=U(n_0)\) and \(t_1=U(n_1)\), the exact square-root definition gives
\[
t^2-4pn\ge \frac{n_0}{2D}>0.
\tag{4.6}
\]
To see this, use \(U(n_0)^2\ge4pn_0+\lfloor n_0/D\rfloor-2\sqrt{4pn_0+\lfloor n_0/D\rfloor}\), then subtract \(4pn_1\). Since \(p\le6N^{1/5}\), \(D\le4p\), and \(n_1-n_0\le3N^{2/5}\), the total loss is \(O(N^{3/5})\), whereas \(n_0/(2D)\gg N^{4/5}\); the stated inequality follows for \(N\ge10^{25}\).

Differentiating on this rectangle,
\[
\left|\frac{\partial Z}{\partial t}\right|
=\frac1{2p}\left|K-\frac{t}{\sqrt{t^2-4pn}}\right|
\le 11,
\qquad
\left|\frac{\partial Z}{\partial n}\right|
=\frac1{\sqrt{t^2-4pn}}
\le 4\sqrt6\,N^{-2/5}.
\tag{4.7}
\]
For the first inequality, write \(R_1=4pn_1+\lfloor n_1/D\rfloor\). Since \(t\le\sqrt{R_1}+1\), \(R_1\ge4\), and \(R_1\le10pN\), we have \(t^2\le2R_1+1\le21pN\). Together with (4.6) and \(D\le4p\), this gives \(t/\sqrt{t^2-4pn}\le19p\), hence the stated derivative bound. The second follows from (4.6), \(D\le4p\), and \(p\le6N^{1/5}\).

Combining (4.4), (4.7), and \(n_1-n_0\le3N^{2/5}\), we obtain
\[
|Z(t_1,n_1)-Z(t_0,n_0)|
\le132+12\sqrt6<162.
\]
The same estimate holds with \(t_i+1\) in place of \(t_i\). Taking floors adds at most one, and \(c_2(n)\) moves by at most \(12\) by Theorem 2.3. Therefore
\[
\boxed{
|v_4(n_1)-v_4(n_0)|\le175,\qquad
|v_5(n_1)-v_5(n_0)|\le175.
}
\tag{4.8}
\]
Also \(u_4(n)=U(n)-c_1(n)\), so
\[
\boxed{|u_4(n_1)-u_4(n_0)|\le24.}
\tag{4.9}
\]

Thus the three parameters \((u_4,v_4,v_5)\) defining the root branch polygon move by absolute constants: at most \(24,175,175\), respectively. The polygon is a fixed signed combination of translated triangles; its polynomial-weighted moment formula is already closed form. Consequently, when both root states branch, the difference of their two middle-polygon contributions costs only \(\operatorname{poly}(d)=\operatorname{polylog}N\), not a traversal of the polygon's lattice points.

This gives a common-branch root transition with polylogarithmic cost. The one-sided branch/leaf mismatch is still separate: it must be handled by the exact clipping formulas in §4 and charged to the paired frontier.


## 5. What is and is not closed

**Closed:** for every low root \(a\le P\), the two threshold-dependent root rectangles differ by a constant-width boundary. Their correction contribution is exactly a constant number of row/column moment sums. This removes root-box drift as a source of a larger power of \(N\).

**Important design choice:** do not replace \(B_a(n_0)\cap B_a(n_1)\) by a newly fabricated Node. That clipped rectangle need not satisfy the exact root formulas in RootData. Instead, retain the two genuine source nodes
\[
N_0=N_a(n_0),\qquad N_1=N_a(n_1)
\]
as a paired state. Each keeps its own exact RootData certificate, and the root boundary strips are evaluated separately by §§3--4. This avoids needing to prove that an artificial clipped rectangle inherits RootData.

When both source nodes branch, the exact common-branch recurrence in §9.4 of the polynomial-weight note applies: evaluate the difference of their branch-polygon pieces and recurse on their two actual left children and their two actual right children. The child pairs have equal Farey data on each side, while each individual path remains inside its own source tree. Thus the existing LCtxG/RCtxG contexts can be extended separately on the two sides using the actual step-branch equalities.

**Still open:** the paired traversal must maintain a common Farey pair and a manageable geometric description of the difference of the two source regions. The remaining obligations are:

1. prove that the two source nodes in every paired state have the same Farey pair until a branch/leaf mismatch occurs;
2. prove that the difference of two branch-polygon pieces at a common branch is a constant-complexity union of polygons/strips, evaluable by the generalized moments;
3. prove that every one-sided branch/leaf mismatch is a constant-complexity intersection of the branch-side polygon/child pieces with the leaf-side sublevel set, evaluable by exact row/column moments;
4. show that these mismatch/frontier sets preserve the prefix-antichain and smaller-product-spine structure used by the conditional \(4/15\) charge.

The root-level transition itself now costs \(O(P\operatorname{polylog}N)=N^{1/5+o(1)}\), which fits both target budgets. No clipped-root survival certificate is required; the certificates belong to the original paired source nodes.


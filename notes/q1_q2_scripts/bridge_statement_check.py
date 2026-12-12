"""Numerical check of the STATEMENT of EndpointAlgebra.Bridge.osc_endpoint_expansion.

A green Lean build certifies that the proofs follow; it does not certify that the
theorem says the intended thing.  (Cf. the vacuous `tsum_offBand_order` caught
earlier: it built, and it was worthless.)  So here the bridge's conclusion is
evaluated directly against high-precision quadrature.

The claim under test, with `x = F'`, `v = 1/(2 pi i)`, `u = 1/F'`:

    int_a^b A(t) e(F(t)) dt
      = sum_{j<J} [ E_j(b) e(F(b)) - E_j(a) e(F(a)) ]
        + int_a^b Q_J(t) * 2 pi i F'(t) * e(F(t)) dt,

    E_j(t) = sum_{m < 2j+2} Cf[j][m](t) * u(t)^m,

with Cf and Q given by exactly the recurrences in Coefficients.lean:

    Cf 0 m        = A*v if m = 1 else 0
    Cf (j+1) 0    = 0,   Cf (j+1) 1 = 0
    Cf (j+1) (p+2) = ( -d(Cf j (p+1)) + p * d(x) * Cf j p ) * v
    Q 0           = A*v*u
    Q (j+1)       = -d(Q j) * v * u

This simultaneously checks the sign of the endpoint difference (b minus a), the
`hvu` normalisation, and that `Q_eq_sum`'s coefficient family is the one the
expansion needs.  `v` is taken constant here, which is the case the application
supplies; `Q_eq_sum` itself is proved for arbitrary `v`.
"""

import sympy as sp
import mpmath as mp

mp.mp.dps = 50

t = sp.symbols('t', real=True)

# Amplitude and phase.  F' = 3t^2 + 2 is nonvanishing on [a, b]: no saddle, which
# is what RowNoSaddle supplies in the application.
A_expr = t**2 + 1
F_expr = t**3 + 2*t
F1_expr = sp.diff(F_expr, t)

a_val = sp.Rational(3, 10)
b_val = sp.Rational(17, 10)
J_MAX = 5

two_pi_i = 2*sp.pi*sp.I
v_expr = 1/two_pi_i          # carries 1/(2 pi i); constant, so d v = 0
x_expr = F1_expr             # the element whose derivative drives the recurrence
u_expr = 1/F1_expr           # reciprocal of the phase derivative

d = lambda e: sp.diff(e, t)


def cf_table(jmax):
    """Cf[j][m] for j <= jmax, 0 <= m <= 2j+1, by the Lean recurrence."""
    table = {}
    table[0] = {m: (A_expr*v_expr if m == 1 else sp.Integer(0)) for m in range(2)}
    for j in range(jmax):
        row = {0: sp.Integer(0), 1: sp.Integer(0)}
        for p in range(0, 2*j + 2):
            prev1 = table[j].get(p + 1, sp.Integer(0))
            prev0 = table[j].get(p, sp.Integer(0))
            row[p + 2] = sp.simplify((-d(prev1) + sp.Integer(p)*d(x_expr)*prev0)*v_expr)
        table[j + 1] = row
    return table


def q_list(jmax):
    """Q j for j <= jmax, by the Lean recurrence."""
    out = [sp.simplify(A_expr*v_expr*u_expr)]
    for j in range(jmax):
        out.append(sp.simplify(-d(out[j])*v_expr*u_expr))
    return out


CF = cf_table(J_MAX)
QS = q_list(J_MAX)


def support_report():
    """Cf_support claims the support is j+1 <= m <= 2j+1.  Check it symbolically."""
    bad = []
    for j in range(J_MAX + 1):
        for m, val in CF[j].items():
            nonzero = sp.simplify(val) != 0
            in_support = (j + 1 <= m <= 2*j + 1)
            if nonzero and not in_support:
                bad.append(('nonzero outside support', j, m))
            if in_support and not nonzero and not (j == 0 and m == 1 and False):
                # vanishing inside the support is allowed (the bound is an envelope)
                pass
    return bad


_CF_FN = {(j, m): sp.lambdify(t, CF[j][m], 'mpmath')
          for j in CF for m in CF[j]}
_U_FN = sp.lambdify(t, u_expr, 'mpmath')
_F_FN = sp.lambdify(t, F_expr, 'mpmath')


def endpoint_sum(j, pt):
    """E_j evaluated at a point, entirely in mpmath precision (no float casts)."""
    pv = mp.mpf(sp.Float(pt, mp.mp.dps))
    uv = mp.mpmathify(_U_FN(pv))
    tot = mp.mpc(0)
    for m in range(0, 2*j + 2):
        if (j, m) not in _CF_FN or CF[j][m] == 0:
            continue
        tot += mp.mpmathify(_CF_FN[(j, m)](pv)) * uv**m
    return tot


def eF(pt):
    pv = mp.mpf(sp.Float(pt, mp.mp.dps))
    return mp.expjpi(2*mp.mpmathify(_F_FN(pv)))


def lhs_integral():
    f = sp.lambdify(t, A_expr*sp.exp(two_pi_i*F_expr), 'mpmath')
    return mp.quad(f, [mp.mpf(sp.Float(a_val, 40)), mp.mpf(sp.Float(b_val, 40))])


def remainder_integral(j):
    g = sp.lambdify(t, QS[j]*two_pi_i*F1_expr*sp.exp(two_pi_i*F_expr), 'mpmath')
    return mp.quad(g, [mp.mpf(sp.Float(a_val, 40)), mp.mpf(sp.Float(b_val, 40))])


def main():
    print(__doc__.splitlines()[0])
    print()
    print(f"A(t)  = {A_expr}")
    print(f"F(t)  = {F_expr}      F'(t) = {F1_expr}")
    print(f"[a,b] = [{a_val}, {b_val}]   (F' > 0 throughout: no saddle)")
    print()

    bad = support_report()
    print(f"Cf_support (j+1 <= m <= 2j+1) violations: {len(bad)}")
    for item in bad:
        print("   ", item)
    print()

    # hvu normalisation, symbolically: v * u * 2 pi i F' = 1 identically.
    hvu = sp.simplify(v_expr*u_expr*two_pi_i*F1_expr - 1)
    print(f"hvu residual  v*u*2(pi)i*F' - 1  = {hvu}   (must be 0)")

    # Q 0 * 2 pi i F' = A identically: the LHS integrand rewrite in the proof.
    q0 = sp.simplify(QS[0]*two_pi_i*F1_expr - A_expr)
    print(f"Q0 residual   Q_0*2(pi)i*F' - A  = {q0}   (must be 0)")

    # The recurrence hypothesis hrec, symbolically, at every order used.
    print()
    print("hrec residual  Q_{j+1}*2(pi)i*F' + d(Q_j)   (must be 0):")
    for j in range(J_MAX):
        r = sp.simplify(QS[j + 1]*two_pi_i*F1_expr + d(QS[j]))
        print(f"   j={j}:  {r}")
    print()

    lhs = lhs_integral()
    print(f"LHS  int A e(F)            = {mp.nstr(lhs, 25)}")
    print()
    print(" J   |RHS - LHS|        endpoint part                      remainder")
    eFa, eFb = eF(a_val), eF(b_val)
    for J in range(0, J_MAX + 1):
        ep = mp.mpc(0)
        for j in range(J):
            ep += endpoint_sum(j, b_val)*eFb - endpoint_sum(j, a_val)*eFa
        rem = remainder_integral(J)
        rhs = ep + rem
        err = abs(rhs - lhs)
        print(f"{J:2d}   {mp.nstr(err, 6):>18}  {mp.nstr(abs(ep), 8):>12}"
              f"  {mp.nstr(abs(rem), 8):>22}")

    print()
    print("Interpretation: the identity is exact at every order, so |RHS-LHS| should")
    print("sit at quadrature precision for every J, NOT decrease with J.  A decaying")
    print("column would mean the endpoint terms were only asymptotically right.")


if __name__ == '__main__':
    main()

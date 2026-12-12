import sympy as sp
T,v = sp.symbols('T v')
# change of variable T = X(v); pull f = f(X(v)); jac = X'(v)
for Xexpr,Aexpr,Dexpr,xexpr,c in [
        (v**2+1,      T**3,        T-5,      T,        sp.Integer(2)),
        (sp.exp(v),   1/(T+2),     T**2-3,   T**2,     sp.Rational(3,7)),
        (1/(v+4),     sp.sin(T),   T+v*0+1,  T,        sp.I*2*sp.pi)]:
    X=sp.sympify(Xexpr); jac=sp.diff(X,v)
    # check the module's hypothesis d D = d x
    assert sp.simplify(sp.diff(Dexpr,T)-sp.diff(xexpr,T))==0, "hdD fails"
    pull=lambda f: sp.sympify(f).subs(T,X)
    # T-side Lemma-A sequence
    Q=[sp.simplify(Aexpr/(c*Dexpr))]
    for j in range(5): Q.append(sp.simplify(-sp.diff(Q[-1],T)/(c*Dexpr)))
    # v-side: same recurrence, derivation d/dv, amplitude jac*pull A, phase deriv pull D * jac
    G=sp.simplify(jac*pull(Aexpr)); Dv=sp.simplify(pull(Dexpr)*jac)
    P=[sp.simplify(G/(c*Dv))]
    for j in range(5): P.append(sp.simplify(-sp.diff(P[-1],v)/(c*Dv)))
    bad=[j for j in range(6) if sp.simplify(P[j]-pull(Q[j]))!=0]
    print("X=%-10s A=%-10s  Q_pullback holds j=0..5: %s%s"
          %(X,Aexpr,not bad," MISMATCH at "+str(bad) if bad else ""))

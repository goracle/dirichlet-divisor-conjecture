#!/usr/bin/env python3
"""R=3 validity (quartic tail) and the cost exponent.
alpha4 = -(5/64) sqrt(NaB) (K/B)^4 ; at integer t up to K-1 the dropped term is
|alpha4| (K-1)^4 <= (5/64) sqrt(NaB) K^8 / B^4.  R=3 needs this = o(1), i.e.
   sqrt(NaB) K^8 << B^4   <=>   Na K^16 << B^7.
Report the largest K with Na K^16 <= B^7 at the shell corner (a~sqrt(X/q0),
B~sqrt(Xq0)) for the working balance, and the induced table cost K^3(1+rho_X K^3).
"""
import math
def shell_corner(N):
    q0=N**(4/15); X=N**(2/5)
    a=math.sqrt(X/q0); B=math.sqrt(X*q0)   # a small, B the shell-floor
    return q0,X,a,B
for logN in [10,12,14,18,24,40]:
    N=10.0**logN
    q0,X,a,B=shell_corner(N)
    # largest K with Na K^16 <= B^7
    K_r3 = (B**7/(N*a))**(1/16)
    rhoX = math.sqrt(N)*q0**(-1.5)*X**(-1)
    # cost with this K
    K=K_r3
    cost = K**3*(1+rhoX*K**3)
    blocks = X/K
    # exponents (log base N)
    e=lambda v: math.log(v)/math.log(N)
    print(f"N=1e{logN}: K_R3~N^{e(K_r3):.4f}  rhoX~N^{e(rhoX):.4f}  "
          f"tableK^3(1+rhoX K^3)~N^{e(cost):.4f}  blocks X/K~N^{e(blocks):.4f}  "
          f"max(cost,blocks)~N^{max(e(cost),e(blocks)):.4f}")
print()
print("Reference exponents:  M^{3/4}=N^{3/10}=N^0.3000 ;  M^{4/7}=N^{8/35}=N^0.2286 ;")
print("                      N^{4/15}=N^0.2667 ;  target overall candidate N^{3/10}.")
print()
# What K does the *working balance* use (K=N^{1/10}) and is R=3 valid there?
for logN in [12,24,48]:
    N=10.0**logN; q0,X,a,B=shell_corner(N)
    K=N**0.1
    lhs=N*a*K**16; rhs=B**7
    e=lambda v: math.log(v)/math.log(N)
    print(f"N=1e{logN}: at K=N^0.1, Na K^16 ~ N^{e(lhs):.3f} vs B^7 ~ N^{e(rhs):.3f}  "
          f"-> R=3 {'VALID' if lhs<=rhs else 'INVALID (quartic too big; need smaller K or R=4)'}")

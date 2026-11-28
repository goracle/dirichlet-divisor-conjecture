"""
HoyingSum.jl -- SLOW REFERENCE implementation of the n^(9/28) Hoying-sum route.

    a(n) = sum_{k<=n} (n+1-k) d(k)  =  round(Ahat)

STATUS: written against the Lean model in DirichletDivisor/*.lean, NOT RUN or tested.
Nothing here is certified.  Quadrature errors are *self-convergence estimates* (difference
between a rule and its panel-doubled refinement), not rigorous bounds.  The Lean proof covers
only the Lean-defined algorithm and only n+1 >= 2^65536; for practical n the output must be
checked against `hoying_brute` (and later against Arb interval enclosures).

Correspondence with Lean (`Program.lean`, `ProgramModel.lean`, `BlockStage.lean`,
`BlockSchedule.lean`, `LocalStage.lean`):

  Ahat = 2*(smallStage + blockStage) - diagStage + loc          (AlgProgram.Ahat)
  f(m)  = -(K1(s,m) Im(e^{i th_m} F_{3/2}(delta,xi_m)) + K2(s,m) Re(e^{i th_m} F_{1/2}(...)))
          so that  sum_{m<=M} d(m) f(m) = -dualApprox                    (dualTermExact / d(m))
  loc   = ∫ eta(u) P(x(u)) du + sum over the window of d(k) corr(k)      (idealAhat, corrSum)
  smallStage: a<=b, ab <= X0         diagStage: a^2 <= M
  blockStage: shells j<J, rows a<=isqrt(hi), b in [rowLo, rowHi)         (shellStage)
  window: locLo = n+1-(Hn+2), locLen = 2*Hn+5, Hn = ceil(N^(9/28))       (locLo, locLen)

Idealisations (same as Lean): the block oracle is the exact direct sum, so this version has
cost ~ M log M quadratures, not N^(9/28).  The fast Bluestein / moment-table block evaluation
is NOT implemented.  The Lean interpretation "loc = smooth integral + correction sum, f = minus
the dual term" is my reading of how `idealAhat` maps onto `AlgProgram.Ahat`; the Lean ledger
connects them only through the hypothesis `L.Ahat = P.Ahat A`.

The dual cutoff M = ((A+6) ln N)^4 N / (4 H^2) is huge for practical n; pass `M=` to truncate
and check stability of Ahat as M grows.
"""
module HoyingSum

using Primes

export make_params, hoying_ahat, hoying_brute, divisor_table, selftest

# ---------------------------------------------------------------- quadrature

const GL_CACHE = Dict{Tuple{Int,Int},Tuple{Vector{BigFloat},Vector{BigFloat}}}()
const QERR = Ref(BigFloat(0))      # largest self-convergence difference seen

const GL_LOCK = ReentrantLock()
const QLOCK = ReentrantLock()

function gl_rule(q::Int)
    key = (q, precision(BigFloat))
    lock(GL_LOCK) do
    get!(GL_CACHE, key) do
        x = Vector{BigFloat}(undef, q)
        w = Vector{BigFloat}(undef, q)
        tol = ldexp(BigFloat(1), -precision(BigFloat) + 8)
        for i in 1:q
            z = cos(BigFloat(pi) * (i - BigFloat(1) / 4) / (q + BigFloat(1) / 2))
            for _ in 1:200
                p1 = BigFloat(1); p2 = BigFloat(0)
                for j in 1:q
                    p3 = p2; p2 = p1
                    p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
                end
                pp = q * (z * p1 - p2) / (z * z - 1)
                dz = p1 / pp
                z -= dz
                abs(dz) < tol && break
            end
            p1 = BigFloat(1); p2 = BigFloat(0)
            for j in 1:q
                p3 = p2; p2 = p1
                p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = q * (z * p1 - p2) / (z * z - 1)
            x[i] = z
            w[i] = 2 / ((1 - z * z) * pp * pp)
        end
        (x, w)
    end
    end
end

function quad_fixed(f, a::BigFloat, b::BigFloat, panels::Int, q::Int)
    x, w = gl_rule(q)
    h = (b - a) / panels
    half = h / 2
    acc = nothing
    for p in 0:panels-1
        mid = a + (p + BigFloat(1) / 2) * h
        s = nothing
        for i in 1:q
            v = w[i] * f(mid + half * x[i])
            s = s === nothing ? v : s + v
        end
        t = half * s
        acc = acc === nothing ? t : acc + t
    end
    acc
end

"Composite Gauss-Legendre with panel doubling until two successive rules agree to `tol`."
function aquad(f, a, b; tol = BigFloat(10)^-12, q::Int = 24, p0::Int = 2, pmax::Int = 1 << 12)
    a = BigFloat(a); b = BigFloat(b)
    a == b && return (zero(BigFloat), zero(BigFloat))
    p = p0
    prev = quad_fixed(f, a, b, p, q)
    while true
        p2 = 2p
        cur = quad_fixed(f, a, b, p2, q)
        err = abs(cur - prev)
        if err <= tol || p2 >= pmax
            lock(QLOCK) do
                err > QERR[] && (QERR[] = err)
            end
            return (cur, err)
        end
        prev, p = cur, p2
    end
end
aq(f, a, b; kw...) = first(aquad(f, a, b; kw...))

# ---------------------------------------------------------------- parameters

bump(u) = abs(u) >= 1 ? zero(u) : exp(-1 / (1 - u * u))

struct Params
    n::Int
    N::BigFloat
    H::BigFloat        # N^(9/28)
    L::BigFloat        # H / (4 sqrt N)
    Z::BigFloat        # bump mass, eta = bump / Z
    etavar::BigFloat   # ∫ eta u^2  (used as sigma-hat^2)
    s::BigFloat        # sqrt(N - L^2 sigma-hat^2)
    delta::BigFloat    # L / s   (Lean oracle needs <= 1/2)
    Mreal::BigFloat    # dual cutoff (real)
    M::Int             # floor(Mreal)
    X0::Int            # floor(H)
    J::Int             # number of shells
    tol::BigFloat
end

function make_params(n::Int; A = 2.0, M = nothing, tol = 1e-12)
    N = BigFloat(n) + 1
    H = N^(BigFloat(9) / 28)
    L = H / (4 * sqrt(N))
    tolb = BigFloat(tol)
    Z = aq(bump, -1, 1; tol = tolb)
    etavar = aq(u -> bump(u) * u^2, -1, 1; tol = tolb) / Z
    s = sqrt(N - L^2 * etavar)
    delta = L / s
    Mreal = M === nothing ? ((BigFloat(A) + 6) * log(N))^4 * N / (4 * H^2) : BigFloat(M)
    Mn = floor(Int, Mreal)
    X0 = floor(Int, H)
    J = max(0, ceil(Int, log2(Mreal / H)))
    Mn >= X0 || error("need M >= floor(N^(9/28)) = $X0 (Lean: X0n_le_Mn), got M = $Mn")
    Params(n, N, H, L, Z, etavar, s, delta, Mreal, Mn, X0, J, tolb)
end

shell_hi(P::Params, j::Int) = min(floor(Int, P.H * BigFloat(2)^j), P.M)   # schedS

# ---------------------------------------------------------------- dual weights f(m)

"F_{e,delta}(xi) = ∫ eta(t) (1+delta t)^e exp(2 pi i xi t) dt."
function Fs(P::Params, e::BigFloat, xi::BigFloat)
    tp = 2 * BigFloat(pi) * xi
    aq(-1, 1; tol = P.tol) do t
        w = bump(t) / P.Z * (1 + P.delta * t)^e
        Complex(w * cos(tp * t), w * sin(tp * t))
    end
end

function fdual(P::Params, m::Int)
    sm = sqrt(BigFloat(m))
    xi = 2 * P.L * sm
    th = 4 * BigFloat(pi) * sm * P.s - 5 * BigFloat(pi) / 4
    ph = Complex(cos(th), sin(th))
    F32 = Fs(P, BigFloat(3) / 2, xi)
    F12 = Fs(P, BigFloat(1) / 2, xi)
    mq = sqrt(sm)                                   # m^(1/4)
    K1 = 1 / (2 * sqrt(BigFloat(2)) * BigFloat(pi)^2) / mq^5 * sqrt(P.s)^3
    K2 = 15 / (64 * sqrt(BigFloat(2)) * BigFloat(pi)^3) / mq^7 * sqrt(P.s)
    -(K1 * imag(ph * F32) + K2 * real(ph * F12))
end

# ---------------------------------------------------------------- stages (Lean loops)

function small_stage(f, X0::Int)
    acc = BigFloat(0)
    for a in 1:isqrt(X0), b in a:(X0 ÷ a)
        acc += f(a * b)
    end
    acc
end

function diag_stage(f, M::Int)
    acc = BigFloat(0)
    for a in 1:isqrt(M)
        acc += f(a * a)
    end
    acc
end

function block_stage(f, P::Params)
    acc = BigFloat(0)
    for j in 0:P.J-1
        lo = shell_hi(P, j)
        hi = shell_hi(P, j + 1)
        for a in 1:isqrt(hi)
            rlo = max(a, lo ÷ a + 1)                 # rowLo
            rhi = hi ÷ a + 1                         # rowHi (exclusive)
            for b in rlo:rhi-1
                acc += f(a * b)
            end
        end
    end
    acc
end

# ---------------------------------------------------------------- local window

ndiv(k::Integer) = k == 1 ? 1 : prod(e + 1 for (_, e) in factor(k))

Pfun(x) = x^2 / 2 * (log(x) + 2 * BigFloat(Base.MathConstants.eulergamma) - BigFloat(3) / 2) +
          x / 4 - BigFloat(1) / 144

function corr_weight(P::Params, k::Int)
    kk = BigFloat(k)
    lo2 = (P.s - P.L)^2
    hi2 = (P.s + P.L)^2
    (kk <= lo2 || kk >= hi2) && return zero(BigFloat)
    mbar = P.s^2 + P.L^2 * P.etavar
    ustar = (sqrt(kk) - P.s) / P.L
    V = aq(ustar, BigFloat(1); tol = P.tol) do u
        bump(u) / P.Z * ((P.s + P.L * u)^2 - kk)
    end
    max(mbar - kk, zero(BigFloat)) - V
end

Hn(P::Params) = ceil(Int, P.H)
loc_lo(P::Params) = max(P.n + 1 - (Hn(P) + 2), 0)
loc_len(P::Params) = 2 * Hn(P) + 5

function local_stage(P::Params)
    S1 = aq(-1, 1; tol = P.tol) do u
        bump(u) / P.Z * Pfun((P.s + P.L * u)^2)
    end
    lo, len = loc_lo(P), loc_len(P)
    kfirst = floor(Int, (P.s - P.L)^2) + 1
    klast = ceil(Int, (P.s + P.L)^2) - 1
    (lo <= kfirst && klast < lo + len) ||
        error("correction window [$lo, $(lo + len)) does not cover [$kfirst, $klast]")
    gl_rule(24)
    wts = Vector{BigFloat}(undef, len)
    Threads.@threads for i in 0:len-1                # locLoop, one weight per integer
        k = lo + i
        wts[i + 1] = k >= 1 ? ndiv(k) * corr_weight(P, k) : BigFloat(0)
    end
    acc = BigFloat(0)
    for w in wts                                     # fixed order => deterministic result
        acc += w
    end
    S1 + acc
end

# ---------------------------------------------------------------- brute force

function divisor_table(M::Int)
    d = zeros(Int, M)
    for a in 1:M, m in a:a:M
        d[m] += 1
    end
    d
end

function hoying_brute(n::Int)
    d = divisor_table(n)
    sum(Int128(n + 1 - k) * d[k] for k in 1:n)
end

# ---------------------------------------------------------------- driver

"""
    hoying_ahat(n; A=2.0, M=nothing, tol=1e-12, prec=nothing, check=true)

Returns a NamedTuple `(ahat, rounded, margin, qerr, M, window)`; `margin = |ahat - rounded|`
(want well below 1/4).  `qerr` is the largest quadrature self-convergence difference.
"""
function hoying_ahat(n::Int; A = 2.0, M = nothing, tol = 1e-12, prec = nothing, check = true)
    bits = prec === nothing ? 192 + 4 * ceil(Int, log2(n + 2)) : prec
    setprecision(BigFloat, bits) do
        QERR[] = BigFloat(0)
        P = make_params(n; A = A, M = M, tol = tol)
        P.delta <= 1 / 2 || @warn "delta = L/s = $(Float64(P.delta)) > 1/2 (Lean oracle hypothesis)"
        gl_rule(24)                                  # fill the rule cache before threading
        ftab = Vector{BigFloat}(undef, P.M)
        Threads.@threads for m in 1:P.M
            ftab[m] = fdual(P, m)
        end
        f(m) = ftab[m]
        small = small_stage(f, P.X0)
        blk = block_stage(f, P)
        diag = diag_stage(f, P.M)
        dualsum = 2 * (small + blk) - diag
        if check
            dt = divisor_table(P.M)
            direct = sum(dt[m] * ftab[m] for m in 1:P.M)
            abs(direct - dualsum) < BigFloat(10)^-8 ||
                error("pair-sum factorization mismatch: $(Float64(direct - dualsum))")
        end
        ahat = dualsum + local_stage(P)
        r = round(BigInt, ahat)
        (ahat = ahat, rounded = r, margin = abs(ahat - r), qerr = QERR[], M = P.M,
         window = (loc_lo(P), loc_len(P)))
    end
end

function selftest(ns = (100, 500, 2000); Ms = (200, 800, 3200), kw...)
    for n in ns
        want = hoying_brute(n)
        for M in Ms
            r = hoying_ahat(n; M = M, kw...)
            println("n=$n M=$M  brute=$want  round=$(r.rounded)  ",
                    "margin=$(Float64(r.margin))  qerr=$(Float64(r.qerr))  ",
                    r.rounded == want ? "OK" : "MISMATCH")
        end
    end
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using .HoyingSum
    selftest()
end

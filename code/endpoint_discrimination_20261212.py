#!/usr/bin/env python3
"""Recompute the PRA endpoint and spectral-tail checks. No historical inputs."""
import json
import math
from itertools import combinations
from math import comb
from pathlib import Path
import sys
import warnings

warnings.simplefilter("error")
import mpmath as mp
import numpy as np
import scipy
from scipy.linalg import expm_frechet
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import expm_multiply
import sympy as sp

OUT = Path(__file__).resolve().parents[1] / "data/endpoint_verification_2026-12-12.json"
SIZES = (8, 16, 32)
ORDERS = (2, 3, 4)
STEPS = (.01, .001, .0001)
M = np.arange(81)
INV_FACT = np.array([1 / math.factorial(i) for i in M])
mp.mp.dps = 65


def kernel(n, d, a):
    """Column-stochastic, final row and column represent the absorbing flag."""
    K = np.zeros((n+2, n+2))
    for k in range(n+1):
        if k:
            K[k-1, k] = k/n
        if k+d <= n:
            K[k+d, k] = a*comb(n-k, d)/comb(n, d)
    K[-1] = 1-K.sum(axis=0)
    assert K.min() >= 0
    return K


def powers(K):
    T = [np.eye(len(K))]
    for _ in M[1:]:
        T.append(np.einsum("ij,jk->ik", K, T[-1]))
    return np.stack(T)


def uniform(T, c):
    """Evaluate all starting columns for a vector of clock means c=n*tau."""
    s = np.maximum(0, np.ceil(np.log2(c/8))).astype(int)
    x = (c/2**s)[:, None]
    E = np.einsum("tm,mij->tij", np.exp(-x)*x**M*INV_FACT, T)
    for i in range(max(s)):
        mask = s > i
        E[mask] = np.einsum("tij,tjk->tik", E[mask], E[mask])
    assert np.max(abs(E.sum(axis=1)-1)) < 1e-12
    return E[:, :, :-1]


def exponent(p, q):
    return -np.log1p(-.5*np.sum((np.sqrt(q)-np.sqrt(p))**2, axis=-2))


def scan(n, d, a0, a1):
    pair = [powers(kernel(n, d, a)) for a in (a0, a1)]
    grid = np.geomspace(.01, 30*n, 257)
    scores = exponent(*(uniform(T, grid) for T in pair))

    def at(c, k):
        # Only a single column is needed in these short refinement brackets.
        assert c <= 28  # Poisson(28) tail above 80 is below 4e-16
        w = np.exp(-c)*c**M*INV_FACT
        return exponent(*(np.einsum("m,mi->i", w, T[:, :, k])[:, None] for T in pair))[0]

    def refine(step):
        rows = []
        for k, i in enumerate(np.argmax(scores[::step], axis=0)*step):
            assert 0 < i < 256 and grid[i+step] <= 28
            opt = minimize_scalar(lambda c: -at(c, k), method="bounded",
                                  bounds=(grid[i-step], grid[i+step]), options={"xatol": 1e-11})
            assert opt.success
            rows.append([opt.x, -opt.fun])
        return rows

    coarse, fine = refine(4), refine(1)
    k = int(np.argmax([r[1] for r in fine]))
    c, xi = fine[k]
    diff = abs(max(r[1] for r in coarse)/xi-1)
    assert diff < (1e-12 if a0 < .1 else 1e-8)
    return dict(n=n, d=d, a0=a0, a1=a1, k=k, n_tau=c, xi=xi,
                M_suff=math.ceil(math.log(10)/xi), fixed_vacuum_ratio=at(1, 0)/xi,
                grid_relative_difference=diff, refined65=coarse, refined257=fine)


def scans():
    edge = [scan(n, d, b, b+a) for n in SIZES for d in ORDERS for a in STEPS for b in (0, a)]
    assert len(edge) == 54 and all(r["k"] == 0 and r["fixed_vacuum_ratio"] >= .9638 for r in edge)
    table = [{key: r[key] for key in ("n", "d", "a0", "a1", "k", "n_tau", "xi", "M_suff")}
             for b in (0, .001) for r in edge if (r["d"], r["a0"], r["a1"]) == (3, b, b+.001)]
    expected = [(1.2200, 2.25571e-4, 10208), (1.1021, 2.02941e-4, 11347),
                (1.0492, 1.93083e-4, 11926), (1.2207, 3.87572e-5, 59411),
                (1.1035, 3.48951e-5, 65986), (1.0510, 3.32143e-5, 69326)]
    assert [(round(r["n_tau"], 4), float("%.6g" % r["xi"]), r["M_suff"]) for r in table] == expected
    interior = []
    for n in SIZES:
        for delta in STEPS:
            r = scan(n, 3, .1, .1+delta)
            interior.append(dict(r, delta=delta, xi_over_delta2=r["xi"]/delta**2))
    assert [round(r["xi_over_delta2"], 4) for r in interior[2::3]] == [.6402, .6129, .6053]
    return dict(edge=edge, interior=interior, table_I=table,
                refined_layout="Rows k=0..n, columns n*tau and xi. 65/257 log grids on [0.01,30*n].")


def mp_block(n, d, z):
    B = mp.matrix(n+1)
    for k in range(n):
        B[k, k+1] = k+1
    for k in range(n-d+1):
        B[k+d, k] = z*comb(n-k, d)
    return B


def mp_propagator(n, d, z, tau):
    return mp.expm(tau*(mp_block(n, d, z)-n*mp.eye(n+1)))


def mp_binomial(n, p):
    return mp.matrix([comb(n, k)*p**k*(1-p)**(n-k) for k in range(n+1)])


def common_count(delta):
    return int(mp.ceil(mp.log(".1")/mp.log1p(-delta)))


def benchmark():
    n, d = 12, 3
    zs = [mp.mpf(1)/144, mp.mpf(1)/120]
    rows = []
    for tau in map(mp.mpf, (".10652", "5")):
        E = [mp_propagator(n, d, z, tau) for z in zs]
        delta = [sum(E[1][:, k])-sum(E[0][:, k]) for k in range(n+1)]
        assert min(delta) > 0
        if tau == 5:
            late = dict(delta_by_k=delta, k_max=delta.index(max(delta)),
                        all_inputs_min_M=common_count(max(delta)))
            assert late["k_max"] == 12 and abs(max(delta)*10**15-8.3173717821) < 1e-9
        for p in map(mp.mpf, ("0", ".75")):
            u = mp_binomial(n, p)
            P = [list(T*u) for T in E]
            for v in P:
                v.append(1-sum(v))
            xi = -mp.log(sum(mp.sqrt(i*j) for i, j in zip(*P)))
            gap = P[0][-1]-P[1][-1]
            assert abs(gap-mp.fdot(delta, u)) < mp.mpf("1e-60")
            rows.append(dict(p=p, tau=tau, p0=P[0], p1=P[1], xi=xi, delta_P=gap,
                             M_nec=int(mp.ceil(-mp.log(".19")/(2*xi))),
                             M_suff=int(mp.ceil(mp.log(10)/xi)), common_min_M=common_count(gap)))
    assert rows[0]["M_suff"] == 7480 and rows[1]["M_nec"] == 4827058
    assert 3.422e17 < rows[2]["M_nec"] < 3.423e17 and 6.487e15 < rows[3]["M_nec"] < 6.488e15
    assert 1.708e15 < rows[3]["common_min_M"] < 1.709e15
    opt = scan(n, d, *[float(z*comb(n, d)/n) for z in zs])
    assert opt["k"] == 0 and round(opt["n_tau"]/n, 5) == .10652
    return dict(n=n, d=d, z=zs, dps=mp.mp.dps, vacuum_search=opt, rows=rows, late=late)


def splitting_time():
    n, d, c = 4, 2, 1
    U = mp.expm(c*mp_block(n, d, 1))
    C = max(sum(U[:, k]) for k in range(n+1))
    rows = []
    for j in (2, 3, 4, 5):
        q = mp.mpf(2)**(-j)
        tau = c/q
        E = mp_propagator(n, d, q**(d+1), tau)
        E0 = mp_propagator(n, d, 0, tau)
        direct = [sum(E[:, k]) for k in range(n+1)]
        scaled = [mp.exp(-n*tau)*sum(q**(i-k)*U[i, k] for i in range(n+1)) for k in range(n+1)]
        residual = max(abs(x/y-1) for x, y in zip(direct, scaled))
        bound = C*q**(-n)*mp.exp(-n*tau)
        gap = max(direct[k]-sum(E0[:, k]) for k in range(n+1))
        assert residual < mp.mpf("1e-55") and 0 < gap <= max(direct) <= bound
        rows.append(dict(q=q, tau=tau, max_P=max(direct), bound=bound, delta_max=gap,
                         common_min_M=common_count(gap), similarity_relative_error=residual))
    return dict(n=n, d=d, c=c, C=C, rows=rows)


def fisher():
    n, d, a = 16, 3, .001
    K = kernel(n, d, a)
    E, D = expm_frechet(K-np.eye(n+2), kernel(n, d, 1)-kernel(n, d, 0))
    p, dp = E[:, 0], D[:, 0]
    P, dP = p[:-1].sum(), dp[:-1].sum()
    cond = np.sum((dp[:-1]-p[:-1]*dP/P)**2/p[:-1])
    flag = dP**2/(P*(1-P))
    total = np.sum(dp**2/p)
    h = 1e-6
    plus, minus = [uniform(powers(kernel(n, d, x)), np.array([1.]))[0, :, 0] for x in (a+h, a-h)]
    fd = (plus-minus)/(2*h)
    error = np.linalg.norm(fd-dp)/np.linalg.norm(dp)
    assert error < 1e-8 and abs(cond+flag-total) < 1e-10 and abs(total-404.52378287) < 1e-7
    return dict(n=n, d=d, a=a, tau=1/n, weighted_conditional=cond, flag=flag, total=total,
                p=p.tolist(), derivative=dp.tolist(), h=h, relative_l2_error=error)


def one_pump():
    rows = []
    a = 1e-7
    for n in SIZES:
        for d in ORDERS:
            E = uniform(powers(kernel(n, d, a)), np.array([1.]))[0]
            A = n/math.e/(d+1)*((1+1/n)**(d+1)-1-(1/n)**(d+1))
            est = E[1:-1, 0].sum()/a
            ref = mp_propagator(n, d, mp.mpf("1e-7")*n/comb(n, d), mp.mpf(1)/n)
            residual = np.max(abs(E[:-1]-np.array(ref.tolist(), float)))
            err = abs(est/A-1)
            assert err < 4.54e-8 and residual < 1e-14
            rows.append(dict(n=n, d=d, a=a, tau=1/n, A=A, q_over_a=est,
                             relative_error=err, retained_expm_residual=residual))
    return rows


def full_car():
    """Independent Fock-space propagation at H=0, including even coherences."""
    results = []
    for n, d in ((2, 2), (3, 2), (3, 3), (4, 3)):
        size, a, tau = 2**n, .3, .25
        ops = []
        for j in range(n):
            op = np.zeros((size, size))
            for b in range(size):
                if b & (1 << j):
                    op[b ^ (1 << j), b] = (-1)**((b % (1 << j)).bit_count())
            ops.append(op)
        L = sum(np.kron(op, op) for op in ops)-n*np.eye(size**2)
        for subset in combinations(ops, d):
            pump = np.eye(size)
            for op in subset:
                pump = np.einsum("ij,jk->ik", pump, op.T)
            L += a*n/comb(n, d)*np.kron(pump, pump)
        psi = np.zeros(size)
        psi[[0, 3]] = 1/math.sqrt(2)
        rho = np.outer(psi, psi)
        evolved = expm_multiply(tau*L, rho.ravel()).reshape(size, size)
        labels = [b.bit_count() for b in range(size)]
        direct = np.bincount(labels, weights=evolved.diagonal(), minlength=n+1)
        E = uniform(powers(kernel(n, d, a)), np.array([n*tau]))[0]
        err = abs(np.r_[direct, 1-direct.sum()]-(E[:, 0]+E[:, 2])/2).max()
        assert err < 1e-13
        results.append(dict(n=n, d=d, a=a, tau=tau, input_bits=[0, 3], max_error=err))
    return results


def effect(S):
    return (np.einsum("i,ij->j", np.eye(4).ravel(), S)).reshape(4, 4).T


def choi(S):
    return S.reshape(4, 4, 4, 4).transpose(2, 0, 3, 1).reshape(16, 16)


def channel():
    """Two modes. Basis 00,10,01,11. Real Kraus operators, row vectorization."""
    lower = np.array([[0., 1.], [0., 0.]])
    A = np.kron(np.eye(2), lower)
    B = np.kron(lower, np.diag([1., -1.]))
    pair = np.einsum("ij,jk->ik", A.T, B.T)
    L = np.kron(A, A)+np.kron(B, B)-2*np.eye(16)
    J = 2*np.kron(pair, pair)
    tau = .5
    # Coefficients in a of successive Taylor terms in time.
    term = np.zeros((13, 16, 16))
    term[0] = np.eye(16)
    phi = term.copy()
    for k in range(1, 70):
        step = np.einsum("ij,mjk->mik", L, term)
        step[1:] += np.einsum("ij,mjk->mik", J, term[:-1])
        term = step*(tau/k)
        phi += term
    psi = phi.cumsum(axis=0)
    R = np.array([np.eye(4)-effect(S) for S in psi])
    mins = []
    for m in range(13):
        # Flag and retained Choi blocks are a direct sum up to a permutation.
        vals = [np.linalg.eigvalsh(X).min() for X in (choi(phi[m]), choi(psi[m]), R[m].T)]
        assert min(vals) > -1e-14
        mins.append(dict(m=m, Phi=vals[0], Psi=vals[1], R=vals[2], completed=min(vals[1:])))
    mix, retained = [], []
    for a in (.1, .5, .8):
        w = (1-a)*a**np.arange(13)
        S = np.array(mp.expm(mp.matrix((tau*(L+a*J)).tolist())).tolist(), float)
        retained.append(S)
        err = abs(S-np.einsum("m,mij->ij", w, psi)).max()
        fail = abs(np.eye(4)-effect(S)-np.einsum("m,mij->ij", w, R)).max()
        assert max(err, fail) <= a**13+1e-14
        mix.append(dict(a=a, retained=err, flag=fail, omitted=a**13))
    # Common part and two CP remainders on a maximally entangled reference.
    X, Y = retained[0], retained[-1]
    diff = choi(Y-X)
    diff_R = effect(Y-X)
    gap = np.trace(diff_R)/4
    trace_dist = (np.linalg.norm(diff, "nuc")+np.linalg.norm(diff_R, "nuc"))/8
    common = (np.trace(choi(X))+np.trace(np.eye(4)-effect(Y)))/4
    assert min(np.linalg.eigvalsh(Z).min() for Z in (diff, diff_R)) > -1e-14
    assert abs(gap-trace_dist) < 1e-14 and abs(common+gap-1) < 1e-14
    single = np.diag(phi[1, :, 5].reshape(4, 4))
    assert abs(single[3]-math.exp(-1)*tau**2) < 1e-15
    assert abs(single[2]-math.exp(-1)*tau**3/3) < 1e-15
    return dict(n=2, d=2, tau=tau, taylor_order=69, min_eigenvalues=mins, geometric=mix,
                single_input_10=dict(first_order_01=single[2], first_order_11=single[3],
                                     H2_modes_slope=(single[2]+single[3])/2, H2_N_slope=single[3]/2),
                maximally_entangled=dict(a=[.1, .8], delta_P=gap, trace_distance=trace_dist,
                                         common_mass=common))


def tails():
    def exact(d, z):
        B = sp.zeros(5)
        for k in range(4):
            B[k, k+1] = k+1
        for k in range(5-d):
            B[k+d, k] = z*comb(4-k, d)
        return B

    def weights(p):
        return sp.Matrix([comb(4, k)*p**k*(1-p)**(4-k) for k in range(5)])

    def min_weight(p):
        probs = [p**i.bit_count()*(1-p)**(4-i.bit_count())*
                 (1+sp.Rational(3, 5)*((i & 1)-((i >> 1) & 1))) for i in range(16)]
        assert sum(probs) == 1 and min(probs) > 0
        return str(min(probs))

    x, p = sp.symbols("x p")
    B = exact(2, sp.Rational(1, 2))
    assert B.charpoly(x).as_expr() == x**5-21*x**2
    P = sp.eye(5)-B**3/21
    assert P.rank() == 2 and P**2 == P and (B*P).rank() == 1 and B**2*P == sp.zeros(5)
    v = P*weights(sp.Rational(1, 2))
    filling = sp.Matrix([[sp.Rational(k, 4) for k in range(5)]])
    assert sum(v) == 0 and B*v == sp.zeros(5, 1) and (filling*v)[0] == sp.Rational(9, 448)
    chain = B*P*weights(p)
    coeff = sp.factor((filling*chain)[0])
    assert sp.expand(sum(chain)) == 0 and sp.expand(coeff-6*p*(2*p-1)*(p**2-p+1)/7) == 0
    first = dict(n=4, d=2, z="1/2", p="1/2", min_probability=min_weight(sp.Rational(1, 2)),
                 charpoly=str(sp.factor(B.charpoly(x).as_expr())), P0u=list(map(str, v)),
                 BP0u=list(map(str, B*v)), overlap=str((filling*v)[0]), linear_in_tau=str(coeff))

    B = exact(3, sp.Rational(1, 16))
    assert B.charpoly(x).as_expr() == x**5-3*x
    u = weights(sp.Rational(3, 4))
    r = 3**sp.Rational(1, 4)
    zero = sp.eye(5)-B**4/3

    def proj(lam):
        return sum(((B/lam)**j for j in range(1, 5)), sp.zeros(5))/4

    den = sum(proj(r)*u)
    nu = (filling*proj(r)*u)[0]/den
    w = filling-nu*sp.ones(1, 5)
    amplitudes = []
    for lam, projector in [(0, zero), (sp.I*r, proj(sp.I*r)), (-sp.I*r, proj(-sp.I*r))]:
        assert (B-lam*sp.eye(5))*projector == sp.zeros(5)
        amp = complex(sp.N((w*projector*u)[0]/den, 20))
        amplitudes.append([amp.real, amp.imag])
    assert np.allclose(amplitudes, [[.24866824, 0], [-.05101987, -.07160198],
                                    [-.05101987, .07160198]], atol=1e-8, rtol=0)
    second = dict(n=4, d=3, z="1/16", p="3/4", min_probability=min_weight(sp.Rational(3, 4)),
                  charpoly=str(sp.factor(B.charpoly(x).as_expr())), amplitudes_zero_plus_i_minus_i=amplitudes)
    return dict(epsilon=.6, pure=first, oscillatory=second)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    data = dict(provenance="2026-12-12 independent recomputation from model equations, not original logs",
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                              sympy=sp.__version__, mpmath=mp.__version__),
                tails=tails(), full_car=full_car(), fisher=fisher(), one_pump=one_pump(), channel=channel(),
                benchmark=benchmark(), splitting_time=splitting_time(), searches=scans())
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False, default=str)+"\n")
    print("PASS: tails, CAR, Fisher, 9 coefficients, Choi, late bounds, 54+9 scans and Table I")
    print(OUT)


if __name__ == "__main__":
    main()

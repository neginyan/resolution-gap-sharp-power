"""Stage EQ: the one-variable enemy of stage EP at v-noise t (analytic continuation), and its lift to the plane.   Python 3.11 grammar.
Model: Claude Opus 5.5 (claude-opus-5-5).

One variable (sigma = 1 units).  Walls (m = 0, weight 1/2 each) at +-R; product cluster with zeros y_i (width d, centre c):
   P_A(y) = K phi(y) e^{c y} prod_i 2 cosh(d (y - y_i)/2),   N(y) = K phi(y) e^{c y} prod_i 2 sinh(d (y - y_i)/2),   K = exp(lkap - c^2/2)
(the closed form of stage EP, ep_core.product_eval).  At v-noise t < 1 (u = 1/t - 1) the same atoms give, exactly,
   N_t(y) = K phi_t(y) E_G[ e^{c z} prod_i 2 sinh(d (z - y_i)/2) ],   z = y/t + i sqrt(u) G,   G ~ N(0, 1)       (P_A,t with cosh),
because e^{-u X^2/2} = E[e^{i sqrt(u) X G}].  The Gaussian mean is a Gauss-Hermite sum of products: no sum over atoms, no cancellation
between atoms; the only cancellation left is between the Hermite nodes, and it is measured (cancel = sum |terms| / |sum|).

Lift (the construction of the instruction, with a Gaussian w-envelope of width W):  rho~(v, w) = sum_j w_j delta(v - x_j) G_W(w) (1 + m_j cos w).
Blurred:  varrho = G_{W'}(w) P(v) [1 + e0 h(v) cos(kappa0 w)],  W'^2 = W^2 + 1, kappa0 = W^2/W'^2, e0 = exp(-kappa0/2), h = N/P.
Expectations over Y split into v (grid), the fast phase phi = kappa0 y_w (uniform; error ~ exp(-W'^2/2)) and the slow zeta = y_w/W' (Gaussian).
The envelope enters through r := (1/W'^2)/A_rip (its share of the w-information relative to the ripple).  Everything quadratic in the ripple
is carried by the scaled functions fh = sqrt(P) h e^m, fh1 = sqrt(P) h' e^m, fh2 = sqrt(P) h'' e^m (one global m), so that states with
a = exp(-8000) are handled; h, h', h'' themselves are bounded and enter only through u = 1 + e0 h cos(phi) and the v-score.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import logsumexp
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LPHI0 = -0.5 * math.log(2 * math.pi)
GHX, GHW = np.polynomial.hermite.hermgauss(60)                       # E[f(G)] = sum GHW f(sqrt2 GHX)/sqrt(pi)


def lncosh(x):
    ax = np.abs(x); return ax + np.log1p(np.exp(-2 * ax)) - math.log(2)


def clparams(R, zeros, d, Lam_h, c=0.0):
    yi = np.asarray(zeros, float); n = len(yi)
    lpA0 = float(np.sum(lncosh(d * (0 - yi) / 2) + math.log(2))) if n else 0.0
    lkap = -Lam_h - R * R / 2 - lpA0 + c * c / 2
    P = np.array([1.0])
    for b in np.exp(-d * yi / 2): P = np.convolve(P, [1 / b, b])
    xj = (2 * np.arange(n + 1) - n) * d / 2
    lmassA = lkap + logsumexp(np.log(P) + xj * c + xj * xj / 2)
    return {'lkap': lkap, 'lK': lkap - c * c / 2, 'lmassA': float(lmassA), 'lZ': float(np.logaddexp(0.0, lmassA))}


def half_window(R, zeros, c=0.0):
    yi = np.asarray(zeros, float); n = len(yi)
    return min(R + 12.0, max(40.0 / R * (1 + n / 4), 6 * (float(np.max(np.abs(yi))) if n else 0.0) + 40.0 / R) * 1.5 + abs(c) / R * 0 + (abs(c) / R if c else 0.0))


def wall_logs(y, R, t=1.0):
    """walls at +-R at v-noise t: log P_w, s_w, s_w'"""
    lp = -0.5 * math.log(2 * math.pi * t) - (y * y + R * R) / (2 * t) + lncosh(R * y / t)
    th = np.tanh(R * y / t); return lp, (-y + R * th) / t, (-1 + (R / t) ** 2 * (1 - th * th) * t) / t


def cluster1(y, zeros, d, c, lK):
    """t = 1: log P_A, s_A, s_A', and the colour bias g = prod tanh with g', g'' (truncated power series in epsilon)"""
    yi = np.asarray(zeros, float); a_i = d * (y[None, :] - yi[:, None]) / 2
    lpA = lK + LPHI0 - y * y / 2 + c * y + np.sum(lncosh(a_i) + math.log(2), 0)
    T = np.tanh(a_i); T1 = (d / 2) * (1 - T * T); T2 = -d * T * T1
    sA = -y + c + (d / 2) * np.sum(T, 0); sA1 = -1 + (d * d / 4) * np.sum(1 - T * T, 0)
    c0 = np.ones_like(y); c1 = np.zeros_like(y); c2 = np.zeros_like(y)
    for i in range(len(yi)):
        c0, c1, c2 = c0 * T[i], c0 * T1[i] + c1 * T[i], c0 * 0.5 * T2[i] + c1 * T1[i] + c2 * T[i]
    return lpA, sA, sA1, c0, c1, 2 * c2


def fields1(y, R, zeros, d, Lam_h, c=0.0):
    """all one-variable fields at t = 1 on the grid y (unnormalised mass e^{lZ}); fh* scaled by the global factor e^m (returned as 'm')"""
    cp = clparams(R, zeros, d, Lam_h, c); lpA, sA, sA1, g, g1, g2 = cluster1(y, zeros, d, c, cp['lK'])
    lpw, sw, sw1 = wall_logs(y, R)
    lp = np.logaddexp(lpA, lpw); pi = np.exp(lpA - lp)
    s = pi * sA + (1 - pi) * sw; s1 = pi * (sA1 + sA * sA) + (1 - pi) * (sw1 + sw * sw) - s * s
    ds = sA - s; ds1 = sA1 - s1
    k1 = g1 + g * ds; k2 = g2 + 2 * g1 * ds + g * (ds * ds + ds1)             # h = g pi, h' = pi k1, h'' = pi k2
    h, h1, h2 = g * pi, k1 * pi, k2 * pi
    base = lpA - 0.5 * lp                                                     # log(sqrt(P) pi)
    with np.errstate(divide='ignore'):
        lmag = base + np.log(np.maximum(np.abs(g), 1e-300))
    m = -float(np.max(lmag))
    sc = np.exp(base + m)
    return {'y': y, 'lp': lp, 's': s, 's1': s1, 'h': h, 'h1': h1, 'h2': h2, 'fh': sc * g, 'fh1': sc * k1, 'fh2': sc * k2, 'm': m, 'lZ': cp['lZ'], 'pi': pi}


def cluster_t(y, t, zeros, d, c, lK, M=60):
    """v-noise t: log P_A,t and N_t (sign, log|.|) by the Gauss-Hermite continuation; cancellation diagnostics"""
    u = 1 / t - 1; yi = np.asarray(zeros, float); G = math.sqrt(2) * GHX; lw = np.log(GHW / math.sqrt(math.pi))
    z = y[None, :] / t + 1j * math.sqrt(u) * G[:, None]                       # nodes x grid
    out = {}
    for kind, fn in (('P', np.cosh), ('N', np.sinh)):
        L = lw[:, None] + c * z
        for yv in yi: L = L + np.log(2 * fn(d * (z - yv) / 2))
        mx = L.real.max(0); E = np.exp(L - mx[None, :]); S = E.sum(0)
        val = S.real; cancel = np.sum(np.abs(E), 0) / np.maximum(np.abs(val), 1e-300)
        pref = lK - 0.5 * math.log(2 * math.pi * t) - y * y / (2 * t) + mx
        with np.errstate(divide='ignore'):
            out[kind] = (np.sign(val), pref + np.log(np.abs(val)), cancel, np.abs(S.imag) / np.maximum(np.abs(val), 1e-300))
    return out


def ln_a_t(R, zeros, d, Lam_h, c=0.0, t=1.0, ppu=None, half=None, M=60):
    """ln a(t) = ln int N_t^2/P_t (mu normalised) by the continuation; also the largest cancellation where nu lives and the edge weight"""
    cp = clparams(R, zeros, d, Lam_h, c); n = len(zeros)
    half = half or half_window(R, zeros, c); ppu = ppu or int(max(80 * R, 4000 / half))
    y = np.linspace(-half, half, int(2 * half * ppu) + 1); dy = y[1] - y[0]; y = y + 0.381966 * dy
    if t == 1.0:
        lpA, sA, sA1, g, g1, g2 = cluster1(y, zeros, d, c, cp['lK'])
        with np.errstate(divide='ignore'): lN = lpA + np.log(np.abs(g))
        lPA = lpA; cancel = np.ones_like(y)
    else:
        ct = cluster_t(y, t, zeros, d, c, cp['lK'], M); lN = ct['N'][1]; lPA = ct['P'][1]; cancel = ct['N'][2]
        if np.any(ct['P'][0] <= 0): raise RuntimeError('P_A,t not positive: continuation failed')
    lpw = wall_logs(y, R, t)[0]; lp = np.logaddexp(lPA, lpw)
    li = 2 * lN - lp; mx = li[np.isfinite(li)].max(); wts = np.where(np.isfinite(li), np.exp(li - mx), 0.0)
    nu = wts / wts.sum(); lna = mx + math.log(wts.sum() * dy) - cp['lZ']
    core = nu > 1e-12
    return {'ln_a': float(lna), 'max_cancel_core': float(np.max(cancel[core])), 'nu_weighted_cancel': float(np.sum(nu * cancel)), 'edge_nu': float(max(nu[0], nu[-1]) / nu.max())}


def rho1_star(R, zeros, d, Lam_h, c=0.0, s=None, **kw):
    a1 = ln_a_t(R, zeros, d, Lam_h, c, 1.0, **kw); L1 = -a1['ln_a']; s = s if s is not None else 1 / (1 + L1)
    at = ln_a_t(R, zeros, d, Lam_h, c, 1 - s, **kw)
    return {'L1': L1, 's': s, 'ln_rho1': at['ln_a'] - a1['ln_a'], 'rho1': math.exp(at['ln_a'] - a1['ln_a']), 'max_cancel': at['max_cancel_core'], 'nu_cancel': at['nu_weighted_cancel'],
            'edge_nu': max(a1['edge_nu'], at['edge_nu'])}


# ----------------------------------------------------------------------------------------------------------------------------- the lift
PHI = 2 * np.pi * (np.arange(32) + 0.5) / 32


def lift(R, zeros, d, Lam_h, c=0.0, r=1.0, ppu=None, kappa0=1.0, s_star=True):
    """two-dimensional quantities of the lifted state, per unit of the one-variable a where they are quadratic in the ripple.
    r = (1/W'^2)/A_rip.  kappa0 = W^2/W'^2 (1 for the deep states: W' is astronomically large)."""
    e0 = math.exp(-kappa0 / 2); cp = clparams(R, zeros, d, Lam_h, c)
    half = half_window(R, zeros, c); ppu = ppu or int(max(80 * R, 4000 / half))
    y = np.linspace(-half, half, int(2 * half * ppu) + 1); dy = y[1] - y[0]; y = y + 0.381966 * dy
    F = fields1(y, R, zeros, d, Lam_h, c); lZ = F['lZ']
    cph, sph = np.cos(PHI)[:, None], np.sin(PHI)[:, None]
    u = 1 + e0 * F['h'][None, :] * cph
    sv = F['s'][None, :] + e0 * cph * F['h1'][None, :] / u                     # v-score
    rw = -e0 * kappa0 * sph * F['fh'][None, :] / u                             # sqrt(P) e^m x ripple w-score
    Hh = -e0 * kappa0 * sph * F['fh1'][None, :] / u ** 2                        # sqrt(P) e^m x d_v d_w ln varrho
    Vv1 = F['s1'][None, :] + e0 * cph * (F['h2'][None, :] * u - e0 * cph * F['h1'][None, :] ** 2) / u ** 2   # d_v^2 ln varrho
    Ew = lambda X: float(np.sum(np.mean(u * X, 0)) * dy)                         # int dv (1/2pi) int dphi  u X   (X already carries P via the scaled fields)
    norm = Ew(F['fh'][None, :] ** 2 * np.ones_like(u)) / np.mean(u)               # = int fh^2 (u averages to 1 over phi)
    norm = float(np.sum(F['fh'] ** 2) * dy)
    Arip = Ew(rw ** 2) / norm                                                    # A_rip / a
    Kr = Ew((Hh + 0.5 * sv * rw) ** 2) / norm; Kr_wrong = Ew(Hh ** 2) / norm
    Q2r = Ew((Hh + sv * rw) ** 2) / norm; SVr = Ew(rw ** 2 * (1 + Vv1)) / norm; S2r = Ew(sv ** 2 * rw ** 2) / norm
    L1 = -(math.log(norm) - 2 * F['m'] - lZ)                                     # one-variable L
    # envelope parts: full line (walls), mass-normalised (the ripple's share of B is O(a) and is dropped there)
    yf = np.linspace(-R - 12, R + 12, int((2 * R + 24) * 60) + 1); dyf = yf[1] - yf[0]; yf = yf + 0.381966 * dyf
    G = fields1(yf, R, zeros, d, Lam_h, c); w = np.exp(G['lp'] - lZ) * dyf
    B = float(np.sum(w * G['s'] ** 2)); EV = float(np.sum(w * (1 + G['s1']))); mass = float(np.sum(w))
    # the ripple's share of B: e0^2 E_P[h'^2 <cos^2 phi / u>] (O(a); it matters only for shallow states), from the window grid
    Brip = float(np.sum(np.mean(e0 ** 2 * cph ** 2 * F['fh1'][None, :] ** 2 / u, 0)) * dy) * math.exp(-2 * F['m'] - lZ)
    B += Brip
    Esvmv = float(np.sum(w * G['s'] * (yf + G['s'])))                            # E[s_v m_v] = B - 1
    # assemble (per unit a): A = (1 + r) A_rip, K = B r A_rip/4 + Kr, ...
    A_a = (1 + r) * Arip; K_a = B * r * Arip / 4 + Kr; Q2_a = Q2r + B * r * Arip; SV_a = r * Arip * EV + SVr; S2_a = r * Arip * B + S2r
    L = L1 - math.log(A_a)
    out = {'R': R, 'n': len(zeros), 'd': d, 'Lam_h': Lam_h, 'c': c, 'r': r, 'L1': L1, 'L': L, 'A_over_a': A_a, 'A_rip_over_a': Arip, 'B': B, 'B_ripple_share': Brip, 'mass': mass, 'E_Var_Zv': EV, 'E_sv_mv': Esvmv,
           'keff2': K_a / A_a, 'keff2_wrong_noSvSw': (B * r * Arip / 4 + Kr_wrong) / A_a, 'lemmaK_rel': abs(K_a - (Q2_a + 0.5 * SV_a - 0.5 * A_a - 0.25 * S2_a)) / K_a,
           'lemmaK_wrong_rel': abs(B * r * Arip / 4 + Kr_wrong - (Q2_a + 0.5 * SV_a - 0.5 * A_a - 0.25 * S2_a)) / K_a, 'ln_W2prime': L1 - math.log(r * Arip)}
    out['keff2_over_L'] = out['keff2'] / L
    if s_star:                                                                   # F(1 - s*)/F(1) with the two-dimensional L
        sst = 1 / (1 + L); at = ln_a_t(R, zeros, d, Lam_h, c, 1 - sst)
        # ripple part of F(t): e0^2 kappa0^2 E_{P_t}[h_t^2 J(e0 h_t)] = (e0^2 kappa0^2 / 2) a(t) for the deep states (h_t << 1); J corrected below
        Jfac = Arip / (e0 ** 2 * kappa0 ** 2 * 0.5)                               # the J-correction at t = 1 (1 for h << 1)
        Ft_a = r * Arip + e0 ** 2 * kappa0 ** 2 * 0.5 * Jfac * math.exp(at['ln_a'] + L1)
        out.update({'s_star': sst, 'rho_star': Ft_a / A_a, 'J_correction': Jfac, 'cont_max_cancel': at['max_cancel_core']})
    return out


def gap_leading(B, A_a, r, q, kappa0=1.0, Esvmv=None):
    """the gap of the lifted state for sigma = 4 q / W'^2 (physical w-spread sigma W' -> 0): leading order in 1/W'^2 and in a.
    g = [2A + sigma^2 E[s_p M3]/(12 sqrt2)]/(sigma (A + B)),  E[s_p M3]/W'^2 -> 3 (kappa0^3 + kappa0^2 (B - 1))/sqrt2   (derivation)."""
    Esvmv = (B - 1) if Esvmv is None else Esvmv
    Ehat = 3 * (kappa0 ** 3 + kappa0 ** 2 * Esvmv) / math.sqrt(2)
    Arip = A_a / (1 + r)
    # sigma = 4q r a Arip;  sigma^2 E[s_p M3]/(12 sqrt2) = 16 q^2 r a Arip Ehat/(12 sqrt2);  A = a A_a.  A + B ~ B (A ~ a).
    return (2 * A_a + 16 * q * q * r * Arip * Ehat / (12 * math.sqrt(2))) / (4 * q * r * Arip * B)

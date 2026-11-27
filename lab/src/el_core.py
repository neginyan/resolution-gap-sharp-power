"""Stage EL: tools for the one-variable model at noise variance 1 (the notation of stage EK).   Python 3.11 grammar.
Model: Claude Fable 5.2 (claude-fable-5-2).

State: atoms x_j with log-weights lw_j and values m_j (|m_j| <= 1), on the line or periodic (period P; the atoms are repeated over images).
On a grid y the posterior weights r_j(y) (log domain) give
  logp, s = p'/p = E[X|y] - y, V = Var(X|y), h = E[m|y], hp = h' = Cov(m, X|y), nq = N'/p = E[m (X - y)|y],
  xbar_plus/minus = E[X | y, B = +-1]  (P(B = 1 | X) = (1 + m)/2).
Global quantities (expectations over Y ~ p):
  a = E[h^2], D = E[h'^2], Fp = int N'^2/p = E[nq^2], f2 = int (f')^2 with f = N/sqrt(p)  (f' = sqrt(p) (nq - s h / 2)),
  EV = E[h^2 (V - 1)], Es2 = E[h^2 s^2], EZ2 = E[h^2 E[Z^2|Y]] = E[h^2 (V + s^2)].
"""
import math
import numpy as np
from scipy.special import logsumexp

LN2 = math.log(2.0)


def fields(xs, lw, ms, y):
    xs = np.asarray(xs, float); lw = np.asarray(lw, float); ms = np.asarray(ms, float); y = np.asarray(y, float)
    u = xs[:, None] - y[None, :]                                    # x - y
    Lc = lw[:, None] - 0.5 * u * u - 0.5 * math.log(2 * math.pi)
    logp = logsumexp(Lc, axis=0); r = np.exp(Lc - logp[None, :])
    s = np.sum(r * u, 0)                                            # E[X - y | y]
    V = np.sum(r * u * u, 0) - s * s
    h = ms @ r
    nq = np.sum(r * ms[:, None] * u, 0)                             # E[m (X - y) | y] = N'/p
    hp = nq - h * s
    wp = r * (1 + ms[:, None]) / 2; wm = r * (1 - ms[:, None]) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        xbp = np.sum(wp * u, 0) / np.sum(wp, 0) + y; xbm = np.sum(wm * u, 0) / np.sum(wm, 0) + y
    return {'y': y, 'logp': logp, 's': s, 'V': V, 'h': h, 'hp': hp, 'nq': nq, 'xbp': xbp, 'xbm': xbm}


def images(xs, lw, ms, P, lo, hi, pad=13.0):
    """the atoms of a periodic state repeated so that [lo - pad, hi + pad] is covered"""
    xs = np.asarray(xs, float); lw = np.asarray(lw, float); ms = np.asarray(ms, float)
    l0 = int(math.floor((lo - pad - xs.max()) / P)); l1 = int(math.ceil((hi + pad - xs.min()) / P))
    ls = np.arange(l0, l1 + 1)
    X = (xs[:, None] + ls[None, :] * P).ravel()
    keep = (X >= lo - pad) & (X <= hi + pad)
    return X[keep], np.repeat(lw, len(ls))[keep], np.repeat(ms, len(ls))[keep]


def state_grid(st, n=None, span=13.0, dy=None):
    """st: dict with x, w (or lw), m and optionally P.  Returns the fields on a grid, the integration weights wt (with p included, normalised so
    that sum(wt) = 1: wt_i = p(y_i) dy / mass) and dy."""
    xs = np.asarray(st['x'], float); ms = np.asarray(st['m'], float)
    lw = np.asarray(st['lw'], float) if 'lw' in st else np.log(np.asarray(st['w'], float))
    if st.get('P'):
        P = float(st['P']); n = n or int(max(2048, 400 * P)); y = np.arange(n) * P / n; dyy = P / n
        X, LW, M = images(xs % P, lw, ms, P, 0.0, P)
        F = fields(X, LW, M, y)
    else:
        lo, hi = xs.min() - span, xs.max() + span
        if dy is None: n = n or int(max(6001, 300 * (hi - lo)))
        else: n = int((hi - lo) / dy) + 1
        y = np.linspace(lo, hi, n); dyy = y[1] - y[0]
        F = fields(xs, lw, ms, y)
    lg = F['logp']; wt = np.exp(lg - lg.max()); wt = wt / wt.sum()
    F['wt'] = wt; F['dy'] = dyy
    return F


def globals_(F):
    wt, h, hp, s, V, nq = F['wt'], F['h'], F['hp'], F['s'], F['V'], F['nq']
    a = float(np.sum(wt * h * h)); D = float(np.sum(wt * hp * hp)); Fp = float(np.sum(wt * nq * nq))
    f2 = float(np.sum(wt * (nq - 0.5 * s * h) ** 2))
    EV = float(np.sum(wt * h * h * (V - 1))); Es2 = float(np.sum(wt * h * h * s * s)); EZ2 = float(np.sum(wt * h * h * (V + s * s)))
    L = -math.log(a)
    return {'a': a, 'L': L, 'D': D, 'Fp': Fp, 'f2': f2, 'EV': EV, 'Es2': Es2, 'EZ2': EZ2, 'E': D / a - L, 'Eprime': Fp / a - L,
            'Vmax': float(np.max(V[wt > 1e-300])), 'E_nu_V': float(np.sum(wt * h * h * V) / a)}


# ----------------------------------------------------------------- the enemies
def lattice(k, nper=None):
    P = 2 * math.pi / k
    return {'x': [0.0, P / 2], 'w': [0.5, 0.5], 'm': [1.0, -1.0], 'P': P, 'name': 'lattice k=%g' % k}


def lattice_line(k, half_width):
    """a long finite alternating lattice (spacing pi/k) covering [-half_width, half_width]; for local (window) statements"""
    d = math.pi / k; J = int(math.ceil(half_width / d))
    j = np.arange(-J, J + 1)
    return {'x': (j * d).tolist(), 'w': np.ones(len(j)).tolist(), 'm': ((-1.0) ** np.abs(j)).tolist(), 'name': 'finite lattice k=%g' % k}


def sym_valley(lam, rr):
    R = math.sqrt(2 * lam * rr)
    return {'x': [-R, R, 0.0], 'lw': [math.log(0.5), math.log(0.5), -lam], 'm': [0.0, 0.0, 1.0], 'name': 'valley lam=%g R2/2lam=%g' % (lam, rr)}


def one_sided(lam, u):
    c = math.sqrt(2 * lam * u)
    return {'x': [0.0, c], 'lw': [0.0, -lam], 'm': [0.0, 1.0], 'name': 'one-sided lam=%g u=%g' % (lam, u)}


def binomial(n, delta):
    return {'x': [j * delta for j in range(n + 1)], 'w': [float(math.comb(n, j)) for j in range(n + 1)], 'm': [(-1.0) ** j for j in range(n + 1)],
            'name': 'binomial n=%d delta=%g' % (n, delta)}


def valley_lattice(R, lam, d, nat=7):
    """heavy walls (m = 0) at +-R and a light alternating lattice (total weight e^-lam, spacing d, nat atoms) in between"""
    j = np.arange(nat) - (nat - 1) / 2
    xs = [-R, R] + (j * d).tolist(); lw = [math.log(0.5), math.log(0.5)] + [-lam - math.log(nat)] * nat; ms = [0.0, 0.0] + ((-1.0) ** np.arange(nat)).tolist()
    return {'x': xs, 'lw': lw, 'm': ms, 'name': 'valley+lattice R=%g lam=%g d=%g' % (R, lam, d)}


def random_state(rng, J):
    return {'x': np.sort(rng.uniform(-4, 4, J)).tolist(), 'w': rng.uniform(0.05, 1, J).tolist(), 'm': rng.uniform(-1, 1, J).tolist(), 'name': 'random J=%d' % J}


def enemies(rng=None, quick=False):
    rng = rng or np.random.default_rng(20261126)
    E = [lattice(k) for k in (1, 1.5, 2, 3, 4, 5, 6)]
    for lam in (20, 40, 80):
        for rr in (0.90, 0.94, 0.98, 1.00, 1.10): E.append(sym_valley(lam, rr))
    for n in (1, 2, 3, 4, 6, 8):
        for dl in (0.1, 0.3, 1.5): E.append(binomial(n, dl))
    for lam in (20, 80):
        for u in (0.2, 1 / 3, 0.6): E.append(one_sided(lam, u))
    for R, lam, d in ((4, 9, 1.0), (5, 14, 0.8), (6, 20, 0.7), (4, 6, 1.2)): E.append(valley_lattice(R, lam, d))
    for J in (3, 4, 5, 6, 8):
        for _ in range(2 if quick else 4): E.append(random_state(rng, J))
    return E


def tanh_state(n, delta):
    """atoms (j - n/2) delta, weights C(n, j) exp(x_j^2/2), m_j = (-1)^(n-j):  then N = phi(y) (2 sinh(delta y/2))^n, p = phi(y) (2 cosh(delta y/2))^n
    and h(y) = tanh(delta y/2)^n exactly: a zero of order n of N at y = 0 (stage EL; the product form of the window inequality is sharp here)."""
    xs = [(j - n / 2) * delta for j in range(n + 1)]
    return {'x': xs, 'lw': [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + x * x / 2 for j, x in enumerate(xs)],
            'm': [(-1.0) ** (n - j) for j in range(n + 1)], 'name': 'tanh^n state n=%d delta=%g' % (n, delta)}


def logconvex_valley(b, c, kappa, R1, R0, spacing=0.1):
    """a log-convex valley with a hidden ripple (stage EL): mu ~ exp(b x^2/2) on [-R0, R0] (atoms on a fine grid), m = cos(kappa x) exp(-c x^2/2)
    on |x| <= R1 and 0 outside.  In the core the posterior is Gaussian with variance V = 1/(1 - b) and h has frequency kappa V' and amplitude
    exp(-kappa^2 V'/2), V' = 1/(1 - b + c): locally (frequency)^2 = V' ln(1/amplitude^2)."""
    xs = np.arange(-R0, R0 + 1e-9, spacing)
    ms = np.where(np.abs(xs) <= R1, np.cos(kappa * xs) * np.exp(-c * xs * xs / 2), 0.0)
    return {'x': xs.tolist(), 'lw': (b * xs * xs / 2).tolist(), 'm': ms.tolist(), 'name': 'log-convex valley b=%g c=%g kappa=%g R1=%g R0=%g' % (b, c, kappa, R1, R0)}

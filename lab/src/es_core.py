"""Stage ES: one-dimensional evaluator at any noise variance t, for states  mu = sum_j w_j N(x_j, S_j^2)  with marks m_j in [-1, 1]
(point atoms: S_j = 0; optionally periodic with period P).  Everything from posterior moments, in the log domain:
   p_t = mu*phi_t,  h = E[m|y],  s = (ln p_t)' = (E[X|y] - y)/t,  V = Var(X|y),  s' = (V - t)/t^2,
   h' = E[m (X - xbar)|y]/t,   h'' = (E[m (X - xbar)^2|y] - h V)/t^2.
quant(st, t) returns a_t = E[h^2], D = E[h'^2], T = E[s' h'^2], Tp = E[(s')_+ h'^2], H2 = E[h''^2], Lh2 = E[(h'' + s h')^2], B = E[s^2],
W = E[(V - t)_+ V]/t^3 (the integrand of the valley functional), a0 = sum w m^2.     Python 3.11 grammar."""
import math
import numpy as np
from scipy.special import logsumexp


def state(x, lw, m, S=None, P=None):
    x = np.asarray(x, float); lw = np.asarray(lw, float); lw = lw - logsumexp(lw)
    return {'x': x, 'lw': lw, 'm': np.asarray(m, float), 'S': np.zeros(len(x)) if S is None else np.asarray(S, float), 'P': P}


def fields(st, t, ppu=40, span=10.0, y=None):
    x, lw, m, S, P = st['x'], st['lw'], st['m'], st['S'], st['P']; var = S * S + t; sc = math.sqrt(float(var.min()))
    if P is not None:
        k = int(math.ceil((span * math.sqrt(float(var.max()))) / P)) + 1; sh = np.arange(-k, k + 1) * P
        x = (x[None, :] + sh[:, None]).ravel(); lw = np.tile(lw, len(sh)); m = np.tile(m, len(sh)); S = np.tile(S, len(sh)); var = S * S + t
        if y is None: n = max(64, int(math.ceil(P / sc * ppu))); y = (np.arange(n) + 0.381966) * P / n
        dy = P / len(y)
    else:
        if y is None:
            lo = float((x - span * np.sqrt(var)).min()); hi = float((x + span * np.sqrt(var)).max()); n = int(math.ceil((hi - lo) / sc * ppu)) + 1; y = lo + (hi - lo) * (np.arange(n) + 0.381966) / n
        dy = y[1] - y[0]
    out = {k_: np.empty(len(y)) for k_ in ('lp', 'h', 's', 'V', 'h1', 'h2')}; rows = max(1, int(4e6 // len(x)))
    for i0 in range(0, len(y), rows):
        Y = y[i0:i0 + rows, None]; d = Y - x[None, :]; la = lw[None, :] - 0.5 * d * d / var[None, :] - 0.5 * np.log(2 * math.pi * var[None, :])
        lp = logsumexp(la, axis=1); r = np.exp(la - lp[:, None]); dj = -t * d / var[None, :]; vj = (S * S * t / var)[None, :]
        ts = np.sum(r * dj, 1); c = dj - ts[:, None]; V = np.sum(r * (vj + c * c), 1); h = r @ m; sl = slice(i0, i0 + rows)
        out['lp'][sl] = lp; out['h'][sl] = h; out['s'][sl] = ts / t; out['V'][sl] = V; out['h1'][sl] = np.sum(r * m[None, :] * c, 1) / t
        out['h2'][sl] = (np.sum(r * m[None, :] * (vj + c * c), 1) - h * V) / (t * t)
    out['y'] = y; out['dy'] = dy; return out


def quant(st, t, ppu=40, span=10.0):
    f = fields(st, t, ppu, span); pw = np.exp(f['lp']) * f['dy']; M = pw.sum(); pw = pw / M
    if st['P'] is None and abs(M - 1) > 1e-6: raise ValueError('mass %.3e' % (M - 1))
    s1 = (f['V'] - t) / (t * t); E = lambda g: float(np.sum(pw * g)); a = E(f['h'] ** 2)
    return {'t': t, 'a': a, 'L': math.log(1 / a), 'D': E(f['h1'] ** 2), 'T': E(s1 * f['h1'] ** 2), 'Tp': E(np.maximum(s1, 0) * f['h1'] ** 2), 'H2': E(f['h2'] ** 2),
            'Lh2': E((f['h2'] + f['s'] * f['h1']) ** 2), 'B': E(f['s'] ** 2), 'W': E(np.maximum(f['V'] - t, 0) * f['V']) / t ** 3, 'a0': float(np.sum(np.exp(st['lw']) * st['m'] ** 2)),
            'smax': float(s1.max()), 'n': len(pw), 'S2': E(s1 ** 2), 'S4': E(f['s'] ** 4)}


def toll(st, tmin=None, nt=80, ppu=40, span=10.0, keep=False):
    """the two sides of the toll inequality  D/a <= L + ln a0 + int_0^1 t E_t[s' h'^2]/a_t dt   (Gauss-Legendre in ln t on [tmin, 1];
    below tmin the atoms are separate and the integrand is negligible: checked by the caller through 'tail')"""
    if tmin is None:
        d = np.diff(np.sort(st['x'])); d = d[d > 1e-9]; dmin = float(d.min()) if len(d) else 1.0
        if st['P'] is not None: dmin = min(dmin, st['P'] if len(st['x']) == 1 else dmin)
        Smin = float(st['S'].min()); tmin = min(1e-2, (dmin ** 2) / 400.0) if Smin == 0 else 1e-4
    u, wu = np.polynomial.legendre.leggauss(nt); lt = 0.5 * (u + 1) * math.log(1 / tmin) + math.log(tmin); wl = 0.5 * wu * math.log(1 / tmin); ts = np.exp(lt)
    q1 = quant(st, 1.0, ppu, span); Q = [quant(st, float(t), ppu, span) for t in ts]
    I = float(np.sum(wl * ts * ts * np.array([q['T'] / q['a'] for q in Q]))); Ip = float(np.sum(wl * ts * ts * np.array([q['Tp'] / q['a'] for q in Q])))
    Vf = float(np.sum(wl * ts * np.array([q['W'] for q in Q])))
    out = {'L': q1['L'], 'a': q1['a'], 'D_over_a': q1['D'] / q1['a'], 'B_P': q1['B'], 'a0': q1['a0'], 'ln_a0': math.log(q1['a0']), 'toll': I, 'toll_plus': Ip, 'valley_functional': Vf,
           'rhs': q1['L'] + math.log(q1['a0']) + I, 'slack': q1['L'] + math.log(q1['a0']) + I - q1['D'] / q1['a'], 'excess': q1['D'] / q1['a'] - q1['L'],
           'tail': abs(ts[0] ** 2 * Q[0]['T'] / Q[0]['a']), 'tmin': tmin, 'a_tmin_over_a0': Q[0]['a'] / q1['a0']}
    if keep: out['Q'] = Q; out['ts'] = ts
    return out


# ---- state builders -------------------------------------------------------------------------------------------------------------
def lattice(h, pattern=(1.0, -1.0)):
    n = len(pattern); return state((np.arange(n) + 0.5) * h, np.zeros(n), pattern, P=n * h)


def valley(R, zeros, d, Lam_h, S=0.0, offset=0.0, one_sided=False, flat_bottom=0.0):
    """walls N(+-R, S^2) (one wall if one_sided; flat_bottom > 0: a flat floor of that half-width made of a fine row of weak atoms is NOT used -
    instead the walls are rows of atoms |x| in [R, R + flat_bottom], spacing 0.25: a plateau with steep edges), EP product cluster at 'offset'"""
    import ep_core as EP
    if flat_bottom > 0:
        j = np.arange(0, flat_bottom + 1e-9, 0.25); xw = np.concatenate([-(R + j), R + j]); Sw = np.full(len(xw), S)
    else:
        xw = np.array([R] if one_sided else [-R, R]); Sw = np.full(len(xw), S)
    lww = np.full(len(xw), -math.log(len(xw))); xc, lwc, mc = EP.product_atoms(list(zeros), d, 0.0); xc = xc + offset
    lpw = logsumexp(lww - (offset - xw) ** 2 / (2 * (Sw ** 2 + 1)) - 0.5 * np.log(Sw ** 2 + 1)); lpc = logsumexp(lwc - (xc - offset) ** 2 / 2); lk = -Lam_h + lpw - lpc
    return state(np.concatenate([xw, xc]), np.concatenate([lww, lk + lwc]), np.concatenate([np.zeros(len(xw)), mc]), np.concatenate([Sw, np.zeros(len(xc))]))

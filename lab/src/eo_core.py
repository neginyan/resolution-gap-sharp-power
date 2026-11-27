"""Stage EO: the sign posterior of the mark-carrying part, in the log domain.   Python 3.11 grammar.  Model: Claude Fable 5.2 (claude-fable-5-2).

State: atoms x_j, log-weights, marks m_j (|m_j| <= 1); atoms with m = 0 are background.  ptil = (|m| mu) * phi, stil = ptil'/ptil, Vtil,
g = N/ptil = P(+|y) - P(-|y) (colour bias inside the mark-carrying part), xbar+-, V+- (posterior mean and variance inside each colour),
Delta = xbar+ - xbar-,  g' = (1 - g^2) Delta/2,  Delta' = V+ - V-,   Q := -g g'' = g^2 (1 - g^2) Delta^2/2 - g (1 - g^2)(V+ - V-)/2.
omega = ptil^2/p.  With theta = 0, 1/2, 1:   int N'^2/p,  int f'^2,  D  =  int omega (g' + g (stil - theta s))^2.
Reference identity (R):   int f'^2 = int omega [Q + g^2 (2 stil - s)^2/4].
All integrals are taken with weights exp(log omega - max) so that nothing under- or overflows; mu is normalised to total mass 1.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import logsumexp
import el_core as C
LPHI0 = -0.5 * math.log(2 * math.pi)


def sf(st, ppu=None, span=12.0, keep=False):
    xs = np.asarray(st['x'], float); ms = np.asarray(st['m'], float)
    lw = np.asarray(st['lw'], float) if 'lw' in st else np.log(np.asarray(st['w'], float)); lw = lw - logsumexp(lw)
    if st.get('P'):
        P = float(st['P']); n = int(max(1024, 240 * P)); y = np.arange(n) * P / n; dy = P / n
        X, LW, M = C.images(xs % P, lw, ms, P, 0.0, P, pad=16.0)
    else:
        lo, hi = xs.min() - span, xs.max() + span; scale = float(np.max(np.abs(xs - xs.mean()))) if len(xs) > 1 else 1.0
        ppu = ppu or int(min(max(120, 12 * scale), 1800)); y = np.linspace(lo, hi, int(ppu * (hi - lo)) + 1); dy = y[1] - y[0]; X, LW, M = xs, lw, ms
    u = X[:, None] - y[None, :]; Lc = LW[:, None] - 0.5 * u * u + LPHI0
    logp = logsumexp(Lc, axis=0); r = np.exp(Lc - logp[None, :]); s = np.sum(r * u, 0); V = np.sum(r * u * u, 0) - s * s
    sig = np.abs(M) > 0; Lt = Lc[sig] + np.log(np.abs(M[sig]))[:, None]; ut = u[sig]; lpt = logsumexp(Lt, axis=0); rt = np.exp(Lt - lpt[None, :])
    stl = np.sum(rt * ut, 0); Vtl = np.sum(rt * ut * ut, 0) - stl * stl
    pos = M[sig] > 0
    if pos.any() and (~pos).any():
        lpp = logsumexp(Lt[pos], axis=0); lpm = logsumexp(Lt[~pos], axis=0)
        rp = np.exp(Lt[pos] - lpp[None, :]); rm = np.exp(Lt[~pos] - lpm[None, :])
        xp = np.sum(rp * ut[pos], 0); xm = np.sum(rm * ut[~pos], 0); Vp = np.sum(rp * ut[pos] ** 2, 0) - xp * xp; Vm = np.sum(rm * ut[~pos] ** 2, 0) - xm * xm
        hl = np.clip((lpp - lpm) / 2, -350, 350); g = np.tanh(hl); om = 1 / np.cosh(hl) ** 2; Dl = xp - xm; dV = Vp - Vm
    else:
        g = np.full_like(y, 1.0 if pos.any() else -1.0); om = np.zeros_like(y); Dl = np.zeros_like(y); dV = np.zeros_like(y)
    gp = 0.5 * om * Dl; Q = 0.5 * g * g * om * Dl * Dl - 0.5 * g * om * dV
    lom = 2 * lpt - logp; c = float(lom.max()); W = np.exp(lom - c) * dy
    ar = float(np.sum(W * g * g)); L = -(c + math.log(ar)); nu = W * g * g / ar
    I = lambda th: float(np.sum(W * (gp + g * (stl - th * s)) ** 2) / ar)
    lS1 = float(logsumexp(lw[np.abs(ms) > 0] + np.log(np.abs(ms[np.abs(ms) > 0]))))
    ym = float(np.sum(nu * y)); out = {
        'L': L, 'Fp_a': I(0.0), 'f2_a': I(0.5), 'D_a': I(1.0), 'f2_id_a': float(np.sum(W * (Q + 0.25 * g * g * (2 * stl - s) ** 2)) / ar),
        'f2_id_third_a': float(np.sum(W * (Q + g * g * (2 * stl - s) ** 2 / 3)) / ar), 'f2_id_noasym_a': float(np.sum(W * (0.5 * g * g * om * Dl * Dl + 0.25 * g * g * (2 * stl - s) ** 2)) / ar),
        'Efreq': float(np.sum(W * Q) / ar), 'Vbtw2': float(np.sum(W * 0.5 * g * g * om * Dl * Dl) / ar), 'Aas': float(np.sum(W * (-0.5 * g * om * dV)) / ar),
        'EZ2': float(np.sum(nu * (V + s * s))), 'Es2': float(np.sum(nu * s * s)), 'EV': float(np.sum(nu * V)), 'Gam': float(np.sum(nu * (Vtl + stl * stl))), 'Est2': float(np.sum(nu * stl * stl)),
        'cross': float(np.sum(nu * (stl * stl - stl * s))), 'Lstroke': float(np.sum(nu * (LPHI0 - logp))), 'Var_nu': float(np.sum(nu * (y - ym) ** 2)), 'lS1': lS1,
        'J_sup': float(np.max(0.5 * (V + s * s) - (LPHI0 - logp))), 'J06_sup': float(np.max(0.6 * (V + s * s) - (LPHI0 - logp))), 'mass': float(np.exp(logsumexp(logp)) * dy) if not st.get('P') else 1.0}
    out['E'] = out['D_a'] - L; out['Ef'] = out['f2_a'] - L
    if keep: out.update({'y': y, 'g': g, 'om': om, 'Dl': Dl, 'dV': dV, 'Vtl': Vtl, 'stl': stl, 's': s, 'V': V, 'nu': nu, 'logp': logp, 'lpt': lpt, 'Q': Q, 'W': W})
    return out


def dipole(d, fp=0.5, lwA=0.0, bg_x=(), bg_lw=(), name=''):
    """two atoms at +-d/2 (m = +-1, weights exp(lwA) fp and exp(lwA)(1 - fp)) and background atoms (m = 0)"""
    xs = [d / 2, -d / 2] + list(bg_x); lw = [lwA + math.log(fp), lwA + math.log(1 - fp)] + list(bg_lw); ms = [1.0, -1.0] + [0.0] * len(bg_x)
    return {'x': xs, 'lw': lw, 'm': ms, 'name': name or 'dipole d=%g fp=%g' % (d, fp)}


def backgrounds():
    """the family of backgrounds for a cluster at the origin: (name, bg_x, bg_lw, lwA)"""
    out = [('none', [], [], 0.0)]
    for R in (4.0, 8.0, 16.0, 32.0, 64.0):
        for Lh in (-4.0, 0.0, 4.0, 16.0): out.append(('walls R=%g Lam_h=%g' % (R, Lh), [-R, R], [math.log(0.5)] * 2, -(R * R / 2 + Lh)))
    for R in (6.0, 16.0):
        for Lh in (0.0, 6.0):
            out.append(('one wall R=%g Lam_h=%g' % (R, Lh), [R], [0.0], -(R * R / 2 + Lh)))
            out.append(('shifted walls %g, %g Lam_h=%g' % (-R, 0.6 * R, Lh), [-R, 0.6 * R], [math.log(0.5)] * 2, -(0.18 * R * R + Lh)))
    for lam in (0.0, 6.0, 30.0): out.append(('heavy atom at the centre lam=%g' % lam, [0.0], [0.0], -lam))
    for sp, lam in ((1.0, 4.0), (2.5, 4.0), (2.5, 20.0)): out.append(('m=0 lattice spacing %g lam=%g' % (sp, lam), (np.arange(-12, 13) * sp).tolist(), [-math.log(25.0)] * 25, -lam))
    rng = np.random.default_rng(11)
    for i in range(4): out.append(('random atoms %d' % i, rng.uniform(-8, 8, 5).tolist(), rng.uniform(-3, 0, 5).tolist(), -rng.uniform(0, 25)))
    return out

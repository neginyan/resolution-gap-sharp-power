"""Stage ER: states as term lists, evaluated (1) by paper F's exact point fields through stage EE's engine (ee_engine.quantities with TT = terms),
(2) by er_def.gap_def (definition, own closed forms).  Family V (the valley): walls at v = +-R sigma (optionally smooth, or rows of atoms), the EP
product cluster on the floor, colours as a slow window chi(w) = c exp(-w^2/(2 ellc^2 sigma)), common w-width w0 sqrt(sigma), optional outer
background, optional shear v -> v + t' sqrt(sigma) w.   v in sigma, w in sqrt(sigma) units.   Python 3.11 grammar."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import logsumexp
import ed_common as C
import ed_engine as G
import ee_engine as EE
import ep_core as EP
import er_def

LPHI0 = -0.5 * math.log(2 * math.pi)


def evF(sig, T, vn, wn, Tb=None):
    """paper F's engine (through stage EE's quantities); returns the EE record (g, g_sqrt_l, theta, Q, W2, A, B, K, cases, H2, ...)"""
    old = G.v_grid; G.v_grid = lambda *a, **k: np.asarray(vn)
    try:
        q = EE.quantities(sig, [(1.0, 0.0, 1.0)], [], 1.0, TT=(T, Tb if Tb is not None else T[:1], np.asarray(wn)))
    finally:
        G.v_grid = old
    import json
    q = json.loads(json.dumps(q, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x)))
    q = EE.finish(q); t = q['T1']; A, B, th = t['A'], t['B'], q['theta']
    q['A'] = A; q['B'] = B; q['L'] = math.log(1 / A)
    q['kAM2'] = sig * sig * (A + B) ** 2 / (4 * A * th * B) if th > 0 else float('inf')
    q['case'] = 1 if q['case1'] and not q['case2'] else (2 if q['case2'] else 3)
    return q


def summ(q):
    return {k: q[k] for k in ('sigma', 'g', 'g_sqrt_l', 'A', 'B', 'theta', 'Q', 'W2', 'k_eff2', 'kAM2', 'L', 'case1', 'case2', 'case3_text', 'case3_op', 'H2', 'Var_Xz', 'eps', 'C_w',
                              'branch_a', 'branch_ap', 'n_points')}


def atoms1d(R, zeros, d, Lam_h, Sv=0.0, J=1, delta=1.0, taper=4.0, c0=0.0):
    """1-D layout: wall atoms (positions, ln weights, smear), cluster atoms (positions, ln weights, marks).  The cluster's density at the floor is
    exp(-Lam_h) times the walls' (both after the unit noise), as in ep_core.product_eval."""
    j = np.arange(J); wj = np.exp(-(j * delta) ** 2 / (2 * taper ** 2)); wj = wj / wj.sum() / 2
    xw = np.concatenate([-(R + j * delta), R + j * delta]); lww = np.log(np.concatenate([wj, wj])); tau = 1 + Sv * Sv
    lpw0 = logsumexp(lww - xw ** 2 / (2 * tau)) - 0.5 * math.log(tau)
    if zeros is None or len(zeros) == 0: return xw, lww, np.zeros(0), np.zeros(0), np.zeros(0)
    xc, lwc, mc = EP.product_atoms(zeros, d, c0)
    lpc0 = logsumexp(lwc - xc ** 2 / 2); lk = -Lam_h + lpw0 - lpc0
    return xw, lww, xc, lk + lwc, mc


def valley(sig, R=3.0, zeros=(0.0,), d=1.0, Lam_h=-2.0, w0=3.0, ellc=1.0, camp=0.999, Sv=0.0, J=1, delta=1.0, taper=4.0, c0=0.0, shear=0.0,
           bg=None, eps=1.0, wall_w0=None, dv=0.12, nw=24):
    """terms, v-nodes, w-nodes of a family-V state.  bg = dict(beta, vb, Lv, Lw) (outer background; weight beta, the valley gets 1 - beta).
    wall_w0: a separate w-width for the walls (default: w0, as the cluster)."""
    s = math.sqrt(sig); xw, lww, xc, lwc, mc = atoms1d(R, zeros, d, Lam_h, Sv, J, delta, taper, c0)
    lZ = logsumexp(np.concatenate([lww, lwc])); beta = bg['beta'] if bg else 0.0; lv = math.log(1 - beta) - lZ; t = shear * s; T = []
    def cov(Svs, Ww2):                       # v = x + t w + Sv sigma xi,  w ~ N(0, Ww2 sigma)
        sw_ = Ww2 * sig; return np.array([[Svs ** 2 * sig * sig + t * t * sw_, t * sw_], [t * sw_, sw_]])
    Ww = wall_w0 or w0
    for x, lw in zip(xw, lww): T.append((lv + lw, np.array([x * sig, 0.0]), cov(Sv, Ww ** 2), np.zeros(2)))
    Sc2 = 1 / (1 / w0 ** 2 + 1 / ellc ** 2)
    for x, lw, m in zip(xc, lwc, mc):
        T.append((lv + lw, np.array([x * sig, 0.0]), cov(0.0, w0 ** 2), np.zeros(2)))
        if m != 0 and camp > 0:
            T.append((lv + lw + math.log(abs(m) * camp * math.sqrt(Sc2) / w0) + (1j * math.pi if m < 0 else 0.0), np.array([x * sig, 0.0]), cov(0.0, Sc2), np.zeros(2)))
    Tb = T[:1]
    if bg:
        Tb = [(math.log(beta), np.array([bg.get('vb', 0.0) * sig, 0.0]), np.diag([(bg['Lv'] * sig) ** 2, bg['Lw'] ** 2 * sig]), np.zeros(2))]; T = Tb + T
    # nodes
    Wmax = max(Ww, w0); ext_sh = abs(shear) * 7 * Wmax; tau = math.sqrt(1 + Sv * Sv)
    allx = np.concatenate([xw, xc]); lo, hi = allx.min() - 8 * tau - ext_sh, allx.max() + 8 * tau + ext_sh
    pts = [np.arange(lo, hi + 1e-9, dv)]
    if bg:
        Lo = math.sqrt(bg['Lv'] ** 2 + 1); vb = bg.get('vb', 0.0); pts.append(np.arange(vb - 7 * Lo, vb + 7 * Lo + 1e-9, Lo / 30))
    vn = np.unique(np.concatenate(pts)) * sig
    wp = [np.arange(-7 * Wmax, 7 * Wmax + 1e-9, Wmax / nw), np.arange(-7 * min(Ww, w0), 7 * min(Ww, w0) + 1e-9, min(Ww, w0) / nw)]
    if len(xc) and camp > 0: e = math.sqrt(Sc2); wp.append(np.arange(-8 * e, 8 * e + 1e-9, e / nw))
    if bg: wp.append(np.arange(-7 * bg['Lw'], 7 * bg['Lw'] + 1e-9, bg['Lw'] / nw))
    wn = np.unique(np.concatenate(wp)) * s
    return T, Tb, vn, wn


def both(sig, T, Tb, vn, wn):
    q = summ(evF(sig, T, vn, wn, Tb)); dd = er_def.gap_def(T, sig, vn, wn)
    q['def'] = dd; q['rel_g'] = abs(dd['g_br'] / q['g'] - 1); return q

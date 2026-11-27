"""Stage ER: the three 'tolls' in two dimensions (family V), the tilt, and the minimisation of the gap in family V.
Every row: paper F's engine (through stage EE's quantities) and the definition (er_def) on the same nodes.   usage: python er_tolls2d.py [part ...]"""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import minimize
import er_engine as E, er_def

RES = os.path.join(os.path.dirname(HERE), 'results'); SIG = 1e-12
CL = {1: dict(zeros=(0.0,)), 2: dict(zeros=(-0.35, 0.35)), 4: dict(zeros=(-0.9, -0.25, 0.25, 0.9))}


def row(sig=SIG, tag='', **kw):
    T, Tb, vn, wn = E.valley(sig, **kw); q = E.both(sig, T, Tb, vn, wn)
    q.update({'tag': tag, 'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}, 'g_sqrtB': q['g'] * math.sqrt(q['B'])})
    return q


def pr(q):
    print('%-34s g %.4f (def %.4f) g*sqrtB %.3f | A %.2e B %.4f theta/sig %.3g Q %.3g keff2 %.3f kAM2 %.3f | case1 %d case2 %d case3op %d H2 %d' % (
        q['tag'], q['g'], q['def']['g_br'], q['g_sqrtB'], q['A'], q['B'], q['theta'] / q['sigma'], q['Q'], q['k_eff2'], q['kAM2'], q['case1'], q['case2'], q['case3_op'], q['H2']), flush=True)


def toll1():
    """walls long in w: g >= 1/sqrt(B)"""
    rows = []
    for n in (1, 2):
        for w0 in (1.0, 2.0, 2.83, 4.0, 8.0, 16.0, 32.0, 64.0):
            best = None
            for ellc in (0.7, 1.0, 1.4, 2.0, 2.83, 4.0):
                if ellc > w0: continue
                q = row(tag='toll1 n=%d w0=%g ellc=%g' % (n, w0, ellc), R=3.0, Lam_h=-2.0, w0=w0, ellc=ellc, **CL[n])
                if best is None or q['g'] < best['g']: best = q
            rows.append(best); pr(best)
    return rows


def toll2():
    """the valley in a narrow w-window (width w0), with and without an outer background"""
    rows = []
    for w0 in (0.7, 1.0, 1.41, 2.0, 2.83, 4.0, 5.66):                                 # (a) the valley alone, no colours at all: 2/(w0^2 B) + w0^2/8 >= 1/sqrt(B)
        q = row(tag='toll2a walls only w0=%g' % w0, R=3.0, zeros=(), w0=w0); q['prediction'] = 2 / (w0 ** 2 * q['B']) + w0 ** 2 / 8; rows.append(q); pr(q)
    for beta in (0.5, 0.9, 0.99):
        for vb, name in ((80.0, 'apart'), (0.0, 'over the valley')):
            best = None
            for w0 in (1.0, 2.0, 2.83, 4.0):
                for ellc in (1.0, 2.0):
                    if ellc > w0: continue
                    q = row(tag='toll2b beta=%g bg %s w0=%g ellc=%g' % (beta, name, w0, ellc), R=3.0, Lam_h=-2.0, w0=w0, ellc=ellc, bg=dict(beta=beta, vb=vb, Lv=12.0, Lw=40.0), **CL[2])
                    if best is None or q['g'] < best['g']: best = q
            rows.append(best); pr(best)
    return rows


def toll3():
    """smooth walls (v-width Sv, tau = 1 + Sv^2) and rows of atoms: B falls, and so does the depth"""
    rows = []
    for Sv in (0.0, 1.0, 2.0, 3.0):
        tau = 1 + Sv * Sv
        for Reff in (3.0,):
            best = None
            for w0 in (2.0, 2.83, 4.0, 5.66, 8.0, 11.3):
                for ellc in (1.0, 2.0, 2.83):
                    if ellc > w0: continue
                    q = row(tag='toll3 Sv=%g R=%g w0=%g ellc=%g' % (Sv, Reff * tau, w0, ellc), R=Reff * tau, Sv=Sv, Lam_h=-2.0, w0=w0, ellc=ellc, dv=0.15, **CL[2])
                    if best is None or q['g'] < best['g']: best = q
            best['tau'] = tau; best['tau_B'] = tau * best['B']; rows.append(best); pr(best)
    for J in (4, 12):
        best = None
        for w0 in (2.83, 4.0, 5.66, 8.0, 11.3):
            q = row(tag='toll3 rows of atoms J=%d w0=%g' % (J, w0), R=3.0, J=J, delta=0.7, taper=1e3, Lam_h=-2.0, w0=w0, ellc=2.0, **CL[2])
            if best is None or q['g'] < best['g']: best = q
        rows.append(best); pr(best)
    return rows


def rotate(T, al):
    c, s = math.cos(al), math.sin(al); Rm = np.array([[c, -s], [s, c]]); return [(lc, Rm @ m, Rm @ S @ Rm.T, Rm @ k) for lc, m, S, k in T]


def tilt():
    rows = []
    for t in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):                                         # shear v -> v + t' sqrt(sigma) w: the wall carries w-information t'^2 sigma B
        q = row(tag='tilt shear t\'=%g' % t, R=3.0, Lam_h=-2.0, w0=2.83, ellc=2.0, shear=t, **CL[2]); rows.append(q); pr(q)
    base = rows[0]['g']
    for q in rows: q['prediction_base_plus_2t2'] = base + 2 * q['params']['shear'] ** 2
    # the real rotation (walls turned towards the line z = 0), sigma = 0.02 (the grid must resolve sigma along both axes)
    sig = 0.02
    for deg in (0.0, 5.0, 15.0, 30.0, 45.0):
        T, Tb, vn, wn = E.valley(sig, R=3.0, Lam_h=-2.0, w0=2.83, ellc=2.0, **CL[2]); al = math.radians(deg); T = rotate(T, -al); Tb = T[:1]
        ext = 7 * 2.83 * math.sqrt(sig) + 12 * sig; vn = np.arange(-ext * abs(math.sin(al)) - 12 * sig, ext * abs(math.sin(al)) + 12 * sig + 1e-12, 0.15 * sig)
        wn = np.arange(-ext, ext + 1e-12, 0.15 * sig if deg > 0 else 0.1 * math.sqrt(sig))
        q = E.both(sig, T, Tb, vn, wn); q.update({'tag': 'tilt rotation %g deg (sigma 0.02)' % deg, 'params': {'deg': deg}, 'g_sqrtB': q['g'] * math.sqrt(q['B']), 'prediction_2tan2_over_sigma': 2 * math.tan(al) ** 2 / sig})
        rows.append(q); pr(q)
    return rows


def optimise():
    """Nelder-Mead on the gap in family V (states are sigma-free in these units; the gap is the objective)"""
    out = []
    def state(x, n, with_bg):
        R, Lh, w0, ellc, d, sp, Sv = abs(x[0]), x[1], math.exp(x[2]), math.exp(x[3]), abs(x[4]) + 0.05, abs(x[5]), abs(x[6])
        zeros = {1: (0.0,), 2: (-sp, sp), 4: (-3 * sp, -sp, sp, 3 * sp)}[n]
        kw = dict(R=R, Lam_h=Lh, w0=w0, ellc=min(ellc, w0), d=d, zeros=zeros, Sv=Sv)
        if with_bg: kw['bg'] = dict(beta=1 / (1 + math.exp(-x[7])), vb=x[8], Lv=12.0, Lw=math.exp(x[9]))
        return kw
    def obj(x, n, with_bg, fine=False):
        if not (0.5 < abs(x[0]) < 9 and -8 < x[1] < 12 and -1.5 < x[2] < 5 and -1.5 < x[3] < 5 and abs(x[4]) < 4 and abs(x[5]) < 3 and abs(x[6]) < 3): return 1e9
        if with_bg and not (abs(x[7]) < 8 and abs(x[8]) < 150 and 0 < x[9] < 7): return 1e9
        try:
            kw = state(x, n, with_bg); T, Tb, vn, wn = E.valley(SIG, dv=0.12 if fine else 0.22, nw=24 if fine else 12, **kw); q = E.evF(SIG, T, vn, wn, Tb)
            return q['g'] if (np.isfinite(q['g']) and q['g'] > 0 and q['H2']) else 1e9
        except Exception:
            return 1e9
    for n in (2, 4):
        for with_bg in (False, True):
            best = None
            for x0 in ([3.0, -2.0, 1.0, 0.5, 1.0, 0.35, 0.0], [4.5, -4.0, 2.5, 0.7, 0.6, 0.3, 1.0]):
                x0 = np.array(x0 + ([0.0, 0.0, 4.0] if with_bg else []))
                r = minimize(obj, x0, args=(n, with_bg), method='Nelder-Mead', options={'maxfev': 160, 'xatol': 1e-3, 'fatol': 1e-6})
                if best is None or r.fun < best.fun: best = r
            kw = state(best.x, n, with_bg); q = row(tag='optimum V n=%d%s' % (n, ' + background' if with_bg else ''), **kw); q['g_fast'] = float(best.fun); out.append(q); pr(q)
    return out


if __name__ == '__main__':
    parts = sys.argv[1:] or ['toll1', 'toll2', 'toll3', 'tilt', 'optimise']
    fn = os.path.join(RES, 'er_tolls2d.json'); out = json.load(open(fn)) if os.path.exists(fn) else {}
    for p in parts:
        t0 = time.time(); out[p] = globals()[p](); out[p + '_seconds'] = time.time() - t0; json.dump(out, open(fn, 'w'), indent=1, default=float)

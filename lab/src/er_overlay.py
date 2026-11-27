"""Stage ER, families P and R: the EP multi-zero structure laid over recorded case-3 states (no walls), and over combs whose teeth act as walls.
A recorded periodic state  rho = bg (1 + sum_j c_j chi_j(w) cos(kv_j v/sigma + ph_j))  gets extra signed rows
     + beta chi_c(w) sum_i a_i m_i C(v - x_i sigma),      C = the mean-1 Gaussian comb of the state's period (tooth width sv sigma),
(a_i, m_i, x_i) = the atoms of stage EP's product cluster (n zeros).  The rows are ordinary ripples of the engine (their Fourier harmonics),
so paper F's point fields evaluate the whole state exactly (stage EE's quantities).  The raw density stays >= 0: beta <= beta_max (checked on a grid).
Base states: S1 paper F's comb, sigma = 1e-24 (g sqrt(l) = 1.2553); S3 paper F's 'amp' optimum, 1e-12; S4 the state of stage EC that breaks
paper F's Conjecture 18 most (packet family, 1e-24);  D: deep-valley combs (period >> sigma, thin bright teeth = walls) with the cluster on the floor.
usage: python er_overlay.py grid|polish|deep"""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import minimize
import ed_common as C
import ed_engine as G
import ee_engine as EE
import ep_core as EP

RES = os.path.join(os.path.dirname(HERE), 'results'); KREPO = os.environ.get('K_REPO', '../resolution-gap-every-state')
CL = {1: (0.0,), 2: (-0.35, 0.35), 4: (-0.9, -0.25, 0.25, 0.9)}


def base_states():
    F13 = {r['label']: r for r in json.load(open(os.path.join(RES, 'er_base_states.json')))}
    return F13


def pattern(n, d, scale, centre, kb, sv, sign=1.0, mtol=1e-9):
    """Fourier coefficients b_m (m >= 0) of sum_i a_i m_i C(v - x_i): atoms of the product cluster with zeros CL[n]*scale, around 'centre' (sigma units)"""
    xj, lw, mj = EP.product_atoms([z * scale for z in CL[n]], d, 0.0); a = np.exp(lw - lw.max()); a = a / a.sum(); xs = centre + xj
    ms = np.arange(0, 40); b = np.array([math.exp(-(m * kb * sv) ** 2 / 2) * np.sum(a * mj * np.exp(-1j * m * kb * xs)) for m in ms]) * sign
    keep = [m for m in ms if abs(b[m]) * math.exp(-(m * kb) ** 2 / 2) > mtol * max(abs(b[:3]) * np.exp(-(ms[:3] * kb) ** 2 / 2)) or m <= 2]     # harmonics that survive the noise
    return [(int(m), complex(b[m])) for m in keep]


def rows_rip(pat, beta, kb, ellc, wc):
    rip = []
    for m, b in pat:
        if abs(b) == 0: continue
        if m == 0: rip.append(dict(c=beta * abs(b.real), ell=ellc, kv=0.0, w0=wc, ph=(0.0 if b.real > 0 else math.pi)))
        else: rip.append(dict(c=2 * beta * abs(b), ell=ellc, kv=m * kb, w0=wc, ph=float(np.angle(b))))
    return rip


def beta_max(st, pat, kb, ellc, wc):
    """largest beta with raw density >= 0 (grid over one period and the colour window)"""
    v = np.linspace(0, 2 * math.pi / kb, 721); w = wc + ellc * np.linspace(-3, 3, 61); V, W = np.meshgrid(v, w, indexing='ij')
    base = np.ones_like(V)
    for r in st['rip']: base += r['c'] * np.exp(-(W - r.get('w0', 0.0)) ** 2 / (2 * r['ell'] ** 2)) * np.cos(r['kv'] * V + r.get('ph', 0.0))
    P = np.zeros_like(V)
    for m, b in pat: P += (b.real if m == 0 else 2 * (b * np.exp(1j * m * kb * V)).real)
    P *= np.exp(-(W - wc) ** 2 / (2 * ellc ** 2)); neg = P < 0
    return float(np.min(base[neg] / -P[neg])) if neg.any() else float('inf'), float(base.min())


def ev(st, extra=(), **over):
    sig = st['sigma']; kw = dict(st.get('kw', {})); kw.update(st.get('settings', {})); kw.update(over)
    q = EE.quantities(sig, [tuple(b) for b in st['bg']], list(st['rip']) + list(extra), st['Lv_sig'], **kw)
    q = EE.finish(json.loads(json.dumps(q, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x))))
    t = q['T1']; q['A'], q['B'] = t['A'], t['B']; al = q['A_frac']; q['kAM2'] = sig * sig / (4 * q['theta'] * al * (1 - al)) if q['theta'] > 0 else float('inf')
    return {k: q[k] for k in ('sigma', 'g', 'g_sqrt_l', 'A', 'B', 'theta', 'Q', 'k_eff2', 'kAM2', 'case1', 'case2', 'case3_text', 'case3_op', 'H2', 'eps', 'C_w', 'branch_a', 'branch_ap', 'A_frac', 'n_points')}


def grid():
    S = base_states(); fn = os.path.join(RES, 'er_overlay_grid.json'); out = json.load(open(fn)) if os.path.exists(fn) else {}
    for name in ('S3 paper F amp 1e-12', 'S4 EC packet 1e-24 (breaks Conjecture 18)', 'S1 paper F comb 1e-24'):
        st = S[name]['state']; kb = st['kw']['periodic_kb']; ell = st['rip'][0]['ell']; wc = st['rip'][0].get('w0', 0.0)
        o = out.setdefault(name, {'rows': []}); done = {r['tag'] for r in o['rows']}
        if 'base' not in o: t0 = time.time(); o['base'] = ev(st); o['base_seconds'] = time.time() - t0; o['recorded_g_sqrt_l'] = S[name]['g_sqrt_l']; json.dump(out, open(fn, 'w'), indent=1, default=float)
        g0 = o['base']['g']; print('%s: base g sqrt(l) %.5f (recorded %.5f)  period %.2f sigma  %.0fs' % (name, o['base']['g_sqrt_l'], S[name]['g_sqrt_l'], 2 * math.pi / kb, o['base_seconds']), flush=True)
        for n in (2, 4):
            for cname, centre in (('trough', math.pi / kb), ('crest', 0.0)):
                for sign in (1.0, -1.0):
                    pat = pattern(n, 0.6, min(1.0, 2.0 / kb), centre, kb, 0.3, sign); bm, _ = beta_max(st, pat, kb, ell, wc)
                    for f in (0.1, 1.0):
                        tag = 'n=%d %s sign %+d beta %.2g*max' % (n, cname, sign, f)
                        if tag in done: continue
                        beta = f * min(bm, 10.0) * 0.999; q = ev(st, rows_rip(pat, beta, kb, ell, wc), nv=max(st['settings']['nv'], 16 * max(m for m, _ in pat)))
                        q.update({'tag': tag, 'beta': beta, 'beta_max': bm, 'dg_rel': q['g'] / g0 - 1, 'harmonics': [m for m, _ in pat]}); o['rows'].append(q); json.dump(out, open(fn, 'w'), indent=1, default=float)
                        print('   %-34s beta %.3g: g sqrt(l) %.5f  (rel. change %+.2e)  k_eff2 %.3f  kAM2 %.3f  case3op %d' % (tag, beta, q['g_sqrt_l'], q['dg_rel'], q['k_eff2'], q['kAM2'], q['case3_op']), flush=True)
        o['min_g_sqrt_l_with_rows'] = min(r['g_sqrt_l'] for r in o['rows']); o['min_rel_change'] = min(r['dg_rel'] for r in o['rows']); json.dump(out, open(fn, 'w'), indent=1, default=float)


def fine(name='S1 paper F comb 1e-24', nmax=4):
    """the coarse grid has only beta = 0.1 and 1 x beta_max.  For the nmax layouts whose 0.1 beta_max row changed g least, evaluate at 0.01 beta_max too:
    with rel(beta) = c1 beta + c2 beta^2 a negative slope c1 would show there as a negative change."""
    S = base_states(); st = S[name]['state']; kb = st['kw']['periodic_kb']; ell = st['rip'][0]['ell']; wc = st['rip'][0].get('w0', 0.0)
    fn = os.path.join(RES, 'er_overlay_grid.json'); out = json.load(open(fn)); o = out[name]; g0 = o['base']['g']; cand = []
    for n in (2, 4):
        for cname, centre in (('trough', math.pi / kb), ('crest', 0.0)):
            for sign in (1.0, -1.0):
                r = [q for q in o['rows'] if q['tag'].startswith('n=%d %s sign %+d beta 0.1' % (n, cname, sign))]
                if r: cand.append((abs(r[0]['dg_rel']), r[0]['beta'], r[0]['dg_rel'], n, cname, centre, sign))
    o['fine'] = []
    for _, b1, y1, n, cname, centre, sign in sorted(cand)[:nmax]:
        pat = pattern(n, 0.6, min(1.0, 2.0 / kb), centre, kb, 0.3, sign); bs = b1 / 10; q = ev(st, rows_rip(pat, bs, kb, ell, wc), nv=max(st['settings']['nv'], 16 * max(m for m, _ in pat)))
        y0 = q['g'] / g0 - 1; c2 = (y1 / b1 - y0 / bs) / (b1 - bs); c1 = y0 / bs - c2 * bs
        q.update({'tag': 'fine n=%d %s sign %+d beta 0.01*max' % (n, cname, sign), 'beta': bs, 'dg_rel': y0, 'c1': c1, 'c2': c2, 'fit_minimum_dg_rel': (-c1 * c1 / (4 * c2) if (c1 < 0 and c2 > 0) else 0.0)})
        o['fine'].append(q); json.dump(out, open(fn, 'w'), indent=1, default=float)
        print('   %-38s beta %.3g: g sqrt(l) %.6f  (rel. change %+.2e; fit c1 %+.3g c2 %.3g -> lowest possible %+.1e)' % (q['tag'], bs, q['g_sqrt_l'], y0, c1, c2, q['fit_minimum_dg_rel']), flush=True)


def robust(name='S1 paper F comb 1e-24'):
    """the small negative changes of fine(): are they stable under a finer quadrature?  Base and the two best fine layouts with n0 = 15 envelope nodes
    (11 in the record's settings), 16 w-nodes per window width (12) and a coarse w-grid of 140 (100)."""
    S = base_states(); st = S[name]['state']; kb = st['kw']['periodic_kb']; ell = st['rip'][0]['ell']; wc = st['rip'][0].get('w0', 0.0)
    fn = os.path.join(RES, 'er_overlay_grid.json'); out = json.load(open(fn)); o = out[name]; over = dict(n0=15, nper=16, coarse=140)
    b = ev(st, **over); o['robust'] = {'settings': over, 'base_g_sqrt_l': b['g_sqrt_l'], 'rows': []}; print('robust base: g sqrt(l) %.6f (record settings %.6f)' % (b['g_sqrt_l'], o['base']['g_sqrt_l']), flush=True)
    for q0 in sorted(o['fine'], key=lambda q: q['dg_rel'])[:2]:
        tag = q0['tag']; n = int(tag.split('n=')[1][0]); cname = 'trough' if 'trough' in tag else 'crest'; sign = 1.0 if 'sign +1' in tag else -1.0
        pat = pattern(n, 0.6, min(1.0, 2.0 / kb), math.pi / kb if cname == 'trough' else 0.0, kb, 0.3, sign); q = ev(st, rows_rip(pat, q0['beta'], kb, ell, wc), **over)
        o['robust']['rows'].append({'tag': tag, 'beta': q0['beta'], 'dg_rel_finer_nodes': q['g'] / b['g'] - 1, 'dg_rel_record_settings': q0['dg_rel']}); json.dump(out, open(fn, 'w'), indent=1, default=float)
        print('   %s: rel. change %+.3e (finer nodes), %+.3e (record settings)' % (tag, q['g'] / b['g'] - 1, q0['dg_rel']), flush=True)


def deep():
    """combs whose teeth are walls: period 2 pi/kb >> sigma, thin teeth (st), c -> 1; the cluster (n zeros) on the floor with density exp(-Lam_h) x floor.
    Fixed layouts (period 7 sigma, teeth 0.45 sigma wide, c = 0.999), three window widths, n = 0 (no cluster), 2, 4; sigma = 1e-12."""
    sig = 1e-12; s = math.sqrt(sig); fn = os.path.join(RES, 'er_overlay_deep.json'); out = json.load(open(fn)) if os.path.exists(fn) else {}
    def state(x, n):
        kb, lam, lM, eta, lc, st_, Lh, d, sc = x; c = 1 / (1 + math.exp(-lc)); mmax = max(1, int(math.ceil(math.sqrt(2 * math.log(1e6)) / (kb * st_))))
        rip = [dict(c=c * 2 * math.exp(-(m * kb * st_) ** 2 / 2), w0=0.0, ell=lam, kv=m * kb, ph=0.0) for m in range(1, mmax + 1)]
        stt = {'sigma': sig, 'bg': [(1.0, 0.0, lam * math.exp(lM))], 'rip': rip, 'Lv_sig': eta * lam / s, 'kw': {'periodic_kb': kb}, 'settings': dict(nv=min(16 * mmax, 16 * int(math.ceil(4.5 / kb)) + 32), n0=11, nper=12, coarse=100)}
        if n == 0: return stt, []
        per = 2 * math.pi / kb; floor = (1 - c) + c * per / (math.sqrt(2 * math.pi * (st_ ** 2 + 1))) * 2 * math.exp(-(per / 2) ** 2 / (2 * (st_ ** 2 + 1)))     # blurred density at the trough (two nearest teeth), relative to the mean
        pat = pattern(n, abs(d) + 0.05, abs(sc), math.pi / kb, kb, 0.05); xj, lw, mj = EP.product_atoms([z * abs(sc) for z in CL[n]], abs(d) + 0.05, 0.0); a = np.exp(lw - lw.max()); a /= a.sum()
        dens0 = float(np.sum(a * np.exp(-xj ** 2 / 2)) * per / math.sqrt(2 * math.pi))                                        # blurred cluster density at its centre per unit beta (unsigned)
        beta = math.exp(-Lh) * floor / dens0; bm, _ = beta_max(stt, pat, kb, lam, 0.0)
        return stt, rows_rip(pat, min(beta, 0.999 * bm), kb, lam, 0.0)
    def obj(x, n):
        kb, lam, lM, eta, lc, st_, Lh, d, sc = x
        if not (0.25 < kb < 2.5 and 0.3 < lam < 6 and 0.5 < lM < 13 and 0.02 < eta < 1 and -3 < lc < 9 and 0.03 < st_ < 1.5 and -6 < Lh < 12 and lam * math.exp(lM) * s < 2 and eta * lam / s > 30 / kb): return 1e9
        try:
            stt, rows = state(x, n); q = ev(stt, rows); return q['g'] if (np.isfinite(q['g']) and q['g'] > 0) else 1e9
        except Exception as e:
            return 1e9
    for lam in (2.0, 2.83, 4.0):
        for n in (0, 2, 4):
            key = 'lam=%g n=%d' % (lam, n)
            if key in out: continue
            x = np.array([0.9, lam, 6.0, 0.2, 7.0, 0.45, 0.0, 0.6, 1.0]); t0 = time.time(); stt, rows = state(x, n); q = ev(stt, rows)
            q.update({'x': x.tolist(), 'x_names': 'kb, lam, ln M, eta, logit c, st, Lam_h, d, zero scale', 'period_over_sigma': 2 * math.pi / x[0], 'g_sqrtB_share': None, 'n_rows_harmonics': len(rows)})
            out[key] = q; json.dump(out, open(fn, 'w'), indent=1, default=float)
            print('deep comb %s: g %.4f  g sqrt(l) %.3f  B %.3g  k_eff2 %.3f kAM2 %.3f case1 %d case2 %d case3op %d  %.0fs' % (key, q['g'], q['g_sqrt_l'], q['B'], q['k_eff2'], q['kAM2'], q['case1'], q['case2'], q['case3_op'], time.time() - t0), flush=True)


def polish(name='S3 paper F amp 1e-12', maxfev=45):
    """Nelder-Mead from a recorded state in the row variables (ln(beta/beta_max), d, zero scale, centre, ln(ellc/ell)); the recorded state itself is fixed"""
    S = base_states(); st = S[name]['state']; kb = st['kw']['periodic_kb']; ell = st['rip'][0]['ell']; fn = os.path.join(RES, 'er_overlay_polish.json'); log = []
    g0 = json.load(open(os.path.join(RES, 'er_overlay_grid.json')))[name]['base']['g']
    def obj(x, n=2):
        f, d, sc, ce, le = x
        if not (-14 < f < 0 and 0.05 < d < 3 and 0.1 < sc < 3 and -1 < ce < 5 and -2.5 < le <= 0): return 1e9
        pat = pattern(n, d, sc, ce, kb, 0.3); ellc = ell * math.exp(le); bm, _ = beta_max(st, pat, kb, ellc, 0.0); beta = math.exp(f) * min(bm, 10.0)
        q = ev(st, rows_rip(pat, beta, kb, ellc, 0.0)); log.append({'x': list(map(float, x)), 'g': q['g'], 'rel': q['g'] / g0 - 1}); json.dump({'g0': g0, 'evals': log}, open(fn, 'w'))
        print('polish %3d  rel. change %+.3e  x %s' % (len(log), q['g'] / g0 - 1, np.round(x, 3)), flush=True); return q['g']
    r = minimize(obj, np.array([-0.5, 0.6, 0.6, math.pi / kb, -0.3]), method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-3, 'fatol': 1e-9})
    json.dump({'state': name, 'g0': g0, 'evals': log, 'best_rel_change': float(r.fun / g0 - 1), 'x': r.x.tolist(), 'x_names': 'ln(beta/beta_max), d, zero scale, centre, ln(ellc/ell)'}, open(fn, 'w'), indent=1)


if __name__ == '__main__':
    for p in sys.argv[1:]: globals()[p]()

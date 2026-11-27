"""Stage ES section 3: the second computation of the gap on comb-type states.
er_def.gap_def now also returns g_ibp = (2A + E[d_p Delta_z])/(sigma (A + B)) (integrated by parts analytically, term by term, own closed forms).
 step 1  family V (shallow, sigma = 1e-2 ... 1e-12): g_ibp against paper F's engine.
 step 2  paper F's comb optimum at sigma = 1e-6 (g sqrt(l) = 2.008), the engine's node scheme (envelope nodes x one period x w-nodes).
 step 3  paper F's comb at sigma = 1e-24 (1.2553), base and base + rows (the two layouts of stage ER that lowered g by 2.7e-5 and 1.7e-5).
usage: python es_ibp.py 1|2|3"""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import ed_engine as G, ee_engine as EE, er_def, er_overlay as O, er_engine as E
from u_cgm import trap_weights

RES = os.path.join(os.path.dirname(HERE), 'results')


def nodes(st, rip, se):
    sig = st['sigma']; kb = st['kw']['periodic_kb']; bg = [tuple(b) for b in st['bg']]; nv = se['nv']
    T, Tb = G.terms(sig, bg, rip, st['Lv_sig']); wn = G.w_grid(sig, bg, rip, se['nper'], se['coarse'])
    Lo = math.sqrt((st['Lv_sig'] * sig) ** 2 + sig ** 2); per = 2 * math.pi * sig / kb; v0s = np.linspace(-6.5 * Lo, 6.5 * Lo, se['n0']); w0 = trap_weights(v0s)
    vn = np.concatenate([v0 + (np.arange(nv) + 0.5) * per / nv - per / 2 for v0 in v0s]); wv = np.concatenate([cw * np.full(nv, 1.0 / nv) for cw in w0])
    return T, vn, wn, wv, trap_weights(wn)


def defg(st, extra=(), slices=False, **over):
    se = dict(st['settings']); se.update(over); T, vn, wn, wv, ww = nodes(st, list(st['rip']) + list(extra), se)
    d = er_def.gap_def(T, st['sigma'], vn, wn, wv=wv, ww=ww, slices=slices); d['wn'] = wn; return d


def step1():
    rows = []
    for sig in (1e-2, 1e-6, 1e-12):
        for kw in (dict(w0=3.0, ellc=1.0), dict(w0=40.0, ellc=1.5, R=3.5, zeros=(-0.3, 0.3), Lam_h=-3.0), dict(w0=6, ellc=1.2, Sv=1.0, shear=0.3)):
            T, Tb, vn, wn = E.valley(sig, **kw); q = E.evF(sig, T, vn, wn, Tb); d = er_def.gap_def(T, sig, vn, wn)
            rows.append({'sigma': sig, 'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}, 'engine': q['g'], 'g_ibp': d['g_ibp'], 'g_br': d['g_br'], 'rel_ibp': abs(d['g_ibp'] / q['g'] - 1), 'rel_br': abs(d['g_br'] / q['g'] - 1)})
            print('1  sigma %g: engine %.10f  g_ibp %.10f (rel %.1e)  g_br rel %.1e' % (sig, q['g'], d['g_ibp'], rows[-1]['rel_ibp'], rows[-1]['rel_br']), flush=True)
    return rows


def step2():
    st = json.load(open(os.path.join(RES, 'er_base_state_1e-06.json'))); st['settings'] = dict(nv=192, n0=11, nper=12, coarse=100); t0 = time.time()
    q = O.ev(st); d = defg(st); r = {'engine_g': q['g'], 'engine_g_sqrt_l': q['g_sqrt_l'], 'g_ibp': d['g_ibp'], 'g_br_direct_sum': d['g_br'], 'rel': d['g_ibp'] / q['g'] - 1, 'A_rel': d['A'] / q['A'] - 1, 'B_rel': d['B'] / q['B'] - 1,
                                     'theta_rel': d['theta'] / q['theta'] - 1, 'keff2_rel': d['k_eff2'] / q['k_eff2'] - 1}
    print('2  comb 1e-6: engine g %.10f (g sqrt(l) %.5f), g_ibp %.10f (rel %.1e); direct sum %.4f;  A, B, theta, k_eff2 rel %.1e %.1e %.1e %.1e  %.0fs' % (
        q['g'], q['g_sqrt_l'], d['g_ibp'], r['rel'], d['g_br'], r['A_rel'], r['B_rel'], r['theta_rel'], r['keff2_rel'], time.time() - t0), flush=True)
    return r


def step3():
    S = O.base_states(); st = S['S1 paper F comb 1e-24']['state']; kb = st['kw']['periodic_kb']; ell = st['rip'][0]['ell']; og = json.load(open(os.path.join(RES, 'er_overlay_grid.json')))['S1 paper F comb 1e-24']
    out = {'rows': []}; t0 = time.time(); d0 = defg(st); e0 = og['base']['g']
    out['base'] = {'engine_g': e0, 'g_ibp': d0['g_ibp'], 'rel': d0['g_ibp'] / e0 - 1, 'A': d0['A'], 'B': d0['B'], 'theta': d0['theta'], 'engine_A': og['base']['A'], 'engine_B': og['base']['B'], 'engine_theta': og['base']['theta']}
    print('3  comb 1e-24 base: engine g %.12f, g_ibp %.12f (rel %.2e)  %.0fs' % (e0, d0['g_ibp'], d0['g_ibp'] / e0 - 1, time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(RES, 'es_ibp_3.json'), 'w'), indent=1, default=float)
    for q0 in sorted(og['fine'], key=lambda q: q['dg_rel'])[:2]:
        tag = q0['tag']; n = int(tag.split('n=')[1][0]); cname = 'trough' if 'trough' in tag else 'crest'; sign = 1.0 if 'sign +1' in tag else -1.0
        pat = O.pattern(n, 0.6, min(1.0, 2.0 / kb), math.pi / kb if cname == 'trough' else 0.0, kb, 0.3, sign); d = defg(st, O.rows_rip(pat, q0['beta'], kb, ell, 0.0))
        r = {'tag': tag, 'beta': q0['beta'], 'engine_rel_change': q0['dg_rel'], 'definition_rel_change': d['g_ibp'] / d0['g_ibp'] - 1, 'g_ibp': d['g_ibp'], 'engine_g': q0['g']}; out['rows'].append(r)
        print('3  %s: rel. change engine %+.4e, second code %+.4e  %.0fs' % (tag, r['engine_rel_change'], r['definition_rel_change'], time.time() - t0), flush=True)
        json.dump(out, open(os.path.join(RES, 'es_ibp_3.json'), 'w'), indent=1, default=float)
    return out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        o = globals()['step' + p](); json.dump(o, open(os.path.join(RES, 'es_ibp_%s.json' % p), 'w'), indent=1, default=float)

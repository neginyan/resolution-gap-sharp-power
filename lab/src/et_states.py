"""Stage ET: the states on which every step is measured (definition code er_def; paper F's engine where it is cheap, as a cross-check of g).
usage: python et_states.py <group> ...   groups: V (ES's 12 two-dimensional states and more of family V), W (several wells), Q (lifted enemies of
stages EQ/ER), R (paper F's and EC's recorded combs), E (every periodic recorded state of stage EE with a state description)."""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import er_engine as E, er_def, er_overlay as O, es_ibp as I, et_core as C
from er_tolls2d import rotate

RES = os.path.join(os.path.dirname(HERE), 'results'); KREPO = os.environ.get('K_REPO', '../resolution-gap-every-state')


def save(group, rows):
    json.dump(rows, open(os.path.join(RES, 'et_states_%s.json' % group), 'w'), indent=1, default=float)


def run_V():
    rows = []
    V = {'V walls only w0=2': dict(R=3.0, zeros=(), w0=2.0), 'V valley n=2 w0=2': dict(R=3.0, Lam_h=-2.0, w0=2.0, ellc=1.0, zeros=(-0.35, 0.35)),
         'V deep hidden n=2 R=5 w0=30': dict(R=5.0, Lam_h=2.0, w0=30.0, ellc=1.0, zeros=(-0.2, 0.2), d=0.5),
         'V smooth walls Sv=2': dict(R=15.0, Sv=2.0, Lam_h=-2.0, w0=5.66, ellc=2.83, zeros=(-0.35, 0.35), dv=0.15), "V shear t'=1": dict(R=3.0, Lam_h=-2.0, w0=2.83, ellc=2.0, shear=1.0, zeros=(-0.35, 0.35)),
         'V valley + background over it': dict(R=3.0, Lam_h=-2.0, w0=2.0, ellc=1.0, zeros=(-0.35, 0.35), bg=dict(beta=0.9, vb=0.0, Lv=12.0, Lw=40.0)),
         'V valley n=4 w0=2.83': dict(R=3.0, Lam_h=-2.0, w0=2.83, ellc=1.4, zeros=(-0.9, -0.25, 0.25, 0.9)), 'V one wall only': dict(R=0.0001, zeros=(), w0=1.5)}
    for sig in (1e-6, 1e-12):
        for name, kw in V.items():
            T, Tb, vn, wn = E.valley(sig, **kw); d = er_def.gap_def(T, sig, vn, wn); q = E.evF(sig, T, vn, wn, Tb)
            r = C.measure(name + ' sigma=%g' % sig, sig, d, q['g']); rows.append(r); print(C.line(r), flush=True); save('V', rows)
    for deg in (15.0, 30.0, 45.0):
        s_ = 0.02; T, Tb, vn, wn = E.valley(s_, R=3.0, Lam_h=-2.0, w0=2.83, ellc=2.0, zeros=(-0.35, 0.35)); al = math.radians(deg); T = rotate(T, -al)
        ext = 7 * 2.83 * math.sqrt(s_) + 12 * s_; vn = np.arange(-ext * abs(math.sin(al)) - 12 * s_, ext * abs(math.sin(al)) + 12 * s_ + 1e-12, 0.15 * s_); wn = np.arange(-ext, ext + 1e-12, 0.15 * s_)
        r = C.measure('V valley rotated %g deg (sigma 0.02)' % deg, s_, er_def.gap_def(T, s_, vn, wn)); rows.append(r); print(C.line(r), flush=True); save('V', rows)
    return rows


def shift(T, dv, dw, lw=0.0):
    return [(lc + lw, m + np.array([dv, dw]), S, k) for lc, m, S, k in T]


def run_W():
    """several wells: valleys (v-information) and plain blobs placed at z = 0, +-pi (p = 0), inside (H2)"""
    rows = []; zpi = math.pi / math.sqrt(2)
    for sig in (1e-3, 1e-6):
        s = math.sqrt(sig)
        Tv, _, vn0, wn0 = E.valley(sig, R=3.0, Lam_h=-2.0, w0=2.0, ellc=1.0, zeros=(-0.35, 0.35)); Tb_ = [(0.0, np.zeros(2), np.diag([(4 * sig) ** 2, 4.0 * sig]), np.zeros(2))]
        blob_n = (np.arange(-30, 30.01, 0.1) * sig, np.arange(-10, 10.01, 0.1) * s)
        cases = {'W valley at z=pi, blob at z=0 (cos < 0 where B lives)': [(Tv, zpi, 0.5), (Tb_, 0.0, 0.5)],
                 'W valleys at z=0 and z=pi': [(Tv, 0.0, 0.5), (Tv, zpi, 0.5)],
                 'W valleys at z=-pi, 0, pi': [(Tv, -zpi, 1 / 3), (Tv, 0.0, 1 / 3), (Tv, zpi, 1 / 3)],
                 'W valley at z=0 (0.9) + valley at z=pi (0.1)': [(Tv, 0.0, 0.9), (Tv, zpi, 0.1)],
                 'W valley at z=pi/2, blob at z=-pi/2': [(Tv, zpi / 2, 0.5), (Tb_, -zpi / 2, 0.5)]}
        for name, parts in cases.items():
            T = []; vns = []; wns = []
            for Tp, c_, wgt in parts:
                T += shift(Tp, c_, c_, math.log(wgt)); vg, wg = (vn0, wn0) if Tp is Tv else blob_n; vns.append(vg + c_); wns.append(wg + c_)
            vn = np.unique(np.concatenate(vns)); wn = np.unique(np.concatenate(wns)); d = er_def.gap_def(T, sig, vn, wn)
            r = C.measure(name + ' sigma=%g' % sig, sig, d); r['Var_Xz_ok'] = True; rows.append(r); print(C.line(r), flush=True); save('W', rows)
    return rows


def run_Q():
    import er_check1 as Q1
    rows = []
    for R, zeros, dd, Lh, W2p, q in ((2.5, [0.0], 1.0, -2.0, 144.0, 1.0), (2.5, [0.0], 1.0, -2.0, 1600.0, 2.5), (3.0, [-0.3, 0.3], 1.0, -3.0, 1600.0, 1.0), (3.0, [-0.3, 0.3], 1.0, -3.0, 1600.0, 10.0)):
        sig = 4 * q / W2p; T, vn, wn = Q1.eq_terms(R, zeros, dd, Lh, W2p, sig); d = er_def.gap_def(T, sig, vn, wn); qF = E.evF(sig, T, vn, wn)
        r = C.measure('Q lifted EQ enemy R=%g n=%d W2p=%g q=%g' % (R, len(zeros), W2p, q), sig, d, qF['g']); rows.append(r); print(C.line(r), flush=True); save('Q', rows)
    return rows


def run_R():
    rows = []; S = O.base_states()
    st = json.load(open(os.path.join(RES, 'er_base_state_1e-06.json'))); st['settings'] = dict(nv=192, n0=11, nper=12, coarse=100)
    r = C.measure('R paper F comb 1e-6', 1e-6, I.defg(st)); rows.append(r); print(C.line(r), flush=True); save('R', rows)
    for key in ('S3 paper F amp 1e-12', 'S4 EC packet 1e-24 (breaks Conjecture 18)', 'S1 paper F comb 1e-24'):
        s_ = S[key]['state']; r = C.measure('R ' + key, s_['sigma'], I.defg(s_)); rows.append(r); print(C.line(r), flush=True); save('R', rows)
    return rows


def run_E():
    rows = []; seen = set()
    import glob
    for f in sorted(glob.glob(os.path.join(KREPO, 'results_EE', 'ee_fc_*.json'))):
        for rec in json.load(open(f))['rows']:
            st = rec.get('state')
            if not st or not st.get('kw', {}).get('periodic_kb') or 'settings' not in st: continue
            key = json.dumps(st, sort_keys=True)
            if key in seen or st['settings']['nv'] > 200: continue
            seen.add(key)
            try:
                t0 = time.time(); r = C.measure('E ' + os.path.basename(f)[6:-5] + ': ' + rec.get('label', ''), st['sigma'], I.defg(st)); r['g_record'] = rec['g']; r['case3_op'] = rec.get('case3_op'); r['seconds'] = time.time() - t0
            except Exception as e:
                print('skip', rec.get('label'), e); continue
            rows.append(r); print(C.line(r), flush=True); save('E', rows)
    return rows



def run_O():
    """states inside O (M < 112 sigma^2): wide Gaussian backgrounds (w-width ~0.1..1 raw, v-width ~0.1 raw) with a weak v-comb (periodic cell),
    sigma = 1e-6 and 1e-12.  Units of paper F's engine: w in sqrt(sigma), v-envelope in sigma."""
    rows = []
    for sig in (1e-6, 1e-12):
        s = math.sqrt(sig)
        for Lw_raw in (0.15, 0.5):
            for Lv_raw in (0.05, 0.3):
                for c in (0.0, 1e-4, 1e-3, 1e-2, 0.3):
                    for kb in (1.0, 2.0):
                        st = {'sigma': sig, 'bg': [[1.0, 0.0, Lw_raw / s]], 'rip': ([dict(c=c, ell=Lw_raw / s, kv=kb, w0=0.0, ph=0.0)] if c > 0 else [dict(c=1e-300, ell=Lw_raw / s, kv=kb, w0=0.0, ph=0.0)]),
                              'Lv_sig': Lv_raw / sig, 'kw': {'periodic_kb': kb}, 'settings': dict(nv=16, n0=81, nper=12, coarse=100)}
                        try:
                            r = C.measure('O Gaussian Lw=%g Lv=%g + comb c=%g k=%g, sigma=%g' % (Lw_raw, Lv_raw, c, kb, sig), sig, I.defg(st))
                        except Exception as e:
                            print('skip', e); continue
                        r['M_over_sigma2'] = r['M'] / sig ** 2; rows.append(r); print(C.line(r), 'M/s2 %.1f' % r['M_over_sigma2'], flush=True); save('O', rows)
    return rows


if __name__ == '__main__':
    for g in sys.argv[1:]: globals()['run_' + g]()

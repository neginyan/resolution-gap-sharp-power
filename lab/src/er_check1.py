"""Stage ER §1: which is the minimum over sigma of the lifted states' gap, sqrt((1+r)/(rB)) or sqrt((1+r)/(rB))/B?
The true gap (definition, er_def; paper F's engine at the minimum) of stage EQ's validation states (B = 0.41, 0.47) is scanned over sigma."""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import logsumexp
import er_engine as E, er_def, ep_core as EP, eq_core as Q


def eq_terms(R, zeros, d, Lh, W2p, sig, dv=0.05, dw=0.12):
    cp = Q.clparams(R, zeros, d, Lh, 0.0); xj, lw, m = EP.product_atoms(zeros, d, 0.0)
    xs = np.concatenate([[-R, R], xj]); lws = np.concatenate([[math.log(.5)] * 2, cp['lkap'] + lw]); ms = np.concatenate([[0.0, 0.0], m]); ws = np.exp(lws - logsumexp(lws))
    W2 = W2p - 1; Sw = np.diag([0.0, sig ** 2 * W2]); T = []
    for x, w, m_ in zip(xs, ws, ms): T.append((math.log(w), np.array([sig * x, 0.0]), Sw, np.zeros(2)))
    for x, w, m_ in zip(xs, ws, ms):
        if m_ == 0: continue
        lc = math.log(abs(w * m_) / 2) + (1j * math.pi if m_ < 0 else 0.0)
        for sg in (1, -1): T.append((lc, np.array([sig * x, 0.0]), Sw, np.array([0.0, sg / sig])))
    Wp = math.sqrt(W2p); vn = sig * np.arange(xs.min() - 8, xs.max() + 8 + 1e-9, dv); wn = sig * np.arange(-7 * Wp, 7 * Wp + 1e-9, dw)
    return T, vn, wn


def main():
    out = []; t0 = time.time()
    for R, zeros, d, Lh, W2p in ((2.5, [0.0], 1.0, -2.0, 144.0), (2.5, [0.0], 1.0, -2.0, 1600.0), (3.0, [-0.3, 0.3], 1.0, -3.0, 1600.0)):
        rows = []
        for q in np.exp(np.linspace(math.log(0.4), math.log(12), 15)):
            sig = 4 * q / W2p; T, vn, wn = eq_terms(R, zeros, d, Lh, W2p, sig); o = er_def.gap_def(T, sig, vn, wn); rows.append((q, sig, o['g_br'], o['g_lit'], o['A'], o['B']))
        rows = np.array(rows); i = int(np.argmin(rows[:, 2])); q, sig, g, gl, A, B = rows[i]
        o0 = Q.lift(R, zeros, d, Lh, r=1.0, kappa0=(W2p - 1) / W2p, s_star=False); a1 = math.exp(-o0['L1']); r = (1 / W2p) / (a1 * o0['A_rip_over_a'])
        T, vn, wn = eq_terms(R, zeros, d, Lh, W2p, sig); gF = E.evF(sig, T, vn, wn)['g']
        f1 = math.sqrt((1 + r) / (r * B)); rec = {'R': R, 'zeros': zeros, 'Lam_h': Lh, 'W2prime': W2p, 'r': r, 'B': B, 'min_sigma_g_definition': g, 'g_literal_there': gl, 'g_paperF_engine_there': gF,
                                                'q_at_min': q, 'formula_sqrt((1+r)/(rB))': f1, 'formula_with_extra_/B': f1 / B, 'ratio_true_over_first': g / f1, 'ratio_true_over_second': g / (f1 / B),
                                                'scan': rows[:, :3].tolist()}
        out.append(rec); print({k: v for k, v in rec.items() if k != 'scan'}, '%.0fs' % (time.time() - t0), flush=True)
    json.dump({'rows': out}, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'er_check1.json'), 'w'), indent=1)


if __name__ == '__main__': main()

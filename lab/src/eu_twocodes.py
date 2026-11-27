"""Stage EU: the independent point-mass evaluator (eu_brute2d) against stage ET's er_def on the same states and the same grid."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.special import logsumexp
import eu_brute2d as B, er_def

RES = os.path.join(os.path.dirname(HERE), 'results')


def main():
    rng = np.random.default_rng(1127); rows = []; worst = 0.0
    for name, X, lw, sig in B.states(rng)[::3]:
        q = B.evaluate(X, lw, sig); lw0 = np.asarray(lw) - logsumexp(lw)
        T = [(float(l), np.array(x, float), np.zeros((2, 2)), np.zeros(2)) for l, x in zip(lw0, X)]
        lo = np.min(X, 0) - 9 * sig; hi = np.max(X, 0) + 9 * sig; dy = sig / 10; vn = np.arange(lo[0], hi[0] + dy, dy); wn = np.arange(lo[1], hi[1] + dy, dy)
        d = er_def.gap_def(T, sig, vn, wn); e = d['ET']
        pairs = {'A': (q['A'], d['A']), 'B': (q['B'], d['B']), 'g': (q['g'], d['g_ibp']), 'cos_p2': (q['cos_p2'], e['cos_p2']), 'sin_D_w': (q['sin_D_w'], e['sin_D_w']), 'sin2_D2': (q['sin2_D2'], e['sin2_D2']),
                 'S_p': (q['S_p'], e['S_p']), 'A0w': (q['A0w'], e['A0w']), 'N0': (q['N0'], e['N0']), 'Nphi': (q['Nphi'], e['Nm']), 'Wzz2': (q['Wzz2'], e['Wzz2']), 'v2z2': (q['v2z2'], e['v2z2'])}
        rel = {k: abs(a - b) / max(abs(a), abs(b), 1e-12 * (q['A'] + q['B'])) for k, (a, b) in pairs.items()}; m = max(rel.values()); worst = max(worst, m)      # floor: quantities that cancel to ~0
        rows.append({'state': name, 'sigma': sig, 'rel': rel}); print('%-44s s=%.2f  max rel. difference %.1e  (%s)' % (name[:44], sig, m, max(rel, key=rel.get)), flush=True)
    print('worst %.2e over %d states' % (worst, len(rows)))
    json.dump({'rows': rows, 'worst': worst}, open(os.path.join(RES, 'eu_twocodes.json'), 'w'), indent=1, default=float)


if __name__ == '__main__': main()

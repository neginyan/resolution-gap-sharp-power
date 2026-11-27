"""Stage ET section 4: numerical support for [LNW] (log-convexity of t -> J(mu * phi_t) in one dimension) on the kind of measures our slices are:
random finite atomic measures (2..10 atoms, spread 0.1..20), random Gaussian mixtures, periodic lattices with random cells, and the 1-D enemies of
stage ES.  Second differences of ln J on a geometric t-grid from 0.05 to 4 (relative to the atoms' scale), and the consequence used in (b_T):
  -J'(1)/J(1) <= ln(J(tau)/J(1))/(1 - tau) <= ln(1/(tau J(1)))/(1 - tau)       (mass 1, t = 1)."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import es_core as C, es_toll as T

RES = os.path.join(os.path.dirname(HERE), 'results')


def test(st, ppu=40):
    ts = np.exp(np.linspace(math.log(0.05), math.log(4.0), 41)); Js = np.array([C.quant(st, float(t), ppu)['B'] for t in ts])
    keep = Js > 1e-16                                     # below this the grid quadrature of J is at its rounding floor (flat periodic cells)
    ts = ts[keep]; lj = np.log(Js[keep])
    if len(ts) < 5: return float('nan'), float('nan'), float('nan'), float('nan')
    h = np.diff(np.log(ts))[0]; d2 = (lj[2:] - 2 * lj[1:-1] + lj[:-2]) / h ** 2           # second derivative in ln t ...
    dl = (lj[2:] - lj[:-2]) / (2 * h); d2t = (d2 - dl) / ts[1:-1] ** 2                    # ... converted to d^2/dt^2 ln J
    q = C.quant(st, 1.0, ppu); J1 = q['B']; slope = q['S2'] / J1
    if J1 < 1e-16: return d2_ok(d2t, ts), float('nan'), float('nan'), float('nan')
    best = min(math.log(C.quant(st, tau, ppu)['B'] / J1) / (1 - tau) for tau in (0.1, 0.25, 0.5, 0.75, 0.9))
    return float(np.min(d2t * ts[1:-1] ** 2)), slope, best, math.log(1 / (0.5 * J1)) / 0.5


def d2_ok(d2t, ts):
    return float(np.min(d2t * ts[1:-1] ** 2))


def main():
    rng = np.random.default_rng(2026); rows = []; worst = 1e9
    for i in range(240):
        kind = i % 3; n = int(rng.integers(2, 11)); spread = float(np.exp(rng.uniform(math.log(0.1), math.log(20))))
        x = np.sort(rng.uniform(-spread, spread, n)); lw = rng.uniform(-6, 0, n)
        if kind == 0: st = C.state(x, lw, np.ones(n))
        elif kind == 1: st = C.state(x, lw, np.ones(n), rng.uniform(0.05, 2.0, n))
        else:
            P = float(rng.uniform(0.3, 6)); st = C.state(np.sort(rng.uniform(0, P, n)), lw, np.ones(n), P=P)
        d2, slope, chord, crude = test(st)
        if not math.isfinite(d2): continue
        rows.append({'kind': ['atoms', 'gaussian mixture', 'periodic'][kind], 'n': n, 'min_scaled_second_derivative_lnJ': d2, 'slope_-dlnJ': slope, 'best_chord': chord, 'crude_tau_half': crude})
        worst = min(worst, d2)
    for name, st in T.enemies():
        d2, slope, chord, crude = test(st, 40)
        if not math.isfinite(d2): continue
        rows.append({'kind': 'ES enemy: ' + name, 'min_scaled_second_derivative_lnJ': d2, 'slope_-dlnJ': slope, 'best_chord': chord, 'crude_tau_half': crude})
    ok = [r for r in rows if r['min_scaled_second_derivative_lnJ'] > -1e-6]
    worst_rows = sorted(rows, key=lambda r: r['min_scaled_second_derivative_lnJ'])[:3]; print(worst_rows)
    print('%d measures: min of t^2 (ln J)\'\' = %.3e  (#below -1e-6: %d);  slope <= chord on all: %s' % (len(rows), min(r['min_scaled_second_derivative_lnJ'] for r in rows), len(rows) - len(ok),
          all(r['slope_-dlnJ'] <= r['best_chord'] * (1 + 1e-6) for r in rows if math.isfinite(r['slope_-dlnJ']))))
    json.dump(rows, open(os.path.join(RES, 'et_lnw.json'), 'w'), indent=1, default=float)


if __name__ == '__main__': main()

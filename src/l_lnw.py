"""Paper L, Appendix B (from lab stage EU): an independent check of the [LNW] argument (Ledoux-Nair-Wang, Theorem 1) in the short form, on Gaussian mixtures in one dimension.
f_t = sum_j w_j N(mu_j, S_j^2 + t) with exact derivatives (Hermite polynomials, responsibilities in the log domain); v_k = d^k ln f_t/dx^k from the
moment-cumulant formulas.  Checked:
  integration by parts (LNW Lemma 1, <phi v_k + phi v_1 v_{k-1} + phi' v_{k-1}> = 0):
    P1 (phi = v_1, k = 3)  <v_1 v_3 + v_1^2 v_2 + v_2^2> = 0          P2 (phi = v_1^2, k = 2)  <v_1^4 + 3 v_1^2 v_2> = 0
    P3 (phi = v_1^3, k = 3) <v_1^3 v_3 + v_1^4 v_2 + 3 v_1^2 v_2^2> = 0   P4 (phi = v_1^4, k = 2)  <v_1^6 + 5 v_1^4 v_2> = 0
    P5 (phi = v_2, k = 4)  <v_2 v_4 + v_1 v_2 v_3 + v_3^2> = 0          P6 (phi = v_2^2, k = 2)  <v_2^3 + v_1^2 v_2^2 + 2 v_1 v_2 v_3> = 0
  I' = -<v_2^2>, I'' = <v_3^2 + 2 v_1^2 v_2^2 + 4 v_1 v_2 v_3> (central differences in t);  W = v_3 + 2 v_1 v_2 + v_1^3/3:
    <v_2^2> = -<v_1 W>,  <W^2> = I'' - <v_1^6>/45,  I I'' - I'^2 >= I <v_1^6>/45.
  slice identities: 4 int (sqrt f)''^2 = <v_2^2> - <v_1^4>/12;  int f'' ^2/f = <v_2^2> + <v_1^4>/3 <= -I' + I/t  (v_2 >= -1/t).
  power: the same check with 1/30 instead of 1/45 must fail."""
import os, sys, json, math
import numpy as np
from scipy.special import logsumexp

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lab', 'results')


def fields(mu, S, lw, t, n=40001):
    var = S * S + t; sd = np.sqrt(var); lo = (mu - 12 * sd).min(); hi = (mu + 12 * sd).max(); x = np.linspace(lo, hi, n); dx = x[1] - x[0]
    u = (x[:, None] - mu[None, :]) / sd[None, :]; la = lw[None, :] - 0.5 * u * u - np.log(sd)[None, :] - 0.5 * math.log(2 * math.pi)
    lf = logsumexp(la, axis=1); r = np.exp(la - lf[:, None]); He = [np.ones_like(u), u, u * u - 1, u ** 3 - 3 * u, u ** 4 - 6 * u * u + 3]
    F = [None] + [np.sum(r * (-1) ** k * He[k] / sd[None, :] ** k, 1) for k in range(1, 5)]          # f^(k)/f
    v1 = F[1]; v2 = F[2] - F[1] ** 2; v3 = F[3] - 3 * F[1] * F[2] + 2 * F[1] ** 3
    v4 = F[4] - 4 * F[1] * F[3] - 3 * F[2] ** 2 + 12 * F[1] ** 2 * F[2] - 6 * F[1] ** 4
    p = np.exp(lf) * dx; return p, v1, v2, v3, v4, F


def check(mu, S, lw, t=1.0, dt=1e-3):
    p, v1, v2, v3, v4, F = fields(mu, S, lw, t); E = lambda g: float(np.sum(p * g))
    I = E(v1 ** 2); sc = lambda *g: max(abs(E(x)) for x in g) + 1e-300
    P = {'P1': (v1 * v3 + v1 ** 2 * v2 + v2 ** 2, (v1 * v3, v2 ** 2)), 'P2': (v1 ** 4 + 3 * v1 ** 2 * v2, (v1 ** 4,)), 'P3': (v1 ** 3 * v3 + v1 ** 4 * v2 + 3 * v1 ** 2 * v2 ** 2, (v1 ** 3 * v3, v1 ** 2 * v2 ** 2)),
         'P4': (v1 ** 6 + 5 * v1 ** 4 * v2, (v1 ** 6,)), 'P5': (v2 * v4 + v1 * v2 * v3 + v3 ** 2, (v3 ** 2,)), 'P6': (v2 ** 3 + v1 ** 2 * v2 ** 2 + 2 * v1 * v2 * v3, (v1 ** 2 * v2 ** 2,))}
    deg = {'P1': 4, 'P2': 4, 'P3': 6, 'P4': 6, 'P5': 6, 'P6': 6}                 # homogeneity (in units of 1/length)
    out = {k: abs(E(a)) / (E(np.abs(a)) + I ** (deg[k] / 2)) for k, (a, b) in P.items()}     # relative to the size of the integrand and to I^(deg/2)
    def Iat(tt):
        q = fields(mu, S, lw, tt); return float(np.sum(q[0] * q[1] ** 2))
    Ip = [Iat(t + h) for h in (-2 * dt, -dt, dt, 2 * dt)]
    d1 = (Ip[0] - 8 * Ip[1] + 8 * Ip[2] - Ip[3]) / (12 * dt); d2 = (-Ip[0] + 16 * Ip[1] - 30 * I + 16 * Ip[2] - Ip[3]) / (12 * dt * dt)
    I2 = E(v3 ** 2 + 2 * v1 ** 2 * v2 ** 2 + 4 * v1 * v2 * v3); W = v3 + 2 * v1 * v2 + v1 ** 3 / 3
    out.update({'I': I, 'rel_Iprime': abs(d1 / -E(v2 ** 2) - 1), 'rel_Isecond': abs(d2 / I2 - 1), 'rel_v2sq_eq_minus_v1W': abs(E(v2 ** 2) / -E(v1 * W) - 1),
                'rel_W2': abs(E(W ** 2) - (I2 - E(v1 ** 6) / 45)) / (E(v1 ** 6) / 45 + 1e-300), 'W2_wrong_30_rel': abs(E(W ** 2) - (I2 - E(v1 ** 6) / 30)) / (E(v1 ** 6) / 45 + 1e-300),
                'loggap': I * I2 - E(v2 ** 2) ** 2, 'loggap_lower': I * E(v1 ** 6) / 45, 'logconvex_ok': I * I2 - E(v2 ** 2) ** 2 >= I * E(v1 ** 6) / 45 * (1 - 1e-6),
                'slice_sqrt': abs(E(v2 ** 2 + v1 ** 2 * v2 + v1 ** 4 / 4) / (E(v2 ** 2) - E(v1 ** 4) / 12) - 1), 'slice_W': E((F[2]) ** 2) / (E(v2 ** 2) + I / t), 'v2_min_times_t': float(v2.min() * t)})
    return out


def main():
    rng = np.random.default_rng(45); rows = []
    for i in range(120):
        n = int(rng.integers(1, 8)); mu = rng.uniform(-1, 1, n) * float(np.exp(rng.uniform(-1, 2.3))); S = rng.uniform(0, 1.5, n) * (rng.random(n) < 0.6); lw = rng.uniform(-4, 0, n)
        t = float(np.exp(rng.uniform(math.log(0.05), math.log(3)))); r = check(mu, S, lw, t); r.update({'n': n, 't': t}); rows.append(r)
    keys = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'rel_Iprime', 'rel_Isecond', 'rel_v2sq_eq_minus_v1W', 'rel_W2', 'slice_sqrt']
    summ = {k: max(r[k] for r in rows) for k in keys}; summ['min_W2_wrong_30_rel'] = min(r['W2_wrong_30_rel'] for r in rows)
    summ['all_logconvex'] = all(r['logconvex_ok'] for r in rows); summ['max_slice_W_ratio'] = max(r['slice_W'] for r in rows); summ['min_v2_t'] = min(r['v2_min_times_t'] for r in rows); summ['n'] = len(rows)
    for k, v in summ.items(): print('%-28s %s' % (k, v))
    json.dump({'summary': summ, 'rows': rows}, open(os.path.join(RES, 'eu_lnw.json'), 'w'), indent=1, default=float)


if __name__ == '__main__': main()

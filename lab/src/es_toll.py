"""Stage ES section 1.
 A  (T): D1 <= a L + C_T B_P is FALSE for every C_T: alternating lattices finer than the noise (p flat to exp(-(2 pi/h)^2), excess a ln 2), and a
    smooth version (mu ~ 1 + cos Kx, m = sign cos(Kx/2)).  B_P from the grid when it is above the rounding floor, else from its Fourier series.
 B  the toll inequality  D1/a <= L + ln a0 + int_0^1 t E_t[s' h'^2]/a_t dt  on the enemies: both sides, the slack, B_P, the valley functional.
 FD the heat-flow identities (i) da/dt = -D1, (ii) dD1/dt = -E[h''^2] + 2 E[s' h'^2] = -E[(Lh)^2] + E[s' h'^2] by central differences, with
    deliberately wrong versions (power check P2)."""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import es_core as C, ep_core as EP

RES = os.path.join(os.path.dirname(HERE), 'results')
LIM = {r['n']: r for r in json.load(open(os.path.join(RES, 'ep_limit.json')))['rows']}
roots = lambda n: np.array(LIM[n]['D_roots']) if n > 1 else np.array([0.0])


def BP_fourier(period, muhat):
    """B_P of a periodic measure with flat-to-leading-order p: sum_j 2 k_j^2 |muhat_j|^2 exp(-k_j^2), k_j = 2 pi j/period (j >= 1)"""
    return sum(2 * (2 * math.pi * j / period) ** 2 * abs(muhat(j)) ** 2 * math.exp(-(2 * math.pi * j / period) ** 2) for j in range(1, 6))


def part_A():
    rows = []
    for h in (3.0, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3):
        q = C.quant(C.lattice(h), 1.0, ppu=300); Bf = BP_fourier(h, lambda j: 1.0); B = q['B'] if q['B'] > 1e-18 else Bf
        r = {'family': 'alternating lattice', 'spacing': h, 'L': q['L'], 'excess_D_over_a_minus_L': q['D'] / q['a'] - q['L'], 'a': q['a'], 'B_P_grid': q['B'], 'B_P_fourier': Bf, 'B_P': B,
             'toll_ratio_(D1-aL)/B_P': q['a'] * (q['D'] / q['a'] - q['L']) / B}
        rows.append(r); print('A  alternating lattice h = %.1f: L %.3f  D1/a - L = %+.6f  B_P %.3e (grid %.3e, Fourier %.3e)  (D1 - aL)/B_P = %.3e' % (h, r['L'], r['excess_D_over_a_minus_L'], B, q['B'], Bf, r['toll_ratio_(D1-aL)/B_P']), flush=True)
    for K in (2.0, 3.0, 4.0, 5.0, 6.0):
        P = 4 * math.pi / K; n = 512; x = (np.arange(n) + 0.5) * P / n; st = C.state(x, np.log1p(np.cos(K * x) * (1 - 1e-12)), np.sign(np.cos(K * x / 2)), P=P)
        q = C.quant(st, 1.0, ppu=300); Bf = K * K * math.exp(-K * K) / 2; B = q['B'] if q['B'] > 1e-18 else Bf
        r = {'family': 'mu ~ 1 + cos(Kx), m = sign cos(Kx/2)', 'K': K, 'L': q['L'], 'excess_D_over_a_minus_L': q['D'] / q['a'] - q['L'], 'a': q['a'], 'B_P_grid': q['B'], 'B_P_fourier': Bf, 'B_P': B,
             'toll_ratio_(D1-aL)/B_P': q['a'] * (q['D'] / q['a'] - q['L']) / B}
        rows.append(r); print('A  smooth comb K = %.0f: L %.3f  D1/a - L = %+.6f  B_P %.3e (grid %.3e, Fourier %.3e)  (D1 - aL)/B_P = %.3e' % (K, r['L'], r['excess_D_over_a_minus_L'], B, q['B'], Bf, r['toll_ratio_(D1-aL)/B_P']), flush=True)
    return rows


def enemies():
    E = []
    for n in (1, 2, 4):
        E.append(('EP centre n=%d, R=6' % n, C.valley(6.0, (roots(n) / 6).tolist(), 0.3, 4.0)))
    E.append(('EP centre n=2, R=12', C.valley(12.0, (roots(2) / 12).tolist(), 0.3, 4.0)))
    E.append(('EP off-centre n=2, R=6, offset 1.5', C.valley(6.0, (roots(2) / 6).tolist(), 0.3, 4.0, offset=1.5)))
    E.append(('EO off-centre dipole, walls +-24 (D1/(aL) = 1.059)', C.state([-24.0, 24.0, -3.3, -5.3], [math.log(.5), math.log(.5), -287.115234, -278.755234], [0, 0, 1.0, -1.0])))
    E.append(('EO off-centre dipole, walls +-8', C.valley(8.0, [0.0], 2.0, 6.0, offset=-1.5)))
    for h in (2.0, 1.0, 0.5): E.append(('alternating lattice h=%g' % h, C.lattice(h)))
    E.append(('lattice (+,+,-,-) h=0.5', C.lattice(0.5, (1.0, 1.0, -1.0, -1.0))))
    for S in (1.0, 2.0): tau = 1 + S * S; E.append(('smooth walls S=%g, R_eff=4, n=2' % S, C.valley(4.0 * tau, (roots(2) / 4).tolist(), 0.3, 2.0, S=S)))
    E.append(('one-sided wall, n=2 at distance 5', C.valley(5.0, (roots(2) / 5).tolist(), 0.3, 3.0, one_sided=True)))
    E.append(('flat bottom, steep edges (plateaus), R=4, n=2', C.valley(4.0, (roots(2) / 4).tolist(), 0.3, 2.0, flat_bottom=3.0)))
    E.append(('weak walls: wide Gaussians S=4 at +-6, visible cluster n=2', C.valley(6.0, [-0.5, 0.5], 1.0, -1.0, S=4.0)))
    E.append(('weak walls: wide Gaussians S=4 at +-10, hidden cluster n=2', C.valley(10.0, [-0.5, 0.5], 1.0, 3.0, S=4.0)))
    E.append(('wide background S=6 + visible dipole', C.state([0.0, -0.6, 0.6], [0.0, math.log(0.02), math.log(0.02)], [0, 1.0, -1.0], [6.0, 0, 0])))
    E.append(('wide background S=6 + faint dipole', C.state([0.0, -0.6, 0.6], [0.0, math.log(1e-4), math.log(1e-4)], [0, 1.0, -1.0], [6.0, 0, 0])))
    E.append(('bare dipole d=3.5 (ER: largest (D1-aL)/B_P)', C.state([-1.75, 1.75], [0, 0], [1.0, -1.0])))
    return E


def part_B():
    rows = []
    for name, st in enemies():
        t0 = time.time(); o = C.toll(st, ppu=40, nt=64); o2 = C.toll(st, ppu=60, nt=96)
        o2.update({'state': name, 'toll_ratio_(D1-aL)/B_P': o2['a'] * o2['excess'] / o2['B_P'], 'rhs_coarse': o['rhs'], 'rel_rhs_two_resolutions': abs(o['rhs'] / o2['rhs'] - 1)})
        rows.append(o2); print('B  %-55s L %8.3f D1/a %8.3f | ln a0 %7.3f toll %8.3f (pos. part %8.3f) rhs %8.3f slack %+8.3f | B_P %.3g V %.3g  (%.0fs, res %.0e)' % (
            name, o2['L'], o2['D_over_a'], o2['ln_a0'], o2['toll'], o2['toll_plus'], o2['rhs'], o2['slack'], o2['B_P'], o2['valley_functional'], time.time() - t0, o2['rel_rhs_two_resolutions']), flush=True)
    return rows


def part_FD():
    rows = []
    for name, st in (('valley R=3, n=2', C.valley(3.0, [-0.35, 0.35], 1.0, -1.0)), ('alternating lattice h=1.5', C.lattice(1.5)), ('smooth walls S=1', C.valley(6.0, [-0.4, 0.4], 0.8, 0.0, S=1.0)),
                     ('wide background + dipole', C.state([0.0, -0.6, 0.6], [0.0, math.log(0.02), math.log(0.02)], [0, 1.0, -1.0], [6.0, 0, 0]))):
        for t in (1.0, 0.3):
            dt = 2e-4 * t; qm, q0, qp = C.quant(st, t - dt, 200), C.quant(st, t, 200), C.quant(st, t + dt, 200); da = (qp['a'] - qm['a']) / (2 * dt); dD = (qp['D'] - qm['D']) / (2 * dt)
            r = {'state': name, 't': t, 'da_dt': da, 'minus_D': -q0['D'], 'dD_dt': dD, 'minus_H2_plus_2T': -q0['H2'] + 2 * q0['T'], 'minus_Lh2_plus_T': -q0['Lh2'] + q0['T'], 'wrong_minus_H2_plus_T': -q0['H2'] + q0['T'],
                 'rel_i': abs(da / -q0['D'] - 1), 'rel_ii': abs(dD / (-q0['H2'] + 2 * q0['T']) - 1), 'rel_bochner': abs((-q0['Lh2'] + q0['T']) / (-q0['H2'] + 2 * q0['T']) - 1),
                 'rel_wrong': abs(dD / (-q0['H2'] + q0['T']) - 1), 'cauchy_D2_over_a_Lh2': q0['D'] ** 2 / (q0['a'] * q0['Lh2'])}
            rows.append(r); print('FD %-26s t=%.1f: (i) %.1e  (ii) %.1e  Bochner %.1e  wrong version %.1e  D^2/(a E[(Lh)^2]) = %.4f' % (name, t, r['rel_i'], r['rel_ii'], r['rel_bochner'], r['rel_wrong'], r['cauchy_D2_over_a_Lh2']), flush=True)
    return rows


def part_J():
    """Theorem ES-2 (information-loss form):  (1 - tau) D1 <= a ln(a_tau/a) + dJ + sqrt((1 - tau) dJ),   dJ = J(p_tau) - J(p_1),  J(p_t) = E_t[s_t^2].
    Also the exact chord form  (1 - tau) D1/a <= ln(a_tau/a) + int_tau^1 (t - tau) E_t[s' h'^2]/a_t dt."""
    rows = []
    for name, st in enemies():
        q1 = C.quant(st, 1.0, 60)
        for tau in (0.25, 0.5, 0.75):
            qt = C.quant(st, tau, 60); dJ = qt['B'] - q1['B']; u, wu = np.polynomial.legendre.leggauss(48); ts = tau + (1 - tau) * (u + 1) / 2; wt = wu * (1 - tau) / 2
            Q = [C.quant(st, float(t), 60) for t in ts]; chord = float(np.sum(wt * (ts - tau) * np.array([q['T'] / q['a'] for q in Q])))
            lhs = (1 - tau) * q1['D']; rhs2 = q1['a'] * math.log(qt['a'] / q1['a']) + dJ + math.sqrt((1 - tau) * dJ); rhs1 = q1['a'] * (math.log(qt['a'] / q1['a']) + chord)
            rows.append({'state': name, 'tau': tau, 'lhs_(1-tau)D1': lhs, 'rhs_chord_form': rhs1, 'rhs_information_loss_form': rhs2, 'dJ': dJ, 'J_tau': qt['B'], 'J_1': q1['B'], 'ok_chord': lhs <= rhs1 * (1 + 1e-9), 'ok_info': lhs <= rhs2 * (1 + 1e-9),
                         'ratio_lhs_over_chord': lhs / rhs1, 'ratio_lhs_over_info': lhs / rhs2})
        r = rows[-3:]; print('J  %-55s lhs/rhs chord: %s   info-loss: %s   dJ(1/2) %.3g' % (name, ' '.join('%.3f' % x['ratio_lhs_over_chord'] for x in r), ' '.join('%.2e' % x['ratio_lhs_over_info'] for x in r), r[1]['dJ']), flush=True)
    return rows


def part_K():
    """one-dimensional slice bound used in section 2:  k_vv^2 := int (sqrt(p)'')^2/int (sqrt(p)')^2 = (E[s'^2] - E[s^4]/12)/J <= E[s'^2]/J = -(ln J)'(1)
    <= min_tau ln(1/(tau J))/(1 - tau)   (log-convexity of J(p_t) in t: Ledoux-Nair-Wang; J(p_tau) <= 1/tau).  Also: second differences of ln J(t)."""
    from scipy.optimize import minimize_scalar
    rows = []; E = enemies() + [('alternating lattice h=%g (p flat to %s)' % (h, 'exp(-(2 pi/h)^2)'), C.lattice(h)) for h in (1.5, 1.2)]
    for name, st in E:
        q = C.quant(st, 1.0, 200); J = q['B']
        if J < 1e-13: continue                                   # below the rounding floor of s on the grid
        kvv = (q['S2'] - q['S4'] / 12) / J; slope = q['S2'] / J; Lam = minimize_scalar(lambda t: math.log(1 / (t * J)) / (1 - t), bounds=(1e-6, 1 - 1e-6), method='bounded').fun
        dt = 1e-3; Jm, Jp = C.quant(st, 1 - dt, 200)['B'], C.quant(st, 1 + dt, 200)['B']; fd = -(math.log(Jp) - math.log(Jm)) / (2 * dt)
        ts = np.linspace(0.3, 1.6, 27); lj = np.log([C.quant(st, float(t), 60)['B'] for t in ts]); d2 = float(np.diff(lj, 2).min())
        rows.append({'state': name, 'J': J, 'k_vv2': kvv, 'minus_dlnJ_dt': slope, 'minus_dlnJ_dt_finite_difference': fd, 'Lam': Lam, 'k_vv2_over_Lam': kvv / Lam, 'min_second_difference_lnJ': d2})
        print('K  %-58s J %.3g  k_vv2 %8.4f <= -(ln J)\' %8.4f (FD %8.4f) <= Lam %8.4f   min d2 ln J %+.1e' % (name, J, kvv, slope, fd, Lam, d2), flush=True)
    return rows


if __name__ == '__main__':
    out = {}; fn = os.path.join(RES, 'es_toll.json')
    for p in (sys.argv[1:] or ['FD', 'A', 'B']):
        out[p] = globals()['part_' + p](); json.dump(out if not os.path.exists(fn) else {**json.load(open(fn)), **out}, open(fn, 'w'), indent=1, default=float)

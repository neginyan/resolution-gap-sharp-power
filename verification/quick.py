"""Paper L -- the quick verification (a few minutes, no other repository needed).
  1. every explicit constant in outward-rounded interval arithmetic (src/l_constants.py -> results/l_constants.json), and App. D's table regenerated
  2. the same constants, the bracket of Theorem 17 and the range sigma_0 = 2.3e-8 recomputed independently in double precision
  3. Lemma B1 (Ledoux-Nair-Wang) and Lemma 8: the six integrations by parts and the identities, on Gaussian mixtures (src/l_lnw.py)
  4. the independent point-mass evaluator on representative states (src/l_points.py): every step of Secs. III-VI, and two wrong versions
  5. the stored records of Sec. VIII summarized again (src/l_records.py -> results/l_records.json)
  6. the numbers printed in the text (verification/text_numbers.py)
    python verification/quick.py"""
import os, sys, json, math, time, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'verification'))
import numpy as np
T0 = time.time(); OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond)); print('[%s] %s%s' % ('ok' if cond else 'FAIL', name, ('  ' + detail) if detail else ''), flush=True)


# 1. interval arithmetic
import l_constants, l_tables
l_constants.main.__globals__['print'] = lambda *a, **k: None
ok = l_constants.main(); d = json.load(open(os.path.join(ROOT, 'results', 'l_constants.json')))
check('1. interval arithmetic: all %d claims hold (60 digits, outward rounding)' % d['n'], ok and d['ok'])
tmp = os.path.join(ROOT, 'results', '_D_table_check.tex'); l_tables.main.__globals__['print'] = lambda *a, **k: None
l_tables.OUT = tmp; l_tables.main(); same = open(tmp).read() == open(os.path.join(ROOT, 'paper', 'sections', 'D_table.tex')).read(); os.remove(tmp)
check('   the table of App. D is regenerated identically from the claims', same)

# 2. double precision, independently
cX = (0.5 * (1 - 1 / 20) ** 2 - 2 / 400) / ((1 + 1 / 400) * math.sqrt(32 / 3)); kout = 2 + math.sqrt(3) / math.sqrt(112) + 3 / 448
cp = cX / (2 * kout) * math.sqrt(0.45); Cp = (math.log(2 * (math.pi ** 2 + 1e-4)) + math.log(20)) / 2
check('2. c_X = %.7f, k_out = %.7f, c\' = %.7f >= 0.02106, C\' = %.6f <= 2.990' % (cX, kout, cp, Cp), cX >= 0.13629 and kout <= 2.17036 and cp >= 0.02106 and Cp <= 2.990)
a = np.linspace(0, 112, 1120001); f = a * (451 - 3 * a + 4 * np.sqrt(3 * (112 - a))); i = int(np.argmax(f))
check('   P* = max a S_max(a) = %.6f at a = %.4f (grid of 1.1e6 points) <= 20110.71' % (f[i], a[i]), f[i] <= 20110.71 and abs(a[i] - 75.056) < 1e-2)
J0 = 1.1e-4; tW = 1 / 13; s2 = 2 * math.pi ** 2 * J0 / (1 - 2 * J0); al = 1 / (2 * (math.pi ** 2 + s2)); Xi2 = J0 * (math.log(1 / (tW * J0)) / (1 - tW) + 1)
br = Xi2 / al + math.sqrt(Xi2) / (2 * math.sqrt(al)) + 0.6455 * math.sqrt(J0) / al
check('   bracket of Theorem 17 at J0 = 1.1e-4, tau_W = 1/13: %.6f (margin %.6f); with the printed rounded inputs 0.249420' % (br, 0.25 - br), br < 0.25 and abs(br - 0.249416) < 1e-6)


def Jmax(s, t, P=20110.71, c=524.322):
    RO = math.sqrt(8 * P * (2 * math.log(1 / s) - math.log(115 * t)) / (1 - t)); return 112 * s * s + (math.sqrt(112) * s + math.sqrt(2 * s * RO + c * s * s)) ** 2


def sigma0(t):
    lo, hi = 1e-12, 1e-6
    for _ in range(200):
        mid = math.sqrt(lo * hi); lo, hi = (mid, hi) if Jmax(mid, t) <= J0 else (lo, mid)
    return lo


s0 = sigma0(0.025); ts = np.linspace(0.005, 0.1, 96); best = max((sigma0(t), t) for t in ts)
grid = np.logspace(-30, math.log10(2.3e-8), 3000); mono = all(np.diff([Jmax(s, 0.025) for s in grid]) > 0)
check('   range: J_max(2.3e-8) = %.6e <= 1.1e-4; largest sigma with J_max <= J0 at tau_B = 0.025: %.4e (best tau_B %.4f: %.4e); J_max increasing on [1e-30, 2.3e-8]' % (Jmax(2.3e-8, 0.025), s0, best[1], best[0]),
      Jmax(2.3e-8, 0.025) <= 1.0916e-4 and s0 >= 2.3e-8 and mono)
br19 = max(s for s in np.linspace(1e-5, 2e-4, 20001) if (lambda J: (lambda s2, X2: X2 / (1 / (2 * (math.pi ** 2 + s2))) + math.sqrt(X2) / (2 * math.sqrt(1 / (2 * (math.pi ** 2 + s2)))) + 0.6455 * math.sqrt(J) * 2 * (math.pi ** 2 + s2))(2 * math.pi ** 2 * J / (1 - 2 * J), J * (math.log(13 / J) * 13 / 12 + 1)))(s) <= 0.25)
check('   the largest J0 for which the bracket is <= 1/4: %.4e (the paper uses 1.1e-4)' % br19, br19 >= 1.1e-4)

# 3. one dimension
import l_lnw as L
rng = np.random.default_rng(7); W = {}
for k in range(12):
    n = int(rng.integers(1, 6)); mu = rng.uniform(-2, 2, n); S = rng.uniform(0, 1, n) * (rng.random(n) < 0.5); lw = rng.uniform(-3, 0, n); r = L.check(mu, S, lw, float(rng.uniform(0.2, 2)))
    for key in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'rel_Iprime', 'rel_Isecond', 'rel_v2sq_eq_minus_v1W', 'rel_W2', 'slice_sqrt', 'slice_W'): W[key] = max(W.get(key, 0), r[key])
    W['wrong30'] = min(W.get('wrong30', 9), r['W2_wrong_30_rel']); W['lc'] = W.get('lc', True) and r['logconvex_ok']
P = max(W['P%d' % i] for i in range(1, 7))
check('3. Lemma B1 on 12 Gaussian mixtures: P1-P6 hold to %.1e; J\', J\'\' match differences in t (%.1e, %.1e)' % (P, W['rel_Iprime'], W['rel_Isecond']), P < 1e-10 and W['rel_Iprime'] < 1e-4 and W['rel_Isecond'] < 1e-3)
check('   <v1 W> = J\', <W^2> = J\'\' - <v1^6>/45 (to %.1e), J J\'\' - J\'^2 >= J <v1^6>/45; with 1/30 the identity is off by %.0f %%' % (W['rel_W2'], 100 * W['wrong30']), W['rel_v2sq_eq_minus_v1W'] < 1e-12 and W['rel_W2'] < 1e-9 and W['lc'] and W['wrong30'] > 0.49)
check('   Lemma 8: 4 int (sqrt f)\'\'^2 = <v2^2> - <v1^4>/12 (to %.1e); int f\'\'^2/f <= -J\' + J/t (largest ratio %.6f)' % (W['slice_sqrt'], W['slice_W']), W['slice_sqrt'] < 1e-12 and W['slice_W'] <= 1 + 1e-12)

# 4. point masses
import l_points as B
R2 = math.sqrt(2); keys = ['a_T', 'b_T', 'E1', 'E2_', 'E3', 'AplusN0_le_X', 'N0_le', 'X_le', 'ET_W', 'Rprime_bound', 'E2_bound', 'Iz_le_J']
reps = [('three atoms, sigma = 0.2', np.array([[0.0, 0.0], [0.3, -0.1], [-0.2, 0.25]]), np.array([0.0, -0.5, -1.0]), 0.2),
        ('two atoms 10 sigma apart along z, sigma = 0.2', np.array([[0.0, 0.0], [10 * 0.2 / R2, 10 * 0.2 / R2]]), np.zeros(2), 0.2),
        ('row of 7 atoms along v, spacing 1.3 sigma, sigma = 0.1', np.stack([np.arange(-3, 4) * 0.13, np.zeros(7)], 1), np.zeros(7), 0.1),
        ('two wells z = 0 and z = pi, sigma = 0.2', np.array([[-0.2, 0], [0.2, 0], [math.pi / R2 - 0.2, math.pi / R2], [math.pi / R2 + 0.2, math.pi / R2]]), np.zeros(4), 0.2)]
for name, X, lw, s in reps:
    q = B.evaluate(X, lw, s); st = B.steps(q)
    check('4. %s: (I_T) to %.0e, every step <= 1 (largest %.3f, %s), g = %.3f' % (name, st['I_T'], max(st[k] for k in keys), max(keys, key=lambda k: st[k]), q['g']),
          st['I_T'] < 1e-12 and all(st[k] <= 1 + 1e-9 for k in keys) and st['v4'] <= 3 and st['v2z2'] <= 3)
    if name.startswith('two atoms'):
        check('   Lemma 10 is nearly an equality there (%.4f); without the term +1 it fails (%.3f)' % (st['ET_W'], st['ET_W_wrong_no_plus1']), st['ET_W'] > 0.99 and st['ET_W_wrong_no_plus1'] > 1.9)

# 5. the records
import l_records
l_records.main.__globals__['print'] = lambda *a, **k: None
R = l_records.main(verbose=False)
steps_ok = all(R['max_' + k]['value'] <= 1 + 1e-6 for k in ('a_T', 'b_T', 'Sp_le_4N0_plus_A', 'ASp_le_4X2_3', 'phi0p2_le_2X', 'N0_le', 'X_le', 'core', 'W_lemma')) and R['max_v4']['value'] <= 3 and R['max_v2z2']['value'] <= 3
check('5. records: %d states, %d left out by the quadrature criterion (%s), %d used; every step holds (largest (a_T) %.3f, (b_T) %.3f)' % (R['n_states'], R['excluded']['n'], R['excluded']['per_family'], R['n_used'], R['max_a_T']['value'], R['max_b_T']['value']),
      R['n_states'] == 334 and R['excluded']['n'] == 36 and R['n_used'] == 298 and steps_ok)
check('   Theorem 11 ratio >= %.1f, Theorem 1 ratio >= %.1f (comb of Ref. F at 1e-24); inside O |E2 + R\'|/Gamma <= %.1e' % (R['min_final_X']['value'], R['min_final_g']['value'], R['inside_O']['max_abs_E2R_over_Gamma']),
      R['min_final_X']['value'] > 1 and R['min_final_g']['value'] > 1 and R['inside_O']['max_abs_E2R_over_Gamma'] < 0.25)
check('   wrong versions fail: constant 4 in the core on %d states, Gamma <= M on %d states' % (R['power_a_T_wrong4']['n_above_1'], R['power_X_over_M']['n_above_1']), R['power_a_T_wrong4']['n_above_1'] > 0 and R['power_X_over_M']['n_above_1'] > 0)
check('   point-mass evaluator (%d states): every step holds; two codes agree to %.1e (zero-by-symmetry quantities aside)' % (R['points']['n'], R['two_codes']['worst_except_symmetric_zero']), R['points']['all_steps_hold'] and R['two_codes']['worst_except_symmetric_zero'] < 1e-13)

# 6. printed numbers
import text_numbers
tn = text_numbers.main(verbose=False)
check('6. printed numbers: %d numbers in the text, all accounted for and checked' % tn['n_tokens'], tn['ok'], '' if tn['ok'] else str(tn['problems'][:10]))

print('\n%d/%d checks passed, %.0f s' % (sum(OK), len(OK), time.time() - T0)); sys.exit(0 if all(OK) else 1)

"""Stage EU: the constants of Theorem ET recomputed independently (floating point, written afresh; the decimal record of stage ET is compared at the end).
P* by Newton's method on f'(a) = 0 (f concave: f'' < 0 checked on a grid), the bracket of Theorem 19 / 19', sigma_0 by bisection on ln sigma,
monotonicity of J_max by its derivative on a grid."""
import os, sys, json, math
import numpy as np
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
s3 = math.sqrt(3)


def f(a): return a * (451 - 3 * a + 4 * math.sqrt(3 * (112 - a)))
def f1(a): m = 112 - a; return 451 - 6 * a + 4 * math.sqrt(3 * m) - 6 * a / math.sqrt(3 * m)
def f2(a): m = 112 - a; return -6 - 12 / math.sqrt(3 * m) - 9 * a / (3 * m) ** 1.5


def main():
    o = {}
    a = 70.0
    for _ in range(60): a -= f1(a) / f2(a)
    grid = np.linspace(0, 111.999, 200001); o['P_star'] = f(a); o['P_star_argmax'] = a; o['P_star_grid_max'] = max(f(x) for x in grid); o['f_concave'] = max(f2(x) for x in grid) < 0
    o['S_max_min'] = min(451 - 3 * x + 4 * math.sqrt(3 * (112 - x)) for x in grid)
    o['Ephi_coeff'] = max(2 * (n + s3 * math.sqrt(n) + 0.75 + (112 - n)) for n in np.linspace(0, 112, 10001))
    o['C_X'] = 224 + math.sqrt(336) + 0.75; o['k_out'] = 2 + s3 / math.sqrt(112) + 3 / 448
    K = 400; lam = 0.5 * (1 - 1 / math.sqrt(K)) ** 2 - 2 / K; o['lam_K'] = lam; o['c_X'] = lam / ((1 + 1 / K) * math.sqrt(32 / 3))
    tau = 0.1; o['c_prime'] = o['c_X'] / (2 * o['k_out']) * math.sqrt((1 - tau) / 2); o['C_prime'] = (math.log(2 * (math.pi ** 2 + 1e-4)) + math.log(2 / tau)) / 2
    s = 1e-2; Lam = (2 * math.log(1 / s) + math.log(2 * (math.pi ** 2 + s * s)) + math.log(20)) / 0.9; o['case1_at_1e-2'] = (1 / (401 * s), o['c_X'] / math.sqrt(Lam))
    o['case1_largest_sigma'] = None
    for ls in np.linspace(-2, -0.5, 1501):
        s = 10 ** ls; Lam = (2 * math.log(1 / s) + math.log(2 * (math.pi ** 2 + s * s)) + math.log(20)) / 0.9
        if 1 / (401 * s) < o['c_X'] / math.sqrt(Lam): o['case1_largest_sigma'] = 10 ** (ls - 0.001); break

    def Bmax(s, t, P=o['P_star']):
        RO = math.sqrt(8 * P * (2 * math.log(1 / s) - math.log(115 * t)) / (1 - t)); return (math.sqrt(112) * s + math.sqrt(2 * s * RO + 2 * o['Ephi_coeff'] * s * s)) ** 2
    Jmax = lambda s, t: 112 * s * s + Bmax(s, t)

    def s0(J0):
        best = (0, None)
        for t in np.exp(np.linspace(math.log(1e-3), math.log(0.5), 400)):
            lo, hi = -40.0, -2.0
            for _ in range(200):
                mid = (lo + hi) / 2
                if Jmax(10 ** mid, t) <= J0: lo = mid
                else: hi = mid
            if lo > best[0] or best[1] is None: best = (lo, t)
        return 10 ** best[0], best[1]
    for name, J0 in (('paper K Theorem 19, J0 = 1.9e-8', 1.9e-8), ("Theorem 19', J0 = 1.1e-4", 1.1e-4)):
        sg, t = s0(J0); ss = np.exp(np.linspace(math.log(1e-30), math.log(sg), 4000)); Js = [Jmax(x, t) for x in ss]
        o['sigma0 ' + name] = {'sigma0': sg, 'tau': t, 'J_at_3.2e-12_or_2.3e-8': Jmax(3.2e-12 if J0 < 1e-6 else 2.3e-8, t), 'monotone_on_grid': bool(np.all(np.diff(Js) > 0))}
    # bracket of Theorem 19 (paper K numbers) and of Theorem 19'
    J0 = 1.9e-8; s2 = 2 * math.pi ** 2 * J0 / (1 - 2 * J0); al = 1 / (2 * (math.pi ** 2 + s2)); Xi2 = 4.706e-3; Xi = math.sqrt(Xi2)
    o['paperK_bracket_terms'] = (Xi2 / al, Xi / (2 * math.sqrt(al)), 0.6455 * math.sqrt(J0) / al)
    L = lambda x: 562 * x * math.log(1 / x) ** 3 / math.log(2 * math.log(1 / x)) ** 2; o['paperK_Ohat_J0'] = L(J0)
    best = None
    for n in range(2, 400):
        t = 1 / n; J0 = 1.1e-4; s2 = 2 * math.pi ** 2 * J0 / (1 - 2 * J0); al = 1 / (2 * (math.pi ** 2 + s2)); Xi2 = J0 * (math.log(1 / (t * J0)) / (1 - t) + 1); Xi = math.sqrt(Xi2)
        br = Xi2 / al + Xi / (2 * math.sqrt(al)) + 0.6455 * math.sqrt(J0) / al
        if best is None or br < best[0]: best = (br, t, Xi2, al)
    o["bracket_19prime_at_1.1e-4"] = best
    # the largest J0 for which the bracket of Theorem 19' closes
    lo, hi = 1e-8, 1e-2
    for _ in range(100):
        J0 = math.sqrt(lo * hi); s2 = 2 * math.pi ** 2 * J0 / (1 - 2 * J0); al = 1 / (2 * (math.pi ** 2 + s2))
        br = min((lambda Xi2: Xi2 / al + math.sqrt(Xi2) / (2 * math.sqrt(al)) + 0.6455 * math.sqrt(J0) / al)(J0 * (math.log(1 / (t * J0)) / (1 - t) + 1)) for t in np.linspace(0.005, 0.5, 400))
        if br <= 0.25: lo = J0
        else: hi = J0
    o['largest_J0_19prime'] = lo
    rec = json.load(open(os.path.join(RES, 'et_constants.json')))
    o['ET_record'] = {k: rec[k][:12] for k in ('c_X', 'k_out', 'C_X', 'P_star', 'c_prime', 'C_prime', 'sigma_0')}
    for k, v in o.items(): print('%-38s %s' % (k, v))
    json.dump(o, open(os.path.join(RES, 'eu_constants.json'), 'w'), indent=1, default=float)


if __name__ == '__main__': main()

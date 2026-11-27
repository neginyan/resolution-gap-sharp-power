"""Stage ET: every constant of the chain, in decimal arithmetic (60 digits) with explicit outward safety margins (computer-assisted).
  c_X          = lam_K/((1 + 1/K) sqrt(32/3)),  lam_K = (1 - 1/sqrt K)^2/2 - 2/K,  K = 400            (section 2, lower bound: rounded down)
  k_out        = 2 + sqrt3/sqrt112 + 3/(4*112)    (X <= k_out M outside O)                              (upper: rounded up)
  C_X          = 224 + sqrt(3*112) + 3/4          (X < C_X sigma^2 inside O)                            (upper)
  P*           = max_{0<=a<=112} a (451 - 3a + 4 sqrt(3 (112 - a)))   (A S_p <= P* sigma^4 inside O)     (upper: tangent of a concave function)
  E_phi        = 2 (112 + sqrt(3*112) + 3/4)      (E[phi0 st_p^2] <= E_phi sigma^2 inside O)             (upper)
  B_max(sigma) = (sqrt112 sigma + sqrt(2 sigma R_O + 2 E_phi sigma^2))^2,  R_O = sqrt(8 P* (2l - ln(115 tau))/(1 - tau))
  sigma_0      = the largest sigma (printed to 2 digits, rounded down) with 112 sigma^2 + B_max(sigma) <= J0 = 1.9e-8, tau fixed
  the final constants c', C' of g >= c'/sqrt(l + C') for sigma <= 1e-2 (lower / upper).
Also the range table (the analogue of paper K's Table 2) for changed constants."""
import os, sys, json
from decimal import Decimal as D, getcontext, ROUND_FLOOR, ROUND_CEILING
getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), 'results')
EPS = D('1e-40')
up = lambda x: x * (1 + EPS); dn = lambda x: x * (1 - EPS)
PI = D('3.14159265358979323846264338327950288419716939937510582097494')


def ln(x): return x.ln()
def sqrt(x): return x.sqrt()


def Pstar():
    f = lambda a: a * (451 - 3 * a + 4 * sqrt(3 * (112 - a)))
    fp = lambda a: 451 - 6 * a + 4 * sqrt(3 * (112 - a)) - 6 * a / sqrt(3 * (112 - a)) * D(1)   # d/da of 4 a sqrt(3(112-a)) = 4 sqrt(3(112-a)) - 6a/sqrt(3(112-a))
    lo, hi = D(0), D(111)
    for _ in range(300):                                  # f is concave on [0, 112): ternary search
        m1 = lo + (hi - lo) / 3; m2 = hi - (hi - lo) / 3
        if f(m1) < f(m2): lo = m1
        else: hi = m2
    a = (lo + hi) / 2; bound = f(a) + abs(fp(a)) * 112   # tangent line at a lies above the concave f on [0, 112]
    return up(bound), a, f(a)


def consts(K=D(400), tau_in=D('0.1')):
    lamK = (1 - 1 / sqrt(K)) ** 2 / 2 - 2 / K; cX = dn(lamK / ((1 + 1 / K) * sqrt(D(32) / 3)))
    kout = up(2 + sqrt(D(3)) / sqrt(D(112)) + D(3) / 448); CX = up(224 + sqrt(D(336)) + D('0.75')); Ephi = up(2 * (112 + sqrt(D(336)) + D('0.75')))
    P, a_at, f_at = Pstar()
    cg = dn(cX / (2 * kout))                                                    # outside O: g >= X/(2 k_out sigma J)
    s = D('1e-2'); Lb_add = ln(2 * (PI ** 2 + s * s))                          # L_bar = 2l + ln(1/alpha), ln(1/alpha) <= this for sigma <= 1e-2
    # Lam = (L_bar + ln(2/tau))/(1 - tau) <= (2/(1-tau)) (l + C'),  C' = (ln(1/alpha) + ln(2/tau))/2
    Cp = up((Lb_add + ln(2 / tau_in)) / 2); cp = dn(cg / sqrt(2 / (1 - tau_in)))
    return {'lam_K': lamK, 'c_X': cX, 'k_out': kout, 'C_X': CX, 'E_phi': Ephi, 'P_star': P, 'P_star_argmax_a': a_at, 'c_g_over_sqrt_Lam': cg, 'c_prime': cp, 'C_prime': Cp, 'tau': tau_in, 'K': K}


def Jmax(sig, C, tau, J0fac=None):
    l = ln(1 / sig); RO = sqrt(8 * C['P_star'] * (2 * l - ln(115 * tau)) / (1 - tau))
    B = (sqrt(D(112)) * sig + sqrt(2 * sig * RO + 2 * C['E_phi'] * sig * sig)) ** 2
    return up(112 * sig * sig + B)


def sigma0(C, J0=D('1.9e-8'), tau=None, scaleP=D(1)):
    C = dict(C); C['P_star'] = C['P_star'] * scaleP
    best = None
    for t in ([tau] if tau else [D(1) / D(n) for n in (20, 30, 40, 50, 60, 80, 100)]):
        lo, hi = D('1e-20'), D('1e-6')
        for _ in range(200):
            mid = sqrt(lo * hi)
            if Jmax(mid, C, t) <= J0: lo = mid
            else: hi = mid
        if best is None or lo > best[0]: best = (lo, t)
    s0, t = best; s0r = D(format(float(s0), '.2g')).quantize(D(1).scaleb(D(format(float(s0), '.2g')).adjusted() - 1), rounding=ROUND_FLOOR)
    if s0r > s0: s0r = s0r - D(1).scaleb(s0r.adjusted() - 1)
    return s0r, t, Jmax(s0r, C, t)


if __name__ == '__main__':
    C = consts(); out = {k: str(v) for k, v in C.items()}
    s0, t, J = sigma0(C); out.update({'sigma_0': str(s0), 'tau_for_sigma_0': str(t), 'J_max_at_sigma_0': str(J), 'J0': '1.9e-8', 'J_max_le_J0': bool(J <= D('1.9e-8'))})
    # monotonicity of J_max on (0, sigma_0]: sigma -> sigma sqrt(c - 2 ln sigma) increases when c - 2 ln sigma > 1
    out['monotone_check'] = bool(2 * ln(1 / s0) - ln(115 * t) > 1)
    # validity of the case B < K X for the general bound: 1/((1+K) sigma) >= c_X/sqrt(Lam) for sigma <= 1e-2
    s = D('1e-2'); Lam = (2 * ln(1 / s) + ln(2 * (PI ** 2 + s * s)) + ln(D(20))) / D('0.9'); out['case_BltKX_ok_at_1e-2'] = bool(1 / ((1 + C['K']) * s) >= C['c_X'] / sqrt(Lam))
    # range table: J0 and constants changed
    tab = []
    for name, J0, sp in (('as proved (J0 = 1.9e-8)', D('1.9e-8'), D(1)), ("paper K's best J0 = 1.94e-8", D('1.94e-8'), D(1)), ('P*/10', D('1.9e-8'), D('0.1')), ('P*/100', D('1.9e-8'), D('0.01')),
                         ('J0 x 10 (C_h/10 in paper K)', D('1.9e-7'), D(1)), ('J0 x 10 and P*/10', D('1.9e-7'), D('0.1'))):
        s0_, t_, J_ = sigma0(C, J0, scaleP=sp); tab.append({'constants': name, 'sigma_0': str(s0_), 'tau': str(t_)})
    out['range_table'] = tab
    out['paper_K_sigma_0'] = '1.5e-14'
    for k, v in out.items(): print('%-28s %s' % (k, v if not isinstance(v, str) else v[:30]))
    json.dump(out, open(os.path.join(RES, 'et_constants.json'), 'w'), indent=1)

"""Stage ET: Theorem 19 of paper K with Lemma ET-W in place of Lemmas 17-18.
Lemma ET-W (slices p = const, [LNW]):  Xi^2 := E[W_zz^2] <= I_z (ln(1/(tau I_z))/(1 - tau) + 1),  I_z = E[st_z^2] <= J.
Paper K's bracket (proof of Theorem 19):  Xi^2/alpha + Xi/(2 sqrt alpha) + 0.6455 sqrt(J0)/alpha <= 1/4, alpha >= 1/(2(pi^2 + sigma^2)),
sigma^2 <= 2 pi^2 J/(1 - 2J).  The largest J0 (decimal, 60 digits, outward margins), and the new sigma_0 with the inside-O bound of et_constants."""
import os, sys, json
from decimal import Decimal as D, getcontext
getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); RES = os.path.join(os.path.dirname(HERE), 'results')
import et_constants as K

PI = K.PI


def bracket(J0, tau):
    s2 = 2 * PI ** 2 * J0 / (1 - 2 * J0); alpha = 1 / (2 * (PI ** 2 + s2))
    Xi2 = K.up(J0 * ((1 / (tau * J0)).ln() / (1 - tau) + 1)); Xi = Xi2.sqrt()
    return K.up(Xi2 / alpha + Xi / (2 * alpha.sqrt()) + D('0.6455') * J0.sqrt() / alpha), alpha, Xi2


def best_J0():
    best = None
    for n in range(2, 200):
        tau = D(1) / D(n); lo, hi = D('1e-12'), D('0.01')
        for _ in range(200):
            mid = (lo * hi).sqrt()
            if bracket(mid, tau)[0] <= D(1) / 4: lo = mid
            else: hi = mid
        if best is None or lo > best[0]: best = (lo, tau)
    return best


if __name__ == '__main__':
    J0, tau = best_J0(); J0r = D(format(float(J0), '.2g'))
    if J0r > J0: J0r = D(format(float(J0) * 0.99, '.2g'))
    br, al, Xi2 = bracket(J0r, tau)
    C = K.consts(); s0, t0, Jm = K.sigma0(C, J0r)
    out = {'J0_new': str(J0r), 'tau_in_lemma_W': str(tau), 'bracket_at_J0': str(br), 'Xi2_at_J0': str(Xi2), 'alpha_at_J0': str(al), "paper_K_J0": '1.9e-8', 'paper_K_Xi2_bound_at_its_J0': '4.706e-3',
           'sigma_0_with_new_J0': str(s0), 'tau_for_sigma_0': str(t0), 'J_max_at_sigma_0': str(Jm), 'J_max_le_J0': bool(Jm <= J0r)}
    for k, v in out.items(): print('%-30s %s' % (k, v[:40] if isinstance(v, str) else v))
    json.dump(out, open(os.path.join(RES, 'et_j0.json'), 'w'), indent=1)

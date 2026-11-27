"""Stage ES section 2: the 'transposed Heisenberg' chain, measured on two-dimensional states (definition code; engine nodes for the combs).
 u = sqrt(rho_Y).  With  beta(w) = 4 sigma^2 int (d_v u)^2 dv  and  int (w - c) beta'(w) dw = -B:
   (a)  B^2 sigma^2 <= 4 A E[(w - c)^2 Dvv^2],   Dvv = sigma^2 (d_v^2 ln rho + s_v^2/2)       [Cauchy-Schwarz; no mixed derivative]
   (b)  per slice, with the log-convexity of the Fisher information along the one-dimensional heat flow (Ledoux-Nair-Wang) and Jensen:
        E[(w - c)^2 Dvv^2] <= B Theta_w Lam,   Lam = min_tau ln(m2/(tau B Theta_w))/(1 - tau),  Theta_w = Var_{pi_v}(w), m2 = E[(w - c)^2]
   (c)  hence  sigma^2 B <= 4 A Theta_w Lam,  i.e.  k_w^2 := sigma^2 B/(A Theta_w) <= 4 Lam.
 Also: k_vv^2 = sigma^2 int (d_v^2 u)^2/int (d_v u)^2 = E[Dvv^2]/B  <=  min_tau ln(1/(tau B))/(1 - tau)   (the unweighted slice bound), and Theta_w against 4 theta."""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import minimize_scalar
import er_engine as E, er_def, er_overlay as O, es_ibp as I

RES = os.path.join(os.path.dirname(HERE), 'results')
lam = lambda x: minimize_scalar(lambda t: math.log(x / t) / (1 - t), bounds=(1e-6, 1 - 1e-6), method='bounded').fun      # min over tau of ln(x/tau)/(1 - tau)


def row(name, sig, d):
    A, B, th, es = d['A'], d['B'], d['theta'], d['ES']; ThW, m2 = es['Theta_w'], es['m2_w']; L1 = lam(1 / B); L2 = lam(m2 / (B * ThW))
    r = {'state': name, 'sigma': sig, 'A': A, 'B': B, 'theta': th, 'Theta=4theta': 4 * th, 'Theta_w': ThW, 'Theta_w_over_4theta': ThW / (4 * th), 'm2_w': m2,
         'kAM2': sig * sig * (A + B) ** 2 / (4 * A * th * B), 'k_w2=sigma^2B/(A Theta_w)': sig * sig * B / (A * ThW), 'k_eff2': d['k_eff2'], 'k_vv2': es['k_vv2'], 'Lam_unweighted': L1, 'Lam': L2,
         '(a) lhs/rhs': B * B * sig * sig / (4 * A * es['E_w2_Dvv2']), '(b) lhs/rhs': es['E_w2_Dvv2'] / (B * ThW * L2), '(b0) k_vv2/Lam_unweighted': es['k_vv2'] / L1, '(c) k_w2/(4 Lam)': sig * sig * B / (A * ThW) / (4 * L2),
         'g_ibp': d['g_ibp'], 'Theta_zeta=E_pi[(v+w)^2]': es['Theta_zeta'], 'Theta_zeta_over_4theta': es['Theta_zeta'] / (4 * th),
         "(a') (B-2C_vw)^2 sigma^2/(4 A E[zeta^2 Dvv^2])": (B - 2 * es['C_vw']) ** 2 * sig * sig / (4 * A * es['E_zeta2_Dvv2']), 'k_zeta2 = E[zeta^2 Dvv^2]/(B Theta_zeta)': es['E_zeta2_Dvv2'] / (B * es['Theta_zeta']),
         '(W*) k_zeta2/Lam': es['E_zeta2_Dvv2'] / (B * es['Theta_zeta']) / L2}
    print('%-46s k_AM2 %8.3f k_w2 %8.3f | k_vv2 %7.3f <= %7.3f | k_eff2 %9.3g | (a) %.3f (b) %.3f (c) %.4f | Theta_w/(4 theta) %.3f | zeta: (a2) %.3f  k_zeta2 %.3f  /Lam %.3f  Theta_zeta/(4 theta) %.4f' % (name, r['kAM2'], r['k_w2=sigma^2B/(A Theta_w)'], r['k_vv2'], L1, r['k_eff2'], r['(a) lhs/rhs'], r['(b) lhs/rhs'], r['(c) k_w2/(4 Lam)'], r['Theta_w_over_4theta'], r["(a') (B-2C_vw)^2 sigma^2/(4 A E[zeta^2 Dvv^2])"], r['k_zeta2 = E[zeta^2 Dvv^2]/(B Theta_zeta)'], r['(W*) k_zeta2/Lam'], r['Theta_zeta_over_4theta']), flush=True)
    return r


def main():
    rows = []; sig = 1e-12; fn = os.path.join(RES, 'es_2d.json')
    V = {'V: walls only, w0 = 2': dict(R=3.0, zeros=(), w0=2.0), 'V: valley n = 2, w0 = 2': dict(R=3.0, Lam_h=-2.0, w0=2.0, ellc=1.0, zeros=(-0.35, 0.35)),
         'V: deep valley n = 2, hidden (R = 5), w0 = 30': dict(R=5.0, Lam_h=2.0, w0=30.0, ellc=1.0, zeros=(-0.2, 0.2), d=0.5),
         'V: smooth walls S_v = 2': dict(R=15.0, Sv=2.0, Lam_h=-2.0, w0=5.66, ellc=2.83, zeros=(-0.35, 0.35), dv=0.15), 'V: shear t\' = 1': dict(R=3.0, Lam_h=-2.0, w0=2.83, ellc=2.0, shear=1.0, zeros=(-0.35, 0.35)),
         'V: valley + background over it': dict(R=3.0, Lam_h=-2.0, w0=2.0, ellc=1.0, zeros=(-0.35, 0.35), bg=dict(beta=0.9, vb=0.0, Lv=12.0, Lw=40.0))}
    for name, kw in V.items():
        T, Tb, vn, wn = E.valley(sig, **kw); rows.append(row(name, sig, er_def.gap_def(T, sig, vn, wn))); json.dump(rows, open(fn, 'w'), indent=1, default=float)
    # a truly tilted valley (walls turned by 15 and 45 degrees towards z = 0), sigma = 0.02
    from er_tolls2d import rotate
    for deg in (15.0, 45.0):
        s_ = 0.02; T, Tb, vn, wn = E.valley(s_, R=3.0, Lam_h=-2.0, w0=2.83, ellc=2.0, zeros=(-0.35, 0.35)); al = math.radians(deg); T = rotate(T, -al)
        ext = 7 * 2.83 * math.sqrt(s_) + 12 * s_; vn = np.arange(-ext * abs(math.sin(al)) - 12 * s_, ext * abs(math.sin(al)) + 12 * s_ + 1e-12, 0.15 * s_); wn = np.arange(-ext, ext + 1e-12, 0.15 * s_)
        rows.append(row('V: valley rotated by %g deg (sigma 0.02)' % deg, s_, er_def.gap_def(T, s_, vn, wn))); json.dump(rows, open(fn, 'w'), indent=1, default=float)
    st = json.load(open(os.path.join(RES, 'er_base_state_1e-06.json'))); st['settings'] = dict(nv=192, n0=11, nper=12, coarse=100)
    rows.append(row('paper F comb, sigma = 1e-6 (g sqrt(l) 2.008)', 1e-6, I.defg(st))); json.dump(rows, open(fn, 'w'), indent=1, default=float)
    S = O.base_states()
    for key in ('S3 paper F amp 1e-12', 'S4 EC packet 1e-24 (breaks Conjecture 18)', 'S1 paper F comb 1e-24'):
        s_ = S[key]['state']; rows.append(row(key, s_['sigma'], I.defg(s_))); json.dump(rows, open(fn, 'w'), indent=1, default=float)


if __name__ == '__main__': main()

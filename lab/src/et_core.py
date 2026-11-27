"""Stage ET: the sheared transposed Heisenberg on lines z = const, and its joints to paper K's main term X = 2 A0w + N_phi0.
measure(name, sig, d) takes the output of er_def.gap_def (definition code, own closed forms) and returns every side of every step:
  (I_T)  sigma E[cos Y_z st_p^2] = 2 sqrt2 E[sin Y_z D_pp st_w]                    (identity; D_pp = sigma^2 (d_p^2 ln rho + s_p^2/2))
  (a_T)  sigma^2 (E[cos Y_z st_p^2])^2 <= 8 A E[sin^2 Y_z D_pp^2]                    (Cauchy-Schwarz)
  (b_T)  E[sin^2 Y_z D_pp^2] <= S_p ln(M_s/(tau S_p))/(1 - tau)                     (slices z = const, [LNW], Jensen), best tau
  joints: S_p <= 4 N0 + A;  A S_p <= (4/3) X^2;  E[phi0 st_p^2] <= 2X;  E[cos st_p^2] >= X (1/2 (sqrt b - 1)^2 - 2);
          N0 <= N + sqrt3 sigma sqrt N + 3/4 sigma^2;  X <= 2M + sqrt3 sigma sqrt M + 3/4 sigma^2;  E[st_v^2 st_z^2] <= 3;  E[st_v^4] <= 3.
  core   sigma E[cos st_p^2] <= X sqrt((32/3) Lam_X),  Lam_X = ln(2/(tau X))/(1 - tau)  (when 4X <= 1/(e tau))."""
import math
import numpy as np
from scipy.optimize import minimize_scalar

K_CASE = 400.0; TAU = 0.1


def lam_best(Ms, Sp):
    r = minimize_scalar(lambda t: math.log(Ms / (t * Sp)) / (1 - t), bounds=(1e-9, 1 - 1e-9), method='bounded'); return r.fun, r.x


def lamK(K=K_CASE):
    return 0.5 * (1 - 1 / math.sqrt(K)) ** 2 - 2 / K


def c_X(K=K_CASE):
    return lamK(K) / ((1 + 1 / K) * math.sqrt(32 / 3))


def measure(name, sig, d, g_engine=None):
    t = d['ET']; A, B = d['A'], d['B']; s2 = sig * sig
    X = 2 * t['A0w'] + t['N0']; N = t['Nm']; M = A + N; Lb = 2 * math.log(1 / sig) + math.log(2 * (math.pi ** 2 + s2))
    lb, tb = lam_best(t['M_s'], t['S_p']) if t['S_p'] > 0 else (float('nan'), float('nan'))
    r = {'state': name, 'sigma': sig, 'A': A, 'B': B, 'J': A + B, 'X': X, 'M': M, 'N_phi': N, 'N_phi0': t['N0'], 'A0w': t['A0w'], 'theta': d['theta'], 'S_p': t['S_p'], 'M_s': t['M_s'],
         'g': d['g_ibp'], 'g_engine': g_engine, 'k_eff2': d['k_eff2'], 'in_O': M < 112 * s2, 'L_bar': Lb,
          'a_T': s2 * t['cos_p2'] ** 2 / (8 * A * t['sin2_D2']), 'a_T_wrong4': s2 * t['cos_p2'] ** 2 / (4 * A * t['sin2_D2']),
         'b_T': t['sin2_D2'] / (t['S_p'] * lb), 'b_T_tau': tb, 'b_T_half_wrong': t['sin2_D2'] / (0.5 * t['S_p'] * lb),
         'Sp_le_4N0_plus_A': t['S_p'] / (4 * t['N0'] + A), 'ASp_le_4X2_3': A * t['S_p'] / (4 * X * X / 3), 'phi0p2_le_2X': t['phi0_p2'] / (2 * X),
         'cos_margin': (t['cos_p2'] - X * (0.5 * (math.sqrt(B / X) - 1) ** 2 - 2)) / X if B > X else float('nan'),
         'I_T_abs': abs(sig * t['cos_p2'] - 2 * math.sqrt(2) * t['sin_D_w']) / (sig * t['p2']), 'ET': dict(t),
         'N0_le': t['N0'] / (N + math.sqrt(3) * sig * math.sqrt(N) + 0.75 * s2), 'X_le': X / (2 * M + math.sqrt(3) * sig * math.sqrt(M) + 0.75 * s2),
         'X_over_M': X / M, 'v2z2': t['v2z2'], 'v4': t['v4'], 'z4': t['z4'], 'Nphi_vs_thetaB': N / (0.5 * d['theta'] * B),
         'X_over_sigJ': X / (sig * (A + B)), 'B_over_X': B / X, 'E2R_over_X': (sig * (A + B) * d['g_ibp'] - X) / X}
    if t.get('Iz', 0) > 0:                                                       # Lemma ET-W: E[W_zz^2] <= I_z (Lam(I_z) + 1), best tau
        lz, _ = lam_best(1.0, t['Iz']); r['W_lemma'] = t['Wzz2'] / (t['Iz'] * (lz + 1)); r['W_lemma_wrong_no_plus1'] = t['Wzz2'] / (t['Iz'] * lz); r['Wzz2'] = t['Wzz2']; r['Iz'] = t['Iz']
    Lx = math.log(2 / (TAU * X)) / (1 - TAU)
    r['core'] = sig * t['cos_p2'] / (X * math.sqrt(32 / 3 * Lx)) if 4 * X <= 1 / (math.e * TAU) else float('nan')
    Lam = (Lb + math.log(2 / TAU)) / (1 - TAU); r['Lam'] = Lam
    r['final_X'] = r['X_over_sigJ'] / (c_X() / math.sqrt(Lam))                  # >= 1 is the claim of section 2
    r['final_g'] = r['g'] / (c_X() / (4.34072 * math.sqrt(Lam)))                  # >= 1 is the claim of section 3 (both sides of O)
    return r


def line(r):
    return ('%-50s s=%.0e J=%.2e X/M=%.3f inO=%d | I_T %.0e  a_T %.3f (x2: %.3f)  b_T %.3f | Sp %.3f ASp %.3f phi %.3f cos+ %.3f | N0 %.3f X %.3f | v2z2 %.3f v4 %.3f | core %.3f | W %.3f | X/(sJ)/bound %.3g  g/bound %.3g' % (
        r['state'][:50], r['sigma'], r['J'], r['X_over_M'], r['in_O'], r['I_T_abs'], r['a_T'], r['a_T_wrong4'], r['b_T'], r['Sp_le_4N0_plus_A'], r['ASp_le_4X2_3'], r['phi0p2_le_2X'], r['cos_margin'],
        r['N0_le'], r['X_le'], r['v2z2'], r['v4'], r['core'], r.get('W_lemma', float('nan')), r['final_X'], r['final_g']))

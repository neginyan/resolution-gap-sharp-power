"""Stage ER: the gap and its companions from the DEFINITION, for a state given as a list of terms
    rho(x) = sum_k exp(lc_k) N(x; m_k, S_k) exp(i kappa_k.(x - m_k))            (x = (v, w); S_k may be singular: point masses)
Independent of paper F's code: every term's observed density, score, Hessian and posterior are written in closed form
    T = S + sigma^2 I,  K = S T^-1,  C = S - S T^-1 S,   p_k(y) = e^{lc} N(y; m, T) exp(i kappa.K(y - m) - kappa.C.kappa/2),
    grad ln p_k = -T^-1 (y - m) + i K^T kappa,   posterior of term k: Gaussian, mean m + K(y - m) + i C kappa, covariance C.
Outputs: A = E[st_w^2], B = E[st_v^2] (st = sigma grad ln p), theta = E[st_v^2 phi]/B (phi = 1 - cos m_z, m_z the posterior mean of X_z),
K = E[(sigma^2 d_v d_w ln p + st_v st_w/2)^2], k_eff^2 = K/A, and the gap in two forms:
    g_lit = (1 - R)/sigma,  R = E[st_z E[X_p|Y] + st_p E[sin X_z|Y]]/(sigma (A + B))          (the literal definition, as in stage EQ's brute force)
    g_br  = (2A - E[st_p Delta_z]/sigma)/(sigma (A + B)),  Delta_z = E[sin X_z - X_z | Y]      (the same number without the cancellation 1 - R)
    g_ibp = (2A + E[d_p Delta_z])/(sigma (A + B))            (stage ES: integrated by parts analytically; usable on comb-type states too)
sin a - a is taken from its series for small |a|, so g_br keeps its digits for small sigma as long as the state is not much wider in z than
its v-information window (the s_v and s_w parts of E[st_p Delta_z] cancel by parts; for paper F's comb at sigma = 1e-24 that cancellation is 21 digits and this
code cannot be used there; at sigma = 1e-6 it is 5 digits and fine).  wv, ww: optional node weights (default: trapezoid).  Python 3.11 grammar."""
import numpy as np


ET_KEYS = ('Wzz2', 'Iz', 'cos_p2', 'sin_D_w', 'sin2_D2', 'S_p', 'M_s', 'p2', 'phi0_p2', 'A0w', 'N0', 'Nm', 'v2z2', 'v4', 'z4', 'D2')


def _sinm(a):
    """sin a - a (complex a), without cancellation for small |a|"""
    out = np.sin(a) - a; sm = np.abs(a) < 0.3
    if np.any(sm):
        b = a[sm]; b2 = b * b
        out[sm] = -b ** 3 / 6 * (1 - b2 / 20 * (1 - b2 / 42 * (1 - b2 / 72 * (1 - b2 / 110 * (1 - b2 / 156)))))
    return out


def gap_def(T, sig, vn, wn, wv=None, ww=None, max_entries=1.2e6, slices=False):
    s2 = sig * sig; pre = []
    for lc, m, S, kap in T:
        S = np.asarray(S, float); m = np.asarray(m, float); kap = np.asarray(kap, float)
        Tm = S + s2 * np.eye(2); Ti = np.linalg.inv(Tm); K = S @ Ti; Cc = s2 * K
        pre.append((complex(lc) - 0.5 * np.log(np.linalg.det(2 * np.pi * Tm)) - 0.5 * kap @ Cc @ kap, m, Ti, K, K.T @ kap, Cc @ kap, (Cc[0, 0] + 2 * Cc[0, 1] + Cc[1, 1]) / 2))
    def tw(x):                                   # trapezoid weights on non-uniform nodes
        w = np.zeros_like(x); w[1:] += np.diff(x) / 2; w[:-1] += np.diff(x) / 2; return w
    wv = tw(vn) if wv is None else np.asarray(wv, float); ww = tw(wn) if ww is None else np.asarray(ww, float)
    acc = dict(m=0.0, A=0.0, B=0.0, th=0.0, K=0.0, Rl=0.0, Dz=0.0, Xz=0.0, Xz2=0.0, Ni=0.0, h2=0.0, h2w=0.0, h2w2=0.0, bw=0.0, bw2=0.0, w1=0.0, w2=0.0, svw=0.0, h2z=0.0, bz=0.0, **{k_: 0.0 for k_ in ET_KEYS})
    SL = {k_: np.zeros(len(wn)) for k_ in ('q', 'qw', 'b', 'aw', 'bth')} if slices else None
    CPZ = np.array([-s2 * (p_[2][0, 0] - p_[2][1, 1]) / 2 for p_ in pre])    # e_p.C.e_z / sigma^2 = (K_vv - K_ww)/2 = -sigma^2 (T^-1_vv - T^-1_ww)/2 per term
    #   (K = I - sigma^2 T^-1; formed from T^-1 because K_vv - K_ww itself is below rounding for sigma = 1e-24)
    rows = max(1, int(max_entries // (len(pre) * len(wn))))
    for i0 in range(0, len(vn), rows):
        V, W = np.meshgrid(vn[i0:i0 + rows], wn, indexing='ij'); yv, yw = V.ravel(), W.ravel(); dA = np.outer(wv[i0:i0 + rows], ww).ravel(); n = len(yv)
        LP = np.empty((len(pre), n), complex); G0 = np.empty_like(LP); G1 = np.empty_like(LP); MZ = np.empty_like(LP); MP = np.empty_like(LP); CZ = np.empty(len(pre))
        for k, (l0, m, Ti, K, Ktk, Ck, cz) in enumerate(pre):
            dv, dw = yv - m[0], yw - m[1]
            q = Ti[0, 0] * dv * dv + 2 * Ti[0, 1] * dv * dw + Ti[1, 1] * dw * dw
            LP[k] = l0 - 0.5 * q + 1j * (Ktk[0] * dv + Ktk[1] * dw)
            G0[k] = -(Ti[0, 0] * dv + Ti[0, 1] * dw) + 1j * Ktk[0]; G1[k] = -(Ti[1, 0] * dv + Ti[1, 1] * dw) + 1j * Ktk[1]
            mv = m[0] + K[0, 0] * dv + K[0, 1] * dw + 1j * Ck[0]; mw = m[1] + K[1, 0] * dv + K[1, 1] * dw + 1j * Ck[1]
            MZ[k] = (mv + mw) / np.sqrt(2); MP[k] = (mv - mw) / np.sqrt(2); CZ[k] = cz
        sh = LP.real.max(0); Wk = np.exp(LP - sh[None, :]); P = Wk.sum(0).real; ok = P > 0
        if not np.all(ok): Wk = Wk[:, ok]; P = P[ok]; G0, G1, MZ, MP = G0[:, ok], G1[:, ok], MZ[:, ok], MP[:, ok]; sh = sh[ok]; dA = dA[ok]; LP = LP[:, ok]
        Rk = Wk / P[None, :]
        sv = (Rk * G0).sum(0).real; sw = (Rk * G1).sum(0).real
        Hvw = (Rk * (G0 * G1 - np.array([p_[2][0, 1] for p_ in pre])[:, None])).sum(0).real - sv * sw
        Hvv = (Rk * (G0 * G0 - np.array([p_[2][0, 0] for p_ in pre])[:, None])).sum(0).real - sv * sv
        Hww = (Rk * (G1 * G1 - np.array([p_[2][1, 1] for p_ in pre])[:, None])).sum(0).real - sw * sw
        mz = (Rk * MZ).sum(0).real; mp = (Rk * MP).sum(0).real
        ez = np.exp(-CZ / 2)[:, None]; sinz = ez * np.sin(MZ); Esin = (Rk * sinz).sum(0).real
        Dz = (Rk * (_sinm(MZ) + np.sin(MZ) * np.expm1(-CZ / 2)[:, None])).sum(0).real
        stv, stw = sig * sv, sig * sw; stz, stp = (stv + stw) / np.sqrt(2), (stv - stw) / np.sqrt(2)
        pw = np.exp(sh) * P * dA
        acc['m'] += pw.sum(); acc['A'] += np.sum(pw * stw ** 2); acc['B'] += np.sum(pw * stv ** 2); acc['th'] += np.sum(pw * stv ** 2 * (2 * np.sin(mz / 2) ** 2))
        acc['K'] += np.sum(pw * (s2 * Hvw + 0.5 * stv * stw) ** 2); acc['Rl'] += np.sum(pw * (stz * mp + stp * Esin)); acc['Dz'] += np.sum(pw * stp * Dz)
        acc['Xz'] += np.sum(pw * mz); acc['Xz2'] += np.sum(pw * mz * mz)
        # stage ES: the v-curvature of sqrt(rho): 4 sigma^4 (d_v^2 sqrt(rho))^2/rho = Dvv^2, Dvv = sigma^2 (d_v^2 ln rho + s_v^2/2); w-moments
        ywc = yw[ok] if not np.all(ok) else yw; Dvv = s2 * (Hvv + 0.5 * sv * sv)
        acc['h2'] += np.sum(pw * Dvv ** 2); acc['h2w'] += np.sum(pw * Dvv ** 2 * ywc); acc['h2w2'] += np.sum(pw * Dvv ** 2 * ywc ** 2)
        acc['bw'] += np.sum(pw * stv ** 2 * ywc); acc['bw2'] += np.sum(pw * stv ** 2 * ywc ** 2); acc['w1'] += np.sum(pw * ywc); acc['w2'] += np.sum(pw * ywc ** 2); acc['svw'] += np.sum(pw * stv * stw)
        # stage ET: the sheared transposed Heisenberg on lines z = const (weights sin y_z, cos y_z; D_pp = sigma^2 (d_p^2 ln rho + s_p^2/2))
        yvc0 = yv[ok] if not np.all(ok) else yv; yz0 = (yvc0 + ywc) / np.sqrt(2); sy, cy = np.sin(yz0), np.cos(yz0); phi0 = 2 * np.sin(yz0 / 2) ** 2; phim = 2 * np.sin(mz / 2) ** 2
        Dpp = s2 * (0.5 * (Hvv + Hww) - Hvw + 0.25 * (sv - sw) ** 2); stz_ = (stv + stw) / np.sqrt(2); stp_ = (stv - stw) / np.sqrt(2)
        for k_, v_ in (('cos_p2', cy * stp_ ** 2), ('sin_D_w', sy * Dpp * stw), ('sin2_D2', sy * sy * Dpp ** 2), ('S_p', sy * sy * stp_ ** 2), ('M_s', sy * sy), ('p2', stp_ ** 2),
                       ('phi0_p2', phi0 * stp_ ** 2), ('A0w', stw ** 2 * (1 - 0.25 * phi0)), ('N0', 0.5 * stv ** 2 * phi0), ('Nm', 0.5 * stv ** 2 * phim), ('v2z2', stv ** 2 * stz_ ** 2),
                       ('v4', stv ** 4), ('z4', stz_ ** 4), ('D2', Dpp ** 2), ('Wzz2', (s2 * (0.5 * (Hvv + Hww) + Hvw) + stz_ ** 2) ** 2), ('Iz', stz_ ** 2)):
            acc[k_] += np.sum(pw * v_)
        yvc = yv[ok] if not np.all(ok) else yv; ze = yvc + ywc; acc['h2z'] += np.sum(pw * Dvv ** 2 * ze ** 2); acc['bz'] += np.sum(pw * stv ** 2 * ze ** 2)      # weight zeta = v + w (the pendulum's)
        # the same numerator after integration by parts:  -E[st_p Delta_z]/sigma = E[d_p Delta_z],  d_p Delta_z = Cov(sin X_z - X_z, X_p | y)/sigma^2
        #   = sum_k r_k (g_kp - s_p)(F_k - F_0) + sum_k r_k (K_vv - K_ww)_k/2 (exp(-c_k/2) cos a_kz - 1),   F = E_k[sin X_z - X_z], F_0 = sin y_z - y_z,
        # with a_kz = y_z + sigma^2 g_kz, so that F_k - F_0 is formed without cancellation.
        yz = (yv + yw) / np.sqrt(2); 
        if not np.all(ok): yz = yz[ok]
        dl = s2 * (G0 + G1) / np.sqrt(2); em = np.expm1(-CZ / 2)[:, None]; ee = np.exp(-CZ / 2)[:, None]
        dF = np.sin(yz)[None, :] * (em * np.cos(dl) - 2 * np.sin(dl / 2) ** 2) + (-2 * np.sin(yz / 2) ** 2)[None, :] * np.sin(dl) * ee + (np.sin(dl) * em + _sinm(dl))
        gp = (G0 - G1) / np.sqrt(2); spt = (sv - sw) / np.sqrt(2)
        dD = (Rk * ((gp - spt[None, :]) * dF + CPZ[:, None] * (em * np.cos(MZ) - 2 * np.sin(MZ / 2) ** 2))).sum(0).real
        acc['Ni'] += np.sum(pw * dD)
        if slices:
            if not np.all(ok): raise ValueError('slices need a positive density on all nodes')
            nvc = len(vn[i0:i0 + rows]); sh2 = lambda a_: a_.reshape(nvc, len(wn)).sum(0)
            pv = np.exp(sh) * P * np.repeat(wv[i0:i0 + rows], len(wn))             # density x v-weight
            SL['q'] += sh2(pv); SL['qw'] += sh2(pv * sw); SL['b'] += sh2(pv * stv ** 2); SL['aw'] += sh2(pv * stw ** 2); SL['bth'] += sh2(pv * stv ** 2 * (2 * np.sin(mz / 2) ** 2))
    M = acc['m']; A, B, th, K = acc['A'] / M, acc['B'] / M, acc['th'] / M, acc['K'] / M
    R = acc['Rl'] / M / (sig * (A + B))
    c = acc['bw'] / acc['B']; ThW = acc['bw2'] / acc['B'] - c * c; m2 = (acc['w2'] - 2 * c * acc['w1']) / M + c * c
    ES = {'c_w': float(c), 'Theta_w': float(ThW), 'm2_w': float(m2), 'k_vv2': float(acc['h2'] / acc['B']), 'E_w2_Dvv2': float((acc['h2w2'] - 2 * c * acc['h2w'] + c * c * acc['h2']) / M),
          'C_vw': float(acc['svw'] / M), 'E_zeta2_Dvv2': float(acc['h2z'] / M), 'Theta_zeta': float(acc['bz'] / acc['B'])}
    return {'mass': float(M), 'A': float(A), 'B': float(B), 'theta': float(th / B), 'K': float(K), 'k_eff2': float(K / A), 'g_lit': float((1 - R) / sig),
            'g_br': float((2 * A - acc['Dz'] / M / sig) / (sig * (A + B))), 'g_ibp': float((2 * A + acc['Ni'] / M) / (sig * (A + B))),
            'branch_a_plus_ap': float((2 * A + 0.5 * th) / (sig * (A + B))), 'slices': ({k_: v_ / M for k_, v_ in SL.items()} if slices else None), 'ES': ES, 'ET': {k_: float(acc[k_] / M) for k_ in ET_KEYS}}

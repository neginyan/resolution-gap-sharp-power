"""Stage ET: summary of every measured state (results/et_states_*.json): the largest ratio of each step (<= 1 means the inequality holds),
the smallest final ratios (>= 1 means the bound holds), the power checks, and the states whose quadrature is not good enough to test an identity
(I_T_abs > 1e-2: listed and left out of the inequality tests)."""
import os, sys, json, math, glob
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), 'results')
STEPS_MAX = ['a_T', 'b_T', 'Sp_le_4N0_plus_A', 'ASp_le_4X2_3', 'phi0p2_le_2X', 'N0_le', 'X_le', 'v2z2', 'v4', 'z4', 'core', 'W_lemma']
POWER = ['a_T_wrong4', 'b_T_half_wrong', 'W_lemma_wrong_no_plus1', 'X_over_M']


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, 'et_states_*.json'))):
        for r in json.load(open(f)): r['group'] = os.path.basename(f)[10:-5]; rows.append(r)
    return rows


def main(verbose=True):
    rows = load(); good = [r for r in rows if r['I_T_abs'] <= 1e-2]; bad = [r for r in rows if r['I_T_abs'] > 1e-2]
    fin = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)
    out = {'n_states': len(rows), 'n_quadrature_ok': len(good), 'quadrature_limited': [(r['state'], r['I_T_abs']) for r in bad], 'max_I_T_abs_ok': max(r['I_T_abs'] for r in good)}
    for k in STEPS_MAX:
        v = [(r[k], r['state']) for r in good if fin(r.get(k))]; m = max(v) if v else (float('nan'), '')
        out['max_' + k] = {'value': m[0], 'state': m[1], 'n': len(v)}
    v = [(r['cos_margin'], r['state']) for r in good if fin(r.get('cos_margin'))]; out['min_cos_margin'] = {'value': min(v)[0], 'state': min(v)[1], 'n': len(v)}
    for k in ('final_X', 'final_g'):
        v = [(r[k], r['state']) for r in good if fin(r.get(k))]; out['min_' + k] = {'value': min(v)[0], 'state': min(v)[1], 'n': len(v)}
    for k in POWER:
        v = [r[k] for r in good if fin(r.get(k))]; out['power_' + k] = {'max': max(v) if v else None, 'n_above_1': sum(1 for x in v if x > 1), 'n': len(v)}
    inO = [r for r in good if r['in_O']]
    out['inside_O'] = {'n': len(inO), 'max_X_over_sigma2': max((r['X'] / r['sigma'] ** 2 for r in inO), default=None), 'C_X': 243.0803,
                       'max_abs_E2R_over_X': max((abs(r['E2R_over_X']) for r in inO if fin(r.get('E2R_over_X'))), default=None),
                       'max_B_over_sigma_sqrt_l': max((r['B'] / (r['sigma'] * math.sqrt(math.log(1 / r['sigma']))) for r in inO), default=None)}
    out['outside_O_min_g_over_halfM'] = min((r['g'] / (0.5 * r['M'] / (r['sigma'] * r['J'])) for r in good if not r['in_O']), default=None)
    out['E2R_over_X_all'] = {'min': min((r['E2R_over_X'] for r in good if fin(r.get('E2R_over_X'))), default=None), 'max': max((r['E2R_over_X'] for r in good if fin(r.get('E2R_over_X'))), default=None)}
    if verbose:
        for k, v in out.items():
            if k != 'quadrature_limited': print('%-32s %s' % (k, v))
        print('quadrature-limited states (left out):', len(bad))
    json.dump(out, open(os.path.join(RES, 'et_summary.json'), 'w'), indent=1, default=float)
    return out


if __name__ == '__main__': main()

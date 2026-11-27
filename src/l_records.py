"""Paper L, Sec. VIII (Independent verification): the summary of the stored records.
Reads lab/results/: the 334 two-dimensional states of lab stage ET (et_states_*.json; key 'X' is the main term Gamma of the paper),
the point-mass evaluator and the two-code comparison of lab stage EU (eu_brute2d.json, eu_twocodes.json), and the one-dimensional checks
(eu_lnw.json: 120 Gaussian mixtures; et_lnw.json: 260 measures).  Writes results/l_records.json.  Every ratio is written so that <= 1 means
the inequality holds.  States whose quadrature defect in the identity (I_T) exceeds 1e-2 are listed and left out (criterion of Sec. VIII).
    python src/l_records.py"""
import os, sys, json, math, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); LAB = os.path.join(ROOT, 'lab', 'results')
OUT = os.path.join(ROOT, 'results', 'l_records.json')
STEPS_MAX = ['a_T', 'b_T', 'Sp_le_4N0_plus_A', 'ASp_le_4X2_3', 'phi0p2_le_2X', 'N0_le', 'X_le', 'v2z2', 'v4', 'z4', 'core', 'W_lemma']
POWER = ['a_T_wrong4', 'b_T_half_wrong', 'W_lemma_wrong_no_plus1', 'X_over_M']
FAMILY = {'V': 'valleys and walls', 'W': 'several wells', 'Q': 'adversarial (earlier searches)', 'R': "comb and ripple states of Ref. F", 'E': 'periodic window records', 'O': 'built inside O'}
fin = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(LAB, 'et_states_*.json'))):
        for r in json.load(open(f)): r['group'] = os.path.basename(f)[10:-5]; rows.append(r)
    return rows


def main(verbose=True):
    rows = load(); good = [r for r in rows if r['I_T_abs'] <= 1e-2]; bad = [r for r in rows if r['I_T_abs'] > 1e-2]
    out = {'n_states': len(rows), 'per_family': dict(collections.Counter(r['group'] for r in rows)), 'n_used': len(good),
           'excluded': {'n': len(bad), 'per_family': dict(collections.Counter(r['group'] for r in bad)), 'criterion': 'I_T defect |lhs - rhs|/(sigma E[st_p^2]) > 1e-2',
                        'states': [(r['group'], r['state'], r['I_T_abs']) for r in bad]},
           'max_I_T_defect_used': max(r['I_T_abs'] for r in good), 'n_I_T_below_1e-6': sum(1 for r in good if r['I_T_abs'] < 1e-6),
           'sigma_range': [min(r['sigma'] for r in rows), max(r['sigma'] for r in rows)]}
    for k in STEPS_MAX:
        v = [(r[k], r['state']) for r in good if fin(r.get(k))]; m = max(v)
        out['max_' + k] = {'value': m[0], 'state': m[1], 'n': len(v)}
    out['a_T_comb_1e-24'] = [r['a_T'] for r in good if r['state'] == 'R S1 paper F comb 1e-24'][0]
    v = [(r['cos_margin'], r['state']) for r in good if fin(r.get('cos_margin'))]; out['min_cos_margin'] = {'value': min(v)[0], 'state': min(v)[1], 'n': len(v)}
    for k in ('final_X', 'final_g'):
        v = sorted((r[k], r['state']) for r in good if fin(r.get(k))); out['min_' + k] = {'value': v[0][0], 'state': v[0][1], 'n': len(v), 'next': v[1:6]}
    out['final_g_V_range'] = [min(r['final_g'] for r in good if r['group'] == 'V'), max(r['final_g'] for r in good if r['group'] == 'V')]
    comb = [r for r in good if r['state'] == 'R S1 paper F comb 1e-24'][0]; out['comb_1e-24'] = {'g': comb['g'], 'sigma': comb['sigma']}
    for k in POWER:
        v = [r[k] for r in good if fin(r.get(k))]; out['power_' + k] = {'max': max(v), 'n_above_1': sum(1 for x in v if x > 1), 'n': len(v)}
    inO = [r for r in good if r['in_O']]; outO = [r for r in good if not r['in_O']]
    out['inside_O'] = {'n': len(inO), 'max_Gamma_over_sigma2': max(r['X'] / r['sigma'] ** 2 for r in inO),
                       'max_abs_E2R_over_Gamma': max(abs(r['E2R_over_X']) for r in inO if fin(r.get('E2R_over_X'))),
                       'max_B_over_sigma_sqrt_l': max(r['B'] / (r['sigma'] * math.sqrt(math.log(1 / r['sigma']))) for r in inO),
                       'sigmas': sorted(set(r['sigma'] for r in inO))}
    out['outside_O'] = {'n': len(outO), 'min_g_over_halfM_bound': min(r['g'] / (0.5 * r['M'] / (r['sigma'] * r['J'])) for r in outO)}
    e = [r['E2R_over_X'] for r in good if fin(r.get('E2R_over_X'))]; out['E2R_over_Gamma_all'] = {'min': min(e), 'max': max(e), 'n': len(e)}
    # lab stage EU: the point-mass evaluator and the two codes
    b = json.load(open(os.path.join(LAB, 'eu_brute2d.json'))); keys = ['a_T', 'b_T', 'E1', 'E2_', 'E3', 'N0_le', 'X_le', 'ET_W', 'Rprime_bound', 'E2_bound', 'AplusN0_le_X', 'Iz_le_J']
    out['points'] = {'n': len(b), 'sigmas': sorted(set(r['sigma'] for r in b)), 'max_I_T': max(r['I_T'] for r in b), 'all_steps_hold': all(r[k] <= 1 + 1e-9 for r in b for k in keys),
                     'max': {k: max(r[k] for r in b) for k in keys}, 'max_W_wrong_no_plus1': max(r['ET_W_wrong_no_plus1'] for r in b)}
    t = json.load(open(os.path.join(LAB, 'eu_twocodes.json'))); rel = [max(r['rel'].values()) for r in t['rows']]
    sym = [r for r in t['rows'] if r['state'].startswith('two wells')]
    rest = [v for r in t['rows'] for k, v in r['rel'].items() if not (r in sym and k in ('cos_p2', 'sin_D_w'))]
    out['two_codes'] = {'n': len(rel), 'worst': max(rel), 'worst_except_symmetric_zero': max(rest), 'symmetric_two_well_zero_quantities': [(r['rel']['cos_p2'], r['rel']['sin_D_w']) for r in sym]}
    l = json.load(open(os.path.join(LAB, 'eu_lnw.json')))['summary']; out['lnw_mixtures'] = l
    m = json.load(open(os.path.join(LAB, 'et_lnw.json')))
    out['lnw_measures'] = {'n': len(m), 'per_kind': {k: v for k, v in collections.Counter(r['kind'] if not r['kind'].startswith('ES enemy') else 'adversarial' for r in m).items()},
                           'min_t2_lnJ_second': min(r['min_scaled_second_derivative_lnJ'] for r in m)}
    json.dump(out, open(OUT, 'w'), indent=1, default=float)
    if verbose:
        for k, v in out.items():
            if k != 'excluded': print('%-26s %s' % (k, str(v)[:160]))
        print('excluded:', out['excluded']['n'], out['excluded']['per_family'])
    return out


if __name__ == '__main__': main()

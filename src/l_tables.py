"""Paper L -- writes the table of Appendix D (paper/sections/D_table.tex, or the path given) from results/l_constants.json.
    python src/l_tables.py [out.tex]"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'paper', 'sections', 'D_table.tex')
SIDE = {'le': r'$\le$', 'ge': r'$\ge$', 'eq': r'$=$', 'lt': r'$<$', 'gt': r'$>$', 'true': 'holds'}
ORDER = ['threshold', 'numerator', 'expansion', 'main term', 'outside', 'inside', 'theorem 1', 'comparison', 'variant']
NAME = {'numerator': r'Numerator (Lemma~\ref{lem:numerator})', 'threshold': r'Threshold (Lemma~\ref{lem:threshold})', 'expansion': r'Expansion at the observed point (Lemma~\ref{lem:EGD})',
        'main term': r'Main term (Theorem~\ref{thm:mainterm})', 'outside': r'Outside $\mathcal O$ (Lemma~\ref{lem:XM})', 'inside': r'Inside $\mathcal O$ (Sec.~\ref{sec:inside})',
        'theorem 1': r'Theorem~\ref{thm:main}', 'comparison': r'Numbers quoted in the text', 'variant': r'A variant that is not used (Theorem~\ref{thm:small} with $J_0=1.9\times10^{-8}$)'}


def tex(s):
    rep = [('\\', r'\textbackslash{}'), ('_', r'\_'), ('^', r'\^{}'), ('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('<=', r'$\le$'), ('>=', r'$\ge$'), ('~', r'$\sim$'), ('<', r'$<$'), ('>', r'$>$'), ('|', r'$|$')]
    for a, b in rep: s = s.replace(a, b)
    return s


def short(x):
    if x is None: return ''
    lo, hi = x
    f = lambda v: ('%.10g' % float(v))
    return f(lo) if f(lo) == f(hi) else '[%s, %s]' % (f(lo), f(hi))


def main():
    d = json.load(open(os.path.join(ROOT, 'results', 'l_constants.json')))
    rows = sorted([c for c in d['claims'] if c['section'] != 'variant'], key=lambda c: ORDER.index(c['section']))
    CAP = (r'The explicit constants of the proof, recomputed in outward-rounded interval arithmetic (60 decimal digits; \texttt{src/l\_constants.py}).'
           r' Each row gives the exact expression, the enclosure of its value (shown to ten digits; both ends agree to that precision unless an interval is shown), and the relation to the printed value that is used in the text.'
           r' All %d claims hold. The table continues as Table~\ref{tab:constants2}.' % len(rows))
    CAP2 = r'The explicit constants of the proof (continued from Table~\ref{tab:constants}).'
    HEAD = [r'\footnotesize', r'\begin{ruledtabular}', r'\begin{tabular}{p{0.56\textwidth}p{0.2\textwidth}p{0.16\textwidth}}', r'claim & enclosure & printed value\\', r'\hline']
    TAIL = [r'\end{tabular}', r'\end{ruledtabular}', r'\end{table*}']
    L = [r'\begin{table*}[p]', r'\caption{%s}' % CAP, r'\label{tab:constants}'] + HEAD
    cur = None
    for c in rows:
        if c['section'] != cur:
            cur = c['section']
            if cur == 'inside':  # second page of the table
                L += TAIL + [r'\begin{table*}[p]', r'\caption{%s}' % CAP2, r'\label{tab:constants2}'] + HEAD
            L.append(r'\multicolumn{3}{l}{\emph{%s}}\\' % NAME[cur])
        pr = '' if c['side'] == 'true' else SIDE[c['side']] + ' ' + c['printed']
        if c['side'] == 'true': pr = 'holds'
        t = tex(c['claim']).replace('Gamma', r'$\Gamma$').replace('Ref. F', r'Ref.~\cite{F}').replace('Ref. K', r'Ref.~\cite{K}')
        L.append(r'%s & %s & %s\\' % (t, short(c['enclosure']), pr))
    L += TAIL
    open(OUT, 'w').write('\n'.join(L) + '\n'); print('wrote', OUT, len(rows), 'rows')


if __name__ == '__main__': main()

# resolution-gap-sharp-power

**The sharp logarithmic lower bound on the resolution gap of the arrow of time for every state**

Code, stored records, interval-arithmetic checks and a verification script for the paper by Taishi Namba (2026).

**Paper:** T. Namba, *The sharp logarithmic lower bound on the resolution gap of the arrow of time for every state*, preprint, Zenodo (2026), [doi:10.5281/zenodo.24585504](https://doi.org/10.5281/zenodo.24585504) (all versions).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24585504.svg)](https://doi.org/10.5281/zenodo.24585504)
[![verify](https://github.com/neginyan/resolution-gap-sharp-power/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/resolution-gap-sharp-power/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <img src="docs/overview.png" width="620" alt="The resolution gap g against the blur sharpness ℓ = ln(1/σ), on log scales. The lower bound proved here for every state and the comb states of Paper F both fall with slope −1/2, so the rate is fixed from both sides; the previous bound for every state fell as ℓ^(−5/4).">
</p>

## The result in brief

An observer sees a state of the pendulum near its upper equilibrium through Gaussian noise of width σ; the resolution gap g measures how much of the true expansion rate the blurred description loses. The logarithmic law g ≥ c′/√(ℓ + C′), ℓ = ln(1/σ), was conjectured in [Paper E](https://doi.org/10.5281/zenodo.23617342). **This paper proves it for every state, with the sharp power ℓ<sup>−1/2</sup> and explicit constants.**

- **Theorem 1.** Assume only a finite first moment, E|X| < ∞, and the confinement of the problem, Var(X_z) ≤ π². With c′ = 0.02106 and C′ = 2.990:
  (a) for 0 < σ ≤ 10⁻² and every state with M ≥ 112σ², g ≥ c′/√(ℓ + C′);
  (b) for 0 < σ ≤ 2.3×10⁻⁸ and every state, g ≥ c′/√(ℓ + C′).
- **The power is optimal.** Along the comb states of [Paper F](https://doi.org/10.5281/zenodo.23746971), g√ℓ → 1.
- **The idea.** On the lines on which the position of the pendulum is fixed, the blur is again a one-dimensional Gaussian blur of width σ. Crossing these lines along the stable direction gives the sheared transposed Heisenberg inequality σ²(E[cos Y_z s̃_p²])² ≤ (8/(1−τ)) A S_p ln(μ_s/(τS_p)), and the curvature on each line is controlled by the log-convexity of the one-dimensional Fisher information along the heat flow (Ledoux, Nair and Wang).
- **Self-contained.** The lemmas taken from earlier papers are proved again in the appendices, and the log-convexity is proved in the form used.
- **Every constant by interval arithmetic.** 55 claims in outward-rounded 60-digit decimal interval arithmetic, including the bracket of Theorem 17 (margin 0.000580 with rounded inputs) and the range σ ≤ 2.3×10⁻⁸.
- **Independent verification.** Every step evaluated on 298 recorded two-dimensional states (36 further states left out by a stated quadrature criterion), on 40 point-mass states with a separate code, and on 380 one-dimensional measures. The smallest ratio of g to the bound is 61.2.

## Verify

```bash
pip install -r requirements.txt
python verification/quick.py          # a few seconds; no other repository needed
```

`quick.py` reruns the interval arithmetic and regenerates the tables of App. D, recomputes the constants, the bracket and the range independently in double precision, checks the identities of App. B on Gaussian mixtures, evaluates every step on representative point-mass states with the independent evaluator, summarizes the stored records of Sec. VIII again, and checks every number printed in the text (`verification/text_numbers.py`: 136 numbers, each computed, a parameter of the proof, or quoted; seven deliberately wrong values are rejected).

## What is where

| result | script → results |
|---|---|
| every explicit constant (App. D) | `src/l_constants.py` (with `src/iv.py`) → `results/l_constants.json`; table: `src/l_tables.py` → `paper/sections/D_table.tex` |
| the records of Sec. VIII | `src/l_records.py` → `results/l_records.json` (reads `lab/results/`) |
| the independent point-mass evaluator | `src/l_points.py` |
| the one-dimensional identities (App. B) | `src/l_lnw.py` |
| the printed numbers | `verification/text_numbers.py` → `results/l_text_numbers.json` |
| the code that produced the records | `lab/src/` (see `lab/README.md`) |

| folder | content |
|---|---|
| `paper/` | LaTeX source (REVTeX 4.2) and the PDF of the paper |
| `src/` | the code of the verification (Python 3, NumPy, SciPy) |
| `results/` | the outputs of the verification |
| `lab/` | the working code and the stored records of the lab stages behind the paper |
| `verification/` | `quick.py`, `text_numbers.py` |

## Related work by the author

- T. Namba, *Is the resolution gap of the arrow of time uniform?*, Zenodo (2026), [doi:10.5281/zenodo.23617342](https://doi.org/10.5281/zenodo.23617342) (paper E).
- T. Namba, *How fine can a hidden ripple be? A two-sided logarithmic law for the resolution gap of the arrow of time*, Zenodo (2026), [doi:10.5281/zenodo.23746971](https://doi.org/10.5281/zenodo.23746971) (paper F; code [resolution-gap-two-sided](https://github.com/neginyan/resolution-gap-two-sided)).
- T. Namba, *Beyond few harmonics: the lower side of the logarithmic law of the resolution gap for windows with a weak ripple*, Zenodo (2026), [doi:10.5281/zenodo.23932698](https://doi.org/10.5281/zenodo.23932698) (paper H).
- T. Namba, *Wherever the observer focuses: the lower side of the logarithmic law of the resolution gap at every focus and every resolution*, Zenodo (2026), [doi:10.5281/zenodo.24371172](https://doi.org/10.5281/zenodo.24371172) (paper I).
- T. Namba, *Wherever the observer focuses, whatever the ripple: the lower side of the logarithmic law of the resolution gap for every window of the class*, Zenodo (2026), [doi:10.5281/zenodo.24418628](https://doi.org/10.5281/zenodo.24418628) (paper J).
- T. Namba, *Every state keeps its arrow: an unconditional lower bound on the resolution gap of the arrow of time*, Zenodo (2026), [doi:10.5281/zenodo.24531663](https://doi.org/10.5281/zenodo.24531663) (paper K; code [resolution-gap-every-state](https://github.com/neginyan/resolution-gap-every-state)).

Papers E, F, H, I, J and K and their repositories are not changed by this work.

## Use of AI assistants

The study was carried out with AI assistants (Anthropic Claude, Google Gemini and OpenAI ChatGPT). Their roles are described in the acknowledgments of the paper. The author directed the research and takes full responsibility for it.

## Citation

Please cite the paper ([doi:10.5281/zenodo.24585504](https://doi.org/10.5281/zenodo.24585504)) and this repository ([doi:10.5281/zenodo.24585315](https://doi.org/10.5281/zenodo.24585315)); see `CITATION.cff`.

## License

MIT © 2026 Taishi Namba

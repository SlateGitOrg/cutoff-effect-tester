# cutoff-effect-tester

[![CI](https://github.com/SlateGitOrg/cutoff-effect-tester/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/cutoff-effect-tester/actions/workflows/ci.yml)

![cutoff-effect-tester](assets/hero.png)

cutoff-effect-tester estimates whether a merit scholarship awarded at an admission index of 80 raises second-year retention, using a fuzzy local-linear regression discontinuity at an Imbens-Kalyanaraman bandwidth. It runs a McCrary density test first and treats it as a gate: when borderline scores look nudged across the cutoff, the naive estimate is withheld and a donut estimate is reported instead. The package, three Jupyter notebooks and the test suite all run on a seeded synthetic generator with a known +8 point effect. All data in this repository is synthetic.

## The problem

A university's institutional research office is asked each budget cycle whether its merit scholarship, awarded to admitted students with an admission index of 80 or more, keeps them enrolled into the second year. Comparing recipients with non-recipients mixes the award with ability, so the defensible design compares students just either side of the cutoff.

That design breaks silently when application readers round borderline files up. The students just above 80 are then no longer comparable to those just below, and a naive discontinuity reports an effect the scholarship did not cause. In the 2024 cohort of this repository the naive estimate is biased upward by about four percentage points; the report refuses to print it.

## How it works

```mermaid
flowchart TD
    A["Seeded cohort<br/>20,000 admitted students"] --> B{"McCrary density test<br/>reject at 1%?"}
    B -- "no" --> C["IK bandwidth<br/>MSE-optimal h"]
    C --> D["Fuzzy local-linear estimate<br/>reduced form / first stage"]
    B -- "yes" --> E["Naive estimate WITHHELD<br/>donut design, d = 2"]
    E --> C2["IK bandwidth on the<br/>donut-trimmed sample"]
    C2 --> D2["Fuzzy local-linear estimate<br/>outside the donut"]
    D --> F["Covariate balance<br/>placebo cutoffs<br/>bandwidth sweep"]
    D2 --> F
    F --> G["Verdict"]
```

| Module | Responsibility |
| --- | --- |
| `simulate.py` | Cohort generator: admission index, award, retention, four predetermined covariates, optional nudging, known effect |
| `rd.py` | Weighted local-linear fits (triangular, uniform, Epanechnikov), sharp and fuzzy estimates, HC1 and delta-method standard errors, donut |
| `bandwidth.py` | Imbens-Kalyanaraman (2012) bandwidth, step by step, sharp and fuzzy selectors |
| `density.py` | McCrary (2008) density test |
| `falsify.py` | Covariate balance, one-sided placebo cutoffs, bandwidth sweep from 0.5h to 2h |
| `report.py`, `cli.py` | The gate, the verdict and the `report` command |
| `study.py` | Replicated simulation studies of bias and coverage |
| `plots.py` | Binned-means RD plot and density plot |

The generator draws an admission index from Normal(74, 9), clipped to [45, 100] and rounded to two decimals. Take-up of the award is 0.85 at or above 80 and 0.04 below (appeals), so the first-stage jump is 0.81. Retention is smooth in the index (about 0.70 at the cutoff), depends on essay rating and small covariate effects, and the award adds exactly +0.08. In the 2024 cohort, students whose underlying index is in [78, 80) move to [80, 81.5) with probability 0.8 when their essay rating is 4 or 5 and 0.05 otherwise.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cutoff-effect-tester report --year 2023
cutoff-effect-tester report --year 2024 --seed 2024

pytest -q
```

The notebooks are committed without outputs. Open them in any Jupyter front end (for example `pip install jupyterlab` and `jupyter lab notebooks/`); each one ends with a cell tagged `summary` that prints one JSON object.

## Example output

`cutoff-effect-tester report --year 2023`:

```text
cutoff-effect-tester report: 2023 cohort (seed 2023, n = 20000)

Density test (McCrary 2008)
  theta = -0.008 (se 0.051), p = 0.882  [bin width 0.13, h = 5.10]
  gate at 1%: pass

Fuzzy local-linear design (triangular kernel, no donut)
  IK bandwidth     h = 9.52
  first stage      +0.815 (se 0.011)
  reduced form     +0.075 (se 0.017)
  LATE             +0.092  95% CI [+0.053, +0.132]

Covariate balance (jump at the cutoff)
  hs_gpa        -0.011 (se 0.014), p = 0.424
  pell          +0.028 (se 0.016), p = 0.070
  first_gen     -0.021 (se 0.016), p = 0.195
  essay_rating  +0.075 (se 0.046), p = 0.104

Placebo cutoffs (one side of the real cutoff only)
  at 70: +0.012 (se 0.023), p = 0.616
  at 88: -0.010 (se 0.036), p = 0.790

Bandwidth sweep (fuzzy LATE)
  0.50h =  4.76: +0.121 [+0.067, +0.175]
  0.75h =  7.14: +0.095 [+0.050, +0.140]
  1.00h =  9.52: +0.092 [+0.053, +0.132]
  1.25h = 11.90: +0.096 [+0.060, +0.132]
  1.50h = 14.28: +0.098 [+0.065, +0.132]
  2.00h = 19.04: +0.095 [+0.064, +0.126]

Verdict: PASS: no sorting at the cutoff; balance and placebo checks clear
```

`cutoff-effect-tester report --year 2024`:

```text
cutoff-effect-tester report: 2024 cohort (seed 2024, n = 20000)

Density test (McCrary 2008)
  theta = +1.017 (se 0.066), p = 1.30e-53  [bin width 0.12, h = 3.78]
  gate at 1%: REJECT

Naive fuzzy LATE: WITHHELD
Donut design (|index - 80| < 2 excluded)
  IK bandwidth     h = 13.57
  first stage      +0.812 (se 0.017)
  reduced form     +0.071 (se 0.022)
  LATE             +0.088  95% CI [+0.035, +0.140]

Covariate balance (jump at the cutoff) after the donut
  hs_gpa        -0.014 (se 0.026), p = 0.587
  pell          -0.013 (se 0.022), p = 0.559
  first_gen     -0.011 (se 0.025), p = 0.662
  essay_rating  +0.002 (se 0.072), p = 0.976
Same check on the full sample (diagnostic)
  hs_gpa        -0.007 (se 0.015), p = 0.610
  pell          +0.027 (se 0.016), p = 0.100
  first_gen     +0.001 (se 0.016), p = 0.943
  essay_rating  +1.173 (se 0.067), p = 7.05e-68

Placebo cutoffs (one side of the real cutoff only)
  at 70: -0.004 (se 0.019), p = 0.826
  at 88: +0.039 (se 0.026), p = 0.139

Bandwidth sweep (fuzzy LATE)
  0.50h =  6.78: +0.059 [-0.043, +0.162]
  0.75h = 10.18: +0.078 [+0.012, +0.144]
  1.00h = 13.57: +0.088 [+0.035, +0.140]
  1.25h = 16.96: +0.095 [+0.049, +0.140]
  1.50h = 20.35: +0.094 [+0.052, +0.135]
  2.00h = 27.14: +0.092 [+0.054, +0.130]

Verdict: NAIVE ESTIMATE WITHHELD: the density test rejects at 1%; reporting the donut estimate (d = 2)
```

Simulation study on the same generator (notebook 03): 100 clean cohorts give a mean LATE bias of +0.0016 and 96% coverage of the 95% interval around the true +0.08 (standard deviation of the estimates 0.020, mean reported standard error 0.019). On 20 nudged cohorts the naive estimate averages +0.120 with 40% coverage, and the donut estimate averages +0.097 with 100% coverage.

## Design decisions

- **Local linear at an MSE-optimal bandwidth, not a global polynomial.** High-order global fits put weight on students far from the cutoff and can produce a spurious jump. The cost is a bandwidth choice; the report prints a sweep from 0.5h to 2h so a reader can see how much the answer depends on it.
- **Fuzzy Wald ratio with a delta-method standard error.** 15% of eligible students decline and a few below the cutoff win on appeal, so the award is not a deterministic function of the index. The reduced-form and first-stage jumps are estimated with the same weights, and their covariance enters the ratio's variance.
- **The density test is a gate, not a footnote.** When it rejects at 1%, `report` prints `Naive fuzzy LATE: WITHHELD` and reports a donut design that excludes everyone within two points of 80, which covers [78, 82) and so the whole range nudged scores moved across. The donut estimate is noisier (wider interval) and extrapolates across the gap, which is acceptable because retention is smooth in the index.
- **The bandwidth follows the paper's steps, with the fuzzy selector for the fuzzy design.** Second derivatives come from a local quadratic inside the pilot window `h2` on each side, with `h2` set from a global cubic's third derivative. The report's bandwidth is the section 4.4 fuzzy selector (`ik_bandwidth_fuzzy`): the same steps run on `y - tau * d`, with `tau` a pilot fuzzy estimate, so it uses the take-up jump rather than the sharp-design bandwidth for retention alone. Because the generator's retention curve is smooth, its true curvature jump is zero and the bandwidth is mostly the regularisation term; pooling four cohorts then does not shrink it by 4^(-1/5) = 0.758 (it is noisy and about 1.1 times larger in the eight-group check). The 0.65-0.85 shrinkage is verified on an outcome with a real curvature break, in `tests/test_bandwidth.py`; on the generator outcome only finiteness and range are asserted.
- **Bins in the density test snap to the data grid.** The index is recorded to two decimals. A bin width of 2 sd n^(-1/2) that is not a multiple of 0.01 would hold 12 or 13 grid values in alternating bins and add a deterministic wobble to the heights. `mccrary_test(..., grid=0.01)` rounds the width to a whole number of grid steps and computes bin edges in integers. Values piled up at the clipping limits (45 and 100) are dropped before binning.
- **Placebo cutoffs use one side of the real cutoff only.** A placebo at 70 sees only students below 80 and a placebo at 88 only students at or above it, so no placebo window can straddle the true threshold and pick up the real effect.

## Testing

`pytest -q` runs 77 tests in about 40 seconds on a laptop, with no network access. They cover exact recovery of a noise-free jump for all three kernels, the fuzzy ratio identity, a hand-computed HC1 sandwich, a bootstrap check of the delta-method standard error, the IK steps and the triangular kernel constant 3.4375, the density test on clean, nudged and planted pile-up data (including 40 clean replicates), covariate balance, placebo and sweep behaviour, the CLI output, 20 nudged replicates (naive biased up, donut on target), the 100-replicate bias and coverage study, and headless execution of every notebook with its summary compared to the package within 1e-9. A further test checks that committed notebooks carry no outputs.

Notebook tests use `nbclient` with kernel `python3`, a 120 second timeout per notebook and `JUPYTER_PLATFORM_DIRS=1`.

## Project layout

```text
src/cutoff_effect_tester/   package (simulate, rd, bandwidth, density, falsify, report, cli, study, plots)
notebooks/                  three notebooks, committed without outputs
tests/                      unit tests and notebook execution tests
.github/workflows/ci.yml    ruff check, ruff format --check, pytest on Python 3.12 and 3.13
pyproject.toml              hatchling build, ruff configuration
```

## License

MIT. See `LICENSE`.

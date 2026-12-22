# Running-average baseline comparison

The baseline improved early learning consistency in this experiment. Both settings converged to almost the same final average reward; the evidence does not establish a final mean-reward advantage.

## Method

- 100 paired training seeds, numbered 0 through 99, for each setting (200 training runs).
- 10,000 training shots per run, learning rate 0.1, uniform initial policy.
- The existing `train_policy` implementation is called once per run. The baseline remains the cumulative mean of previous rewards throughout that run.
- Frozen-policy evaluations use 2,000 sampled shots at intermediate checkpoints and 10,000 sampled shots at the final checkpoint.
- Evaluations use a separate environment and preserve the training random-number generator state. Paired settings use the same evaluation seed at each checkpoint.
- Reported SD is the standard deviation of evaluation averages across runs, not the standard error of the mean.

## Results

| Training shots | No baseline: mean reward ± run SD | Running baseline: mean reward ± run SD |
| ---: | ---: | ---: |
| 100 | 0.483540 ± 0.038556 | 0.481734 ± 0.022515 |
| 250 | 0.702347 ± 0.079944 | 0.715629 ± 0.050696 |
| 500 | 0.840068 ± 0.053760 | 0.857450 ± 0.009808 |
| 1,000 | 0.877021 ± 0.041864 | 0.886674 ± 0.002795 |
| 2,000 | 0.888691 ± 0.033989 | 0.894659 ± 0.001413 |
| 5,000 | 0.895884 ± 0.019704 | 0.898120 ± 0.000723 |
| 10,000 | 0.899029 ± 0.000407 | 0.899088 ± 0.000285 |

At 1,000 shots, across-run reward SD was about 15 times smaller with the baseline. At 100 shots its mean reward was slightly lower; from 250 shots onward its mean was higher at the measured checkpoints.

The mean raw reward across all 10,000 training shots was **0.881142 without a baseline** and **0.884784 with the baseline**. Across-run SDs of these training averages were 0.017529 and 0.001712, respectively.

All 100 runs in each setting finished with sampled evaluation reward at least 0.89.

The paired final reward difference (baseline minus no baseline) was **+0.0000587**. A 5,000-resample paired percentile-bootstrap 95% interval was **[−0.0000102, +0.0001388]**, which includes zero. The final average advantage is therefore not clearly distinguished from zero by this interval.

![Baseline comparison](comparison.png)

The left panel's shaded regions show one across-run standard deviation. In the right panel, boxes show the middle 50% of runs, horizontal lines show medians, triangles show means, and circles mark outlying runs under the standard 1.5-IQR boxplot rule.

## Interpretation and limits

The single-seed result understated the baseline's benefit to early consistency in these settings. This does not show that every baseline helps, or that this cumulative-average baseline is optimal.

Only one environment, initialization, learning rate, and training horizon were tested. These sampled measurements include both training variability and finite evaluation noise. Across-run reward variation is not a direct measurement of per-update gradient variance.

## Reproduce

From the project directory:

```bash
python3 benchmark.py --seeds 100 --episodes 10000 --learning-rate 0.1
```

To regenerate the chart, run the same command with `--plot` in an environment with matplotlib installed. The default numerical benchmark requires no third-party packages.

Raw data: [runs.csv](runs.csv). Full aggregates and settings: [summary.json](summary.json).

Checkpoint observation was verified against uninstrumented training: with either baseline setting, it preserved the exact training RNG state, final policy probability, and training reward average in the verification run.

# A/B Test & Uplift Modeling — Loyalty Promo Campaign

A small, from-scratch experiment demonstrating the two distinct questions
that come up any time a company runs a marketing intervention:

1. **Did it work, on average, and is that real or noise?** → classic
   A/B significance testing.
2. **Did it work equally for everyone, or should we target it?** →
   uplift modeling (heterogeneous treatment effects).

These are treated as two separate analyses on purpose — conflating "the
average effect was significant" with "therefore everyone should get the
treatment" is a common and costly mistake in real campaign analysis.

## Why synthetic data

The dataset (`data/campaign_data.csv`) is simulated with a **known ground
truth**: a treatment effect that's deliberately built to be larger for
recently-active customers and near-zero for disengaged ones. Real
campaign data never comes with a ground truth, so this lets me validate
the uplift model against the actual answer before trusting the method —
that validation step is the point of the project, not just the model fit.

## 1. A/B test (`src/ab_test.py`)

Standard two-group comparison: chi-square test on conversion rates,
95% confidence interval on the lift, explicit honest-attribution framing
(don't claim a real effect if the p-value doesn't support it).

**Result on this run:**
- Treatment conversion: 19.8% vs. control: 10.1%
- Absolute lift: +9.7pp (95% CI: [7.9pp, 11.5pp])
- p-value: <0.0001 → statistically significant, not attributable to chance

## 2. Uplift model (`src/uplift_model.py`)

T-learner (two-model) approach: a logistic regression trained only on
control, a second trained only on treatment, individual uplift = the
difference in their predicted probabilities. This is the standard first
baseline for uplift modeling before reaching for more complex methods
(X-learner, causal forests, etc.).

**Result on this run:**
- Correlation between predicted and true individual uplift: **0.957**
- Average true uplift in the top predicted decile: 0.196
- Average true uplift in the bottom predicted decile: 0.012

The large gap between top and bottom decile is the key check: it shows
the model is recovering a real, targetable pattern (recently-active
customers respond much more to the promo) rather than fitting noise.

## What this deliberately does NOT do

- No causal forests / more advanced uplift methods — the T-learner is
  the right complexity for a first, explainable baseline.
- No multi-armed bandit or sequential testing — this is a fixed-sample
  A/B test, the simplest and most common real-world setup.
- No real customer data, for obvious reasons — the point is to validate
  the reasoning and methodology cleanly before applying it to messier
  real-world data.

## Running it

```bash
pip install -r requirements.txt
python src/generate_data.py   # creates data/campaign_data.csv
python src/ab_test.py         # significance test + honest attribution
python src/uplift_model.py    # uplift model + ground-truth validation
```

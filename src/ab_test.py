"""
Classic A/B test analysis: is the observed difference in conversion rate
between treatment and control real, or could it plausibly be noise?

This is deliberately separate from the uplift model (uplift_model.py).
An A/B test answers "did the campaign work on average?" An uplift model
answers "for whom did it work?" Conflating the two is a common mistake;
this project keeps them as two distinct, clearly-labeled analyses.
"""
import pandas as pd
from scipy import stats

DATA_PATH = "data/campaign_data.csv"


def run_ab_test(df: pd.DataFrame, alpha: float = 0.05) -> dict:
    treatment = df[df.treatment == 1]
    control = df[df.treatment == 0]

    p_treat = treatment.converted.mean()
    p_control = control.converted.mean()
    lift = p_treat - p_control
    relative_lift = lift / p_control if p_control > 0 else float("nan")

    # Two-proportion z-test via chi-square contingency test (equivalent for 2x2)
    contingency = pd.crosstab(df.treatment, df.converted)
    chi2, p_value, _, _ = stats.chi2_contingency(contingency, correction=True)

    # 95% CI for the difference in proportions (normal approximation)
    n1, n2 = len(treatment), len(control)
    se = (p_treat * (1 - p_treat) / n1 + p_control * (1 - p_control) / n2) ** 0.5
    z = stats.norm.ppf(1 - alpha / 2)
    ci_low, ci_high = lift - z * se, lift + z * se

    return {
        "n_treatment": n1,
        "n_control": n2,
        "conversion_rate_treatment": p_treat,
        "conversion_rate_control": p_control,
        "absolute_lift": lift,
        "relative_lift_pct": relative_lift * 100,
        "chi2_statistic": chi2,
        "p_value": p_value,
        "significant_at_alpha": p_value < alpha,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
    }


def print_report(results: dict, alpha: float = 0.05):
    print("=== A/B Test: Loyalty Promo Campaign ===\n")
    print(f"Treatment group:  n={results['n_treatment']}, "
          f"conversion={results['conversion_rate_treatment']:.4f}")
    print(f"Control group:    n={results['n_control']}, "
          f"conversion={results['conversion_rate_control']:.4f}\n")
    print(f"Absolute lift:    {results['absolute_lift']:+.4f} "
          f"({results['relative_lift_pct']:+.1f}% relative)")
    print(f"95% CI on lift:   [{results['ci_95_low']:.4f}, {results['ci_95_high']:.4f}]")
    print(f"Chi-square stat:  {results['chi2_statistic']:.3f}")
    print(f"p-value:          {results['p_value']:.5f}")

    print(f"\nHonest attribution:")
    if results["significant_at_alpha"]:
        print(f"  The lift is statistically significant at alpha={alpha}.")
        print(f"  We can attribute the observed difference to the campaign,")
        print(f"  not to random chance, with {int((1-alpha)*100)}% confidence.")
    else:
        print(f"  The lift is NOT statistically significant at alpha={alpha}.")
        print(f"  We cannot rule out that the observed difference is due to")
        print(f"  random noise, given this sample size. Do not act on this")
        print(f"  result without a larger sample or a longer test window.")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    results = run_ab_test(df)
    print_report(results)

"""
Generates a synthetic loyalty-program promo campaign dataset.

Design choices, made deliberately so the experiment has something real to
recover:

- Customers have two observed features: `recency` (days since last purchase,
  lower = more engaged) and `past_spend` (total historical spend).
- Every customer is randomly assigned to treatment (received a "bonus
  points" promo) or control (no promo) -- this is what makes it a valid
  A/B test rather than an observational comparison.
- The TRUE treatment effect is heterogeneous: it's built to be larger for
  recently-active customers and near-zero for disengaged ones. This
  mirrors a realistic loyalty scenario (a promo re-engages people who are
  already somewhat active; it does much less for people who've churned)
  and gives the uplift model something real to detect.
- We keep the ground-truth uplift function so we can later check whether
  the uplift model actually recovers it -- something you can't do with
  real data, but is exactly the point of building this on synthetic data
  first.
"""
import numpy as np
import pandas as pd

RNG_SEED = 42


def true_uplift(recency: np.ndarray) -> np.ndarray:
    """Ground-truth individual treatment effect, as a function of recency.
    More recently active (low recency) -> bigger true uplift.
    Disengaged (high recency) -> uplift decays toward ~0.
    """
    return 0.25 * np.exp(-recency / 30)


def generate_campaign_data(n: int = 6000, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    recency = rng.gamma(shape=2.0, scale=20.0, size=n)          # days since last purchase
    past_spend = rng.gamma(shape=2.0, scale=50.0, size=n)       # euros, historical

    treatment = rng.binomial(1, 0.5, size=n)                    # random assignment

    # Baseline conversion probability (no promo), mildly depends on engagement
    baseline_p = 0.05 + 0.10 * np.exp(-recency / 60)

    uplift = true_uplift(recency)
    conversion_p = np.clip(baseline_p + treatment * uplift, 0, 1)

    converted = rng.binomial(1, conversion_p)

    return pd.DataFrame({
        "customer_id": np.arange(n),
        "recency_days": recency.round(1),
        "past_spend_eur": past_spend.round(2),
        "treatment": treatment,
        "converted": converted,
        "_true_uplift": uplift,  # kept for validation only; not used by the model
    })


if __name__ == "__main__":
    df = generate_campaign_data()
    df.to_csv("data/campaign_data.csv", index=False)
    print(f"Generated {len(df)} rows -> data/campaign_data.csv")
    print(df.drop(columns="_true_uplift").head())

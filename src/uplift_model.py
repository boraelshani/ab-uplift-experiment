"""
Uplift modeling: the A/B test (ab_test.py) tells us the campaign worked
*on average*. This answers the follow-up question a real stakeholder
always asks next: "did it work equally for everyone, or should we target
it?"

Approach: T-learner (two-model approach), the standard simple baseline
for uplift modeling.
- Train one model on the control group only: predicts P(convert | X, no promo)
- Train a second model on the treatment group only: predicts P(convert | X, promo)
- Individual uplift estimate = treatment_model(X) - control_model(X)

Because this is synthetic data, we know the TRUE individual uplift
(from generate_data.py). That lets us validate the model honestly:
does it actually recover the true pattern, or is it just noise dressed
up as a segmentation? This validation step is the part real-world uplift
projects usually can't do -- it's included here specifically to show
the reasoning, not just the model fitting.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DATA_PATH = "data/campaign_data.csv"
FEATURES = ["recency_days", "past_spend_eur"]


def fit_t_learner(df: pd.DataFrame):
    control_df = df[df.treatment == 0]
    treat_df = df[df.treatment == 1]

    control_model = LogisticRegression(max_iter=1000)
    control_model.fit(control_df[FEATURES], control_df.converted)

    treat_model = LogisticRegression(max_iter=1000)
    treat_model.fit(treat_df[FEATURES], treat_df.converted)

    return control_model, treat_model


def predict_uplift(control_model, treat_model, X: pd.DataFrame) -> np.ndarray:
    p_control = control_model.predict_proba(X)[:, 1]
    p_treat = treat_model.predict_proba(X)[:, 1]
    return p_treat - p_control


def evaluate_against_ground_truth(df: pd.DataFrame, predicted_uplift: np.ndarray):
    """Compares predicted uplift ranking to the true simulated uplift.
    In a real deployment you wouldn't have `_true_uplift` -- this check
    only exists because the data is synthetic, and its purpose is to
    validate the *method* before trusting it on real data.
    """
    correlation = np.corrcoef(predicted_uplift, df["_true_uplift"])[0, 1]

    # Qini-style check: does targeting the top decile by predicted uplift
    # actually capture high-true-uplift customers?
    top_decile_idx = np.argsort(predicted_uplift)[-len(df) // 10:]
    bottom_decile_idx = np.argsort(predicted_uplift)[: len(df) // 10]
    avg_true_uplift_top = df["_true_uplift"].iloc[top_decile_idx].mean()
    avg_true_uplift_bottom = df["_true_uplift"].iloc[bottom_decile_idx].mean()

    return {
        "correlation_with_true_uplift": correlation,
        "avg_true_uplift_top_decile": avg_true_uplift_top,
        "avg_true_uplift_bottom_decile": avg_true_uplift_bottom,
    }


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

    control_model, treat_model = fit_t_learner(train_df)
    predicted_uplift = predict_uplift(control_model, treat_model, test_df[FEATURES])

    print("=== Uplift Model (T-learner) ===\n")
    print(f"Trained on {len(train_df)} rows, evaluated on {len(test_df)} held-out rows.\n")

    print("Sample predictions (held-out customers):")
    sample = test_df[FEATURES].copy()
    sample["predicted_uplift"] = predicted_uplift
    sample["true_uplift"] = test_df["_true_uplift"].values
    print(sample.head(8).to_string(index=False))

    print("\n=== Validation against known ground truth (synthetic data only) ===")
    metrics = evaluate_against_ground_truth(test_df.reset_index(drop=True), predicted_uplift)
    print(f"Correlation between predicted and true uplift: {metrics['correlation_with_true_uplift']:.3f}")
    print(f"Avg TRUE uplift in top predicted decile:    {metrics['avg_true_uplift_top_decile']:.4f}")
    print(f"Avg TRUE uplift in bottom predicted decile: {metrics['avg_true_uplift_bottom_decile']:.4f}")
    print("\nInterpretation: the model should rank the top decile's true uplift")
    print("well above the bottom decile's -- that's evidence the model is")
    print("finding a real pattern, not fitting noise.")

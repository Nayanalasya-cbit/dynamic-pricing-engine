import statsmodels.formula.api as smf

from src.elasticity.common import load_log_data


def main():
    """Pooled OLS with calendar controls. Still compares different products."""
    df = load_log_data()
    model = smf.ols(
        "log_demand ~ log_price + C(wday) + C(month) + C(year)"
        " + snap_CA + snap_TX + snap_WI",
        data=df,
    ).fit(cov_type="HC3")
    low, high = model.conf_int().loc["log_price"]

    print("\nCONTROLLED PRICE ELASTICITY")
    print("=" * 40)
    print(f"Elasticity : {model.params['log_price']:.6f}")
    print(f"95% CI     : {low:.6f} to {high:.6f}")
    print(f"R-squared  : {model.rsquared:.6f}")


if __name__ == "__main__":
    main()

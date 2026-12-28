import statsmodels.api as sm

from src.elasticity.common import load_log_data


def main():
    """Pooled OLS. Compares different products, so it is NOT a price effect."""
    df = load_log_data()
    model = sm.OLS(df["log_demand"], sm.add_constant(df["log_price"])).fit()

    print("\nBASELINE PRICE ELASTICITY")
    print("=" * 40)
    print(f"Elasticity : {model.params['log_price']:.6f}")
    print(f"P-value    : {model.pvalues['log_price']:.6f}")
    print(f"R-squared  : {model.rsquared:.6f}")


if __name__ == "__main__":
    main()

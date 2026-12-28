import numpy as np

from src import config, dataio


def load_log_data():
    """Rows with positive sales and price, with logs added.

    Dropping zero-sales days biases these regressions. They are kept as
    diagnostics; the estimates used for pricing come from src/response.
    """
    df = dataio.load_features()
    df = df[(df["price"] > 0) & (df[config.TARGET] > 0)].copy()
    df["log_price"] = np.log(df["price"])
    df["log_demand"] = np.log(df[config.TARGET])
    return df

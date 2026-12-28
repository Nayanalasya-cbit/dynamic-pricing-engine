import pandas as pd

from src import config


def load_m5_data():
    missing = [
        path.name
        for path in (config.CALENDAR_PATH, config.SALES_PATH, config.PRICES_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing M5 files in {config.RAW_DIR}: {', '.join(missing)}. "
            "See 'Get the data' in README.md."
        )

    return (
        pd.read_csv(config.CALENDAR_PATH),
        pd.read_csv(config.SALES_PATH),
        pd.read_csv(config.PRICES_PATH),
    )


if __name__ == "__main__":
    calendar, sales, prices = load_m5_data()
    print("Calendar shape:", calendar.shape)
    print("Sales shape:", sales.shape)
    print("Prices shape:", prices.shape)

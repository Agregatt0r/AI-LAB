
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "red": (
        "https://archive.ics.uci.edu/ml/"
        "machine-learning-databases/wine-quality/winequality-red.csv"
    ),
    "white": (
        "https://archive.ics.uci.edu/ml/"
        "machine-learning-databases/wine-quality/winequality-white.csv"
    ),
}


def load_wine_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    datasets = {}

    for wine_type, url in URLS.items():
        path = DATA_DIR / f"winequality-{wine_type}.csv"

        if not path.exists():
            df = pd.read_csv(url, sep=";")
            df.to_csv(path, index=False)
        else:
            df = pd.read_csv(path)

        df["wine_type"] = wine_type
        datasets[wine_type] = df

    return datasets["red"], datasets["white"]


if __name__ == "__main__":
    red, white = load_wine_data()

    print("Red wine:", red.shape)
    print("White wine:", white.shape)
    print("\nRed wine preview:")
    print(red.head())

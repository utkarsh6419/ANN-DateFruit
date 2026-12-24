"""Prepare the UCI Combined Cycle Power Plant data for ANN_Regression.ipynb."""
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def main():
    output = Path(__file__).with_name("powerplant_data.csv")
    if output.exists():
        raise SystemExit(f"Keeping existing file: {output}")

    dataset = fetch_ucirepo(id=294)
    data = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    data = data[["AT", "V", "AP", "RH", "PE"]]
    if data.shape != (9568, 5) or data.isna().any().any():
        raise ValueError("Unexpected UCI data. Check the source before training.")
    data.to_csv(output, index=False, mode="x")
    print(f"Saved {len(data)} rows to {output}")


if __name__ == "__main__":
    main()

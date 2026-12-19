"""End-to-end quickstart on synthetic data. Runs offline in seconds."""

from delivery_time_quantiles import QuantileDeliveryModel, evaluate, generate_synthetic
from delivery_time_quantiles.evaluate import time_split


def main() -> None:
    df = generate_synthetic(n=4000, seed=42)
    train, test = time_split(df)
    model = QuantileDeliveryModel().fit(train)
    predictions = model.predict(test)
    print("Synthetic data only - not a real delivery network.")
    for key, value in evaluate(test, predictions).items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

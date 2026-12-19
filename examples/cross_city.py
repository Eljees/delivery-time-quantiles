"""Cross-city generalisation: train on some cities, promise times in a new one."""

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    evaluate,
    generate_synthetic,
)
from delivery_time_quantiles.evaluate import cross_city_split


def main() -> None:
    df = generate_synthetic(n=6000, seed=7)
    for city in sorted(df["city"].unique()):
        train, test = cross_city_split(df, city)
        model = QuantileDeliveryModel().fit(train)
        metrics = evaluate(test, model.predict(test))
        print(
            f"held out {city}: MAE {metrics['mae_minutes']:.2f} min, "
            f"interval coverage {metrics['interval_coverage']:.3f} "
            f"(nominal 0.80), mean width "
            f"{metrics['mean_interval_width_minutes']:.1f} min"
        )


if __name__ == "__main__":
    main()

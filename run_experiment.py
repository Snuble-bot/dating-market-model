from __future__ import annotations

from dating_model import (
    DEFAULT_COST_MULTIPLIERS,
    DEFAULT_SEEDS,
    ModelConfig,
    print_summary_table,
    run_experiment,
    summarize_by_multiplier,
    write_metrics_csv,
)


def main() -> None:
    config = ModelConfig()
    results = run_experiment(DEFAULT_COST_MULTIPLIERS, DEFAULT_SEEDS, config)
    write_metrics_csv(results, "outputs/reveal_cost_experiment.csv")

    print("Reveal-cost experiment")
    print("Lower multiplier means revealing information about yourself is cheaper.\n")
    print_summary_table(summarize_by_multiplier(results))
    print("\nWrote raw run-level results to outputs/reveal_cost_experiment.csv")


if __name__ == "__main__":
    main()

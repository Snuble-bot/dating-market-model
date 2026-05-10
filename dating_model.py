from __future__ import annotations

from dataclasses import dataclass
import csv
import math
import random
from pathlib import Path
from statistics import mean
from typing import Iterable


VISIBLE_TRAITS = ("looks", "occupation", "social_class")
HIDDEN_TRAITS = ("intellect", "humor", "values", "interests")
TRAIT_VALUES = tuple(range(1, 11))
TRAIT_PROBABILITY_WEIGHTS = (0.50, 0.625, 0.75, 0.875, 1.0, 1.0, 0.875, 0.75, 0.625, 0.50)
DEFAULT_COST_MULTIPLIERS = [1.50, 1.00, 0.75, 0.50, 0.25, 0.10]
DEFAULT_SEEDS = range(20)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def random_weights(rng: random.Random, n: int) -> list[float]:
    draws = [rng.expovariate(1.0) for _ in range(n)]
    total = sum(draws)
    return [x / total for x in draws]


def draw_trait_values(rng: random.Random, n: int) -> list[int]:
    return rng.choices(TRAIT_VALUES, weights=TRAIT_PROBABILITY_WEIGHTS, k=n)


def normalize_trait(value: int | float) -> float:
    return (value - 1.0) / 9.0


def correlated_preference_weights(
    rng: random.Random,
    own_values: list[int],
    self_correlation: float,
) -> list[float]:
    random_part = random_weights(rng, len(own_values))
    own_part = [normalize_trait(value) + 0.10 for value in own_values]
    own_total = sum(own_part)
    own_part = [value / own_total for value in own_part]
    blended = [
        (1.0 - self_correlation) * random_weight + self_correlation * own_weight
        for random_weight, own_weight in zip(random_part, own_part)
    ]
    total = sum(blended)
    return [value / total for value in blended]


def average_abs_distance(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


@dataclass
class ModelConfig:
    n_agents: int = 300
    periods: int = 120
    opportunities_per_period: int = 8
    visible_weight: float = 0.35
    hidden_weight: float = 0.65
    minimum_premium_over_average: float = 0.10
    initial_date_noise: float = 0.18
    date_cost: float = 0.015
    reveal_benefit_scale: float = 0.055
    reveal_cost_multiplier: float = 1.0
    preference_self_correlation: float = 0.25
    base_breakup_annual: float = 0.22
    stability_sensitivity: float = 4.0
    instability_sensitivity: float = 3.0


@dataclass
class Agent:
    id: int
    visible: list[int]
    hidden: list[int]
    visible_weights: list[float]
    hidden_weights: list[float]
    base_reveal_cost: float
    revealed: bool = False
    average_value: float = 0.5
    relationship_id: int | None = None
    dates: int = 0
    relationship_months: int = 0
    search_cost_paid: float = 0.0
    reveal_cost_paid: float = 0.0

    def visible_score(self, other: Agent) -> float:
        return sum(w * normalize_trait(v) for w, v in zip(self.visible_weights, other.visible))

    def hidden_score(self, other: Agent) -> float:
        return sum(w * normalize_trait(v) for w, v in zip(self.hidden_weights, other.hidden))

    def true_value(self, other: Agent, config: ModelConfig) -> float:
        return (
            config.visible_weight * self.visible_score(other)
            + config.hidden_weight * self.hidden_score(other)
        )

    def expected_value(self, other: Agent, config: ModelConfig) -> float:
        hidden_expectation = self.hidden_score(other) if other.revealed else 0.5
        return (
            config.visible_weight * self.visible_score(other)
            + config.hidden_weight * hidden_expectation
        )

    @property
    def reservation_value(self) -> float:
        return self.average_value * 1.10


@dataclass
class Relationship:
    id: int
    a_id: int
    b_id: int
    true_a_value: float
    true_b_value: float
    perceived_a_value: float
    perceived_b_value: float
    months: int = 1

    def contains(self, agent_id: int) -> bool:
        return self.a_id == agent_id or self.b_id == agent_id


@dataclass
class SimulationMetrics:
    seed: int
    reveal_cost_multiplier: float
    reveal_share: float
    active_couples: int
    dates: int
    relationships_started: int
    breakups: int
    mean_active_relationship_months: float
    mean_ended_relationship_months: float
    mean_active_true_value: float
    mean_agent_relationship_months: float
    total_search_cost: float
    total_reveal_cost: float

    def as_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


class DatingSimulation:
    def __init__(self, config: ModelConfig, seed: int = 0):
        self.config = config
        self.rng = random.Random(seed)
        self.seed = seed
        self.agents = self._make_agents()
        self.relationships: dict[int, Relationship] = {}
        self.next_relationship_id = 1
        self.dates = 0
        self.relationships_started = 0
        self.breakups = 0
        self.ended_relationship_months: list[int] = []
        self._set_average_values()
        self._set_reveal_choices()

    def _make_agents(self) -> list[Agent]:
        agents = []
        for agent_id in range(self.config.n_agents):
            visible = draw_trait_values(self.rng, len(VISIBLE_TRAITS))
            hidden = draw_trait_values(self.rng, len(HIDDEN_TRAITS))

            # Most people have costs above the default reveal benefit.
            base_reveal_cost = self.rng.lognormvariate(-2.45, 0.75)

            agents.append(
                Agent(
                    id=agent_id,
                    visible=visible,
                    hidden=hidden,
                    visible_weights=correlated_preference_weights(
                        self.rng,
                        visible,
                        self.config.preference_self_correlation,
                    ),
                    hidden_weights=correlated_preference_weights(
                        self.rng,
                        hidden,
                        self.config.preference_self_correlation,
                    ),
                    base_reveal_cost=base_reveal_cost,
                )
            )
        return agents

    def _set_average_values(self) -> None:
        for agent in self.agents:
            values = [
                agent.true_value(other, self.config)
                for other in self.agents
                if other.id != agent.id
            ]
            agent.average_value = mean(values)

    def _set_reveal_choices(self) -> None:
        for agent in self.agents:
            normalized_hidden = [normalize_trait(value) for value in agent.hidden]
            normalized_visible = [normalize_trait(value) for value in agent.visible]
            distinctiveness = average_abs_distance(
                normalized_hidden,
                [0.5] * len(normalized_hidden),
            ) * 2
            visible_disadvantage = 1.0 - mean(normalized_visible)
            expected_benefit = self.config.reveal_benefit_scale * (
                0.55 + 0.30 * distinctiveness + 0.15 * visible_disadvantage
            )
            reveal_cost = agent.base_reveal_cost * self.config.reveal_cost_multiplier
            agent.revealed = reveal_cost <= expected_benefit
            if agent.revealed:
                agent.reveal_cost_paid = reveal_cost

    def run(self) -> SimulationMetrics:
        for _ in range(self.config.periods):
            self._update_relationships()
            self._search_and_date()
        return self.metrics()

    def _update_relationships(self) -> None:
        for relationship in list(self.relationships.values()):
            relationship.months += 1
            a = self.agents[relationship.a_id]
            b = self.agents[relationship.b_id]
            relationship.perceived_a_value = self._updated_perception(
                relationship.perceived_a_value,
                relationship.true_a_value,
                relationship.months,
            )
            relationship.perceived_b_value = self._updated_perception(
                relationship.perceived_b_value,
                relationship.true_b_value,
                relationship.months,
            )

            annual_breakup = self._annual_breakup_probability(relationship, a, b)
            monthly_breakup = 1.0 - (1.0 - annual_breakup) ** (1.0 / 12.0)
            if self.rng.random() < monthly_breakup:
                self._end_relationship(relationship)
            else:
                a.relationship_months += 1
                b.relationship_months += 1

    def _updated_perception(self, old: float, true_value: float, months: int) -> float:
        noise = self.rng.gauss(0.0, self.config.initial_date_noise / math.sqrt(months))
        new_signal = clamp(true_value + noise)
        signal_weight = 1.0 / min(months, 24)
        return clamp((1.0 - signal_weight) * old + signal_weight * new_signal)

    def _annual_breakup_probability(
        self, relationship: Relationship, a: Agent, b: Agent
    ) -> float:
        a_ratio = relationship.perceived_a_value / a.average_value
        b_ratio = relationship.perceived_b_value / b.average_value
        weakest_ratio = min(a_ratio, b_ratio)

        if weakest_ratio >= 1.0:
            annual = self.config.base_breakup_annual * math.exp(
                -self.config.stability_sensitivity * (weakest_ratio - 1.0)
            )
        else:
            annual = self.config.base_breakup_annual * math.exp(
                self.config.instability_sensitivity * (1.0 - weakest_ratio)
            )
        return clamp(annual, 0.02, 0.80)

    def _search_and_date(self) -> None:
        singles = [agent for agent in self.agents if agent.relationship_id is None]
        self.rng.shuffle(singles)
        single_ids = {agent.id for agent in singles}

        for agent in singles:
            if agent.relationship_id is not None:
                continue
            candidates = [
                self.agents[candidate_id]
                for candidate_id in self.rng.sample(
                    list(single_ids - {agent.id}),
                    k=min(self.config.opportunities_per_period, len(single_ids) - 1),
                )
                if self.agents[candidate_id].relationship_id is None
            ]
            viable = [
                candidate
                for candidate in candidates
                if self._would_pursue(agent, candidate)
                and self._would_pursue(candidate, agent)
            ]
            if not viable:
                continue
            candidate = max(viable, key=lambda other: agent.expected_value(other, self.config))
            if self._date_leads_to_relationship(agent, candidate):
                single_ids.discard(agent.id)
                single_ids.discard(candidate.id)

    def _would_pursue(self, agent: Agent, candidate: Agent) -> bool:
        expected = agent.expected_value(candidate, self.config)
        return expected >= agent.average_value * (
            1.0 + self.config.minimum_premium_over_average
        )

    def _date_leads_to_relationship(self, a: Agent, b: Agent) -> bool:
        self.dates += 1
        a.dates += 1
        b.dates += 1
        a.search_cost_paid += self.config.date_cost
        b.search_cost_paid += self.config.date_cost

        true_a = a.true_value(b, self.config)
        true_b = b.true_value(a, self.config)
        perceived_a = clamp(true_a + self.rng.gauss(0.0, self.config.initial_date_noise))
        perceived_b = clamp(true_b + self.rng.gauss(0.0, self.config.initial_date_noise))

        if perceived_a < a.reservation_value or perceived_b < b.reservation_value:
            return False

        relationship_id = self.next_relationship_id
        self.next_relationship_id += 1
        relationship = Relationship(
            id=relationship_id,
            a_id=a.id,
            b_id=b.id,
            true_a_value=true_a,
            true_b_value=true_b,
            perceived_a_value=perceived_a,
            perceived_b_value=perceived_b,
        )
        self.relationships[relationship_id] = relationship
        a.relationship_id = relationship_id
        b.relationship_id = relationship_id
        a.relationship_months += 1
        b.relationship_months += 1
        self.relationships_started += 1
        return True

    def _end_relationship(self, relationship: Relationship) -> None:
        self.breakups += 1
        self.ended_relationship_months.append(relationship.months)
        self.agents[relationship.a_id].relationship_id = None
        self.agents[relationship.b_id].relationship_id = None
        del self.relationships[relationship.id]

    def metrics(self) -> SimulationMetrics:
        active_relationship_months = [rel.months for rel in self.relationships.values()]
        active_true_values = [
            (rel.true_a_value + rel.true_b_value) / 2.0
            for rel in self.relationships.values()
        ]
        return SimulationMetrics(
            seed=self.seed,
            reveal_cost_multiplier=self.config.reveal_cost_multiplier,
            reveal_share=mean(agent.revealed for agent in self.agents),
            active_couples=len(self.relationships),
            dates=self.dates,
            relationships_started=self.relationships_started,
            breakups=self.breakups,
            mean_active_relationship_months=mean(active_relationship_months)
            if active_relationship_months
            else 0.0,
            mean_ended_relationship_months=mean(self.ended_relationship_months)
            if self.ended_relationship_months
            else 0.0,
            mean_active_true_value=mean(active_true_values) if active_true_values else 0.0,
            mean_agent_relationship_months=mean(
                agent.relationship_months for agent in self.agents
            ),
            total_search_cost=sum(agent.search_cost_paid for agent in self.agents),
            total_reveal_cost=sum(agent.reveal_cost_paid for agent in self.agents),
        )


def run_experiment(
    cost_multipliers: Iterable[float],
    seeds: Iterable[int],
    base_config: ModelConfig | None = None,
) -> list[SimulationMetrics]:
    base_config = base_config or ModelConfig()
    results = []
    for multiplier in cost_multipliers:
        for seed in seeds:
            config = ModelConfig(**{**base_config.__dict__, "reveal_cost_multiplier": multiplier})
            results.append(DatingSimulation(config=config, seed=seed).run())
    return results


def write_metrics_csv(results: list[SimulationMetrics], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].as_dict().keys()))
        writer.writeheader()
        writer.writerows(result.as_dict() for result in results)


def summarize_by_multiplier(results: list[SimulationMetrics]) -> list[dict[str, float]]:
    grouped: dict[float, list[SimulationMetrics]] = {}
    for result in results:
        grouped.setdefault(result.reveal_cost_multiplier, []).append(result)

    rows = []
    for multiplier, group in sorted(grouped.items(), reverse=True):
        rows.append(
            {
                "reveal_cost_multiplier": multiplier,
                "reveal_share": mean(result.reveal_share for result in group),
                "active_couples": mean(result.active_couples for result in group),
                "dates": mean(result.dates for result in group),
                "relationships_started": mean(
                    result.relationships_started for result in group
                ),
                "breakups": mean(result.breakups for result in group),
                "mean_active_relationship_months": mean(
                    result.mean_active_relationship_months for result in group
                ),
                "mean_active_true_value": mean(
                    result.mean_active_true_value for result in group
                ),
                "mean_agent_relationship_months": mean(
                    result.mean_agent_relationship_months for result in group
                ),
            }
        )
    return rows


def format_summary_row(row: dict[str, float]) -> str:
    return (
        f"{row['reveal_cost_multiplier']:>8.2f}  "
        f"{row['reveal_share']:>7.1%}  "
        f"{row['active_couples']:>7.1f}  "
        f"{row['relationships_started']:>8.1f}  "
        f"{row['breakups']:>7.1f}  "
        f"{row['mean_active_relationship_months']:>9.1f}  "
        f"{row['mean_active_true_value']:>7.3f}  "
        f"{row['mean_agent_relationship_months']:>9.1f}"
    )


def format_summary_table(rows: list[dict[str, float]]) -> str:
    lines = [
        "cost x    reveal   couples  started  breakups  rel.months  quality  agent.months",
        "-" * 82,
    ]
    lines.extend(format_summary_row(row) for row in rows)
    return "\n".join(lines)


def print_summary_table(rows: list[dict[str, float]]) -> None:
    print(format_summary_table(rows))


def plot_summary(rows: list[dict[str, float]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print(
            "matplotlib is not installed. Install it if you want plots, "
            "or just use the CSV output."
        )
        return

    x = [row["reveal_cost_multiplier"] for row in rows]
    reveal_share = [row["reveal_share"] for row in rows]
    couples = [row["active_couples"] for row in rows]
    quality = [row["mean_active_true_value"] for row in rows]
    agent_months = [row["mean_agent_relationship_months"] for row in rows]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)

    axes[0, 0].plot(x, reveal_share, marker="o")
    axes[0, 0].set_title("Share Revealing")
    axes[0, 0].set_ylabel("share")

    axes[0, 1].plot(x, couples, marker="o")
    axes[0, 1].set_title("Active Couples")

    axes[1, 0].plot(x, quality, marker="o")
    axes[1, 0].set_title("Mean Active Match Quality")
    axes[1, 0].set_xlabel("reveal cost multiplier")

    axes[1, 1].plot(x, agent_months, marker="o")
    axes[1, 1].set_title("Mean Relationship Months Per Agent")
    axes[1, 1].set_xlabel("reveal cost multiplier")

    for ax in axes.flat:
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)

    plt.show()

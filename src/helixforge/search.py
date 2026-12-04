"""Bounded search feedback using computational yield, not predicted wet-lab affinity."""

from collections import defaultdict

from helixforge.models import Campaign


def route_statistics(summaries: list[dict], route_costs: list[int]) -> list[dict]:
    grouped = defaultdict(list)
    for summary in summaries:
        grouped[summary["route"]].append(summary)
    result = []
    for index, cost in enumerate(route_costs):
        all_rounds = grouped[index]
        observations = [item for item in all_rounds if "new_unique_selected" in item]
        progress = sum(item.get("new_unique_selected", 0) for item in observations)
        result.append(
            {
                "route": index,
                "observations": len(observations),
                "unmeasured_rounds": len(all_rounds) - len(observations),
                "new_unique_selected": progress,
                "reserved_seconds_per_round": cost,
                # Smoothing avoids declaring a route useless after one unlucky round.
                "smoothed_yield_per_reserved_second": (progress + 1)
                / (max(1, cost) * (len(observations) + 1)),
            }
        )
    return result


def preferred_route(
    spec: Campaign,
    current: int,
    affordable: list[int],
    summaries: list[dict],
    costs: list[int],
) -> tuple[int | None, list[dict]]:
    statistics = route_statistics(summaries, costs)
    if not affordable:
        return None, statistics
    if spec.search.route_selection == "round_robin":
        order = [(current + offset) % len(spec.routes) for offset in range(1, len(spec.routes))]
        return next(
            (route for route in order if route in affordable),
            current if current in affordable else None,
        ), statistics
    # Explore undersampled authorized routes before exploiting estimated yield.
    exploratory = [
        route
        for route in affordable
        if statistics[route]["observations"] < spec.search.minimum_observations
    ]
    if exploratory:
        return min(
            exploratory,
            key=lambda route: (
                statistics[route]["observations"],
                costs[route],
                route,
            ),
        ), statistics
    return max(
        affordable,
        key=lambda route: (
            statistics[route]["smoothed_yield_per_reserved_second"],
            -costs[route],
            -route,
        ),
    ), statistics


def stagnant(summaries: list[dict], patience: int | None) -> bool:
    if patience is None or len(summaries) < patience:
        return False
    if any("new_unique_selected" not in item for item in summaries[-patience:]):
        return False
    return all(
        item.get("new_unique_selected", 0) == 0 and not item.get("ranking_improved", False)
        for item in summaries[-patience:]
    )

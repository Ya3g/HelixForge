from helixforge.search import preferred_route, route_statistics, stagnant


def summary(route, progress, improved=False):
    return {"route": route, "new_unique_selected": progress, "ranking_improved": improved}


def test_cost_aware_policy_explores_under_sampled_routes(campaign):
    campaign.routes = [["generator"], ["generator"]]
    campaign.search.route_selection = "cost_aware"
    route, stats = preferred_route(
        campaign,
        0,
        [0, 1],
        [summary(0, 5), summary(0, 5)],
        [10, 100],
    )
    assert route == 1
    assert stats[0]["observations"] == 2


def test_cost_aware_policy_exploits_yield_per_reserved_second(campaign):
    campaign.routes = [["generator"], ["generator"]]
    campaign.search.route_selection = "cost_aware"
    histories = [summary(0, 2), summary(0, 2), summary(1, 5), summary(1, 5)]
    route, stats = preferred_route(campaign, 1, [0, 1], histories, [10, 100])
    assert route == 0
    assert (
        stats[0]["smoothed_yield_per_reserved_second"]
        > stats[1]["smoothed_yield_per_reserved_second"]
    )


def test_route_preference_never_escapes_affordable_routes(campaign):
    campaign.routes = [["generator"], ["generator"]]
    campaign.search.route_selection = "cost_aware"
    assert preferred_route(campaign, 0, [1], [summary(0, 100)], [1, 100])[0] == 1
    assert preferred_route(campaign, 0, [], [], [1, 100])[0] is None


def test_round_robin_remains_the_default(campaign):
    campaign.routes = [["generator"], ["generator"]]
    assert preferred_route(campaign, 0, [0, 1], [], [10, 100])[0] == 1


def test_stagnation_requires_a_full_window_and_counts_quality_progress():
    assert not stagnant([summary(0, 0)], 2)
    assert stagnant([summary(0, 0), summary(0, 0)], 2)
    assert not stagnant([summary(0, 0), summary(1, 1)], 2)
    assert not stagnant([summary(0, 0), summary(1, 0, True)], 2)
    assert not stagnant([summary(0, 0)] * 100, None)


def test_progress_does_not_count_previously_selected_sequences_twice():
    stats = route_statistics([summary(0, 1), summary(0, 0)], [10])
    assert stats[0]["new_unique_selected"] == 1


def test_legacy_rounds_are_unknown_not_assumed_to_have_zero_yield():
    legacy = {"route": 0, "selected_total": 5}
    stats = route_statistics([legacy], [10])
    assert stats[0]["observations"] == 0
    assert stats[0]["unmeasured_rounds"] == 1
    assert not stagnant([legacy, legacy], 2)

from __future__ import annotations

import math

import pandas as pd
import pytest

from fpl_data import frames
from fpl_data.advice import (
    captain_options,
    captain_pick,
    chip_windows,
    draft_squad,
    fixture_counts,
    plan_team_chips,
    price_outlook,
    return_chances,
    squad_fixture_summary,
    team_chip_values,
    top_targets,
    wildcard_call,
)
from fpl_data.projections import DEFAULT_SCORING, project_players, scoring_from_bootstrap
from fpl_data.recommendations import evaluate_squad, plan_transfers, validate_squad
from tests.synthetic import make_season, player_id
from tests.test_recommendations import candidate, make_players, make_pool, make_xp

TWO_SETS = [
    {"name": name, "start_event": start, "stop_event": stop}
    for start, stop in ((1, 19), (20, 38))
    for name in ("wildcard", "freehit", "bboost", "3xc")
]


def projections():
    bootstrap, raw_fixtures, live = make_season()
    teams = frames.build_teams(bootstrap)
    players = frames.build_players(bootstrap)
    fixtures = frames.build_fixtures(raw_fixtures, teams)
    stats = frames.build_gameweek_stats(live)
    return project_players(players, teams, fixtures, stats, [4, 5, 6], scoring_from_bootstrap(bootstrap))


def test_return_chance_combines_goals_assists_and_double_gameweeks() -> None:
    by_fixture = pd.DataFrame({
        "player_id": [1, 1, 2],
        "gw": [5, 5, 5],
        "position": ["FWD", "FWD", "GKP"],
        "pts_goals": [2.0, 1.0, 0.0],
        "pts_assists": [0.6, 0.3, 0.03],
    })

    chances = return_chances(by_fixture, DEFAULT_SCORING)

    assert chances[(1, 5)] == pytest.approx(1 - math.exp(-(0.5 + 0.2)) * math.exp(-(0.25 + 0.1)))
    assert chances[(2, 5)] == pytest.approx(1 - math.exp(-0.01))


def test_captain_options_rank_the_squad_and_flag_close_calls() -> None:
    model = projections()
    squad_ids = [player_id(1, 6), player_id(2, 6), player_id(2, 4), player_id(3, 1)]

    options = captain_options(squad_ids, model, 4, DEFAULT_SCORING)
    pick = captain_pick(options)

    assert options.iloc[0]["player_id"] == player_id(1, 6)
    assert options["xp"].is_monotonic_decreasing
    assert 0 < options.iloc[0]["return_chance"] < 1
    assert pick["captain"] == player_id(1, 6)
    assert pick["vice"] == options.iloc[1]["player_id"]

    close = pd.DataFrame({"player_id": [1, 2], "xp": [6.1, 6.0], "selected_pct": [5.0, 60.0]})
    assert captain_pick(close) == {"captain": 1, "vice": 2, "close_call": True, "safer": 2, "margin": 0.1}


def test_chip_windows_match_played_chips_to_each_half_of_the_season() -> None:
    played = [{"name": "wildcard", "event": 3}, {"name": "bboost", "event": 21}, {"name": "3xc", "event": 22}]

    windows = chip_windows(TWO_SETS, played, next_gameweek=25).set_index(["chip", "start"])

    assert windows.loc[("wildcard", 1), "status"] == "used"
    assert windows.loc[("wildcard", 1), "used_in"] == 3
    assert windows.loc[("freehit", 1), "status"] == "expired"
    assert windows.loc[("wildcard", 20), "status"] == "available"
    assert windows.loc[("bboost", 20), "status"] == "used"
    assert windows.loc[("bboost", 1), "status"] == "expired"
    assert chip_windows(TWO_SETS, [], next_gameweek=13).set_index(["chip", "start"]).loc[("3xc", 20), "status"] == "later"
    assert len(chip_windows(None, [], 5)) == 4


def chip_values(rows: list[tuple[int, float, float]], doubles: dict[int, int] | None = None) -> pd.DataFrame:
    doubles = doubles or {}
    return pd.DataFrame([
        {"gw": gw, "bench_boost": bench, "triple_captain": captain, "captain_id": 1, "bench_doubles": doubles.get(gw, 0), "captain_double": doubles.get(gw, 0) > 0}
        for gw, bench, captain in rows
    ])


def test_expiring_team_chips_get_their_best_week_and_never_share_one() -> None:
    windows = chip_windows(TWO_SETS, [], next_gameweek=17)
    values = chip_values([(17, 6.0, 9.0), (18, 9.5, 8.9), (19, 7.0, 7.0), (20, 15.0, 12.0)])

    plan = plan_team_chips(windows, values, next_gameweek=17).set_index("chip")

    assert plan.loc["3xc", "action"] == "play_now"
    assert plan.loc["3xc", "best_gw"] == 17
    assert plan.loc["bboost", "best_gw"] == 18
    assert plan.loc["bboost", "action"] == "best_week"
    assert plan.loc["bboost", "covers_window"]

    clash = chip_values([(18, 10.0, 9.0), (19, 6.0, 8.8)])
    plan = plan_team_chips(windows, clash, next_gameweek=18).set_index("chip")
    assert plan.loc["bboost", "best_gw"] == 18
    assert plan.loc["3xc", "best_gw"] == 19


def test_team_chips_are_saved_for_doubles_when_the_window_runs_past_the_projections() -> None:
    windows = chip_windows(TWO_SETS, [], next_gameweek=24)
    values = chip_values([(24, 8.0, 9.0), (25, 7.0, 8.0)])

    plan = plan_team_chips(windows, values, next_gameweek=24).set_index("chip")
    assert set(plan["action"]) == {"save"}

    with_double = chip_values([(24, 8.0, 9.0), (25, 16.0, 14.0)], doubles={25: 3})
    plan = plan_team_chips(windows, with_double, next_gameweek=24).set_index("chip")
    assert plan.loc["bboost", "best_gw"] == 25
    assert plan.loc["bboost", "action"] == "best_week"


def test_team_chip_values_use_the_suggested_bench_and_captain() -> None:
    squad = make_players()
    xp = make_xp(squad, [5, 6], {8: 9.0, 2: 3.0, 13: 0.5})
    counts = pd.Series({(8, 6): 2})

    values = team_chip_values(squad, xp, counts).set_index("gw")

    assert values.loc[5, "triple_captain"] == 9.0
    assert values.loc[5, "captain_id"] == 8
    # Keeper 2 (3.0) starts, so keeper 1 (2.0) is on the bench with forward 13 and two 2.0 outfielders.
    assert values.loc[5, "bench_boost"] == pytest.approx(2.0 + 0.5 + 2.0 + 2.0)
    assert values.loc[6, "captain_double"] and not values.loc[5, "captain_double"]
    assert fixture_counts(pd.DataFrame({"player_id": [1, 1, 2], "gw": [3, 3, 3]})).to_dict() == {(1, 3): 2, (2, 3): 1}


def test_evaluate_squad_matches_the_planner_hold_value() -> None:
    squad = make_players()
    xp = make_xp(squad, [5, 6, 7], {8: 9.0, 3: 4.0, 13: 6.0})

    plan = plan_transfers(squad, make_pool(squad, []), xp, bank=0)

    assert evaluate_squad(squad, xp) == pytest.approx((plan.hold_value, plan.hold_points))


def test_draft_squad_rebuilds_within_budget_and_club_limits() -> None:
    squad = make_players()
    pool = make_pool(squad, [
        candidate(100, "FWD", 9, now_cost=60),
        candidate(101, "MID", 10, now_cost=55),
        candidate(102, "DEF", 11, now_cost=45),
        candidate(103, "MID", 1, now_cost=50),
    ])
    xp = make_xp(pool, [5, 6], {100: 9.0, 101: 7.0, 102: 2.5, 103: 8.0})

    draft = draft_squad(squad, pool, xp, bank=5)

    assert all(validate_squad(draft.squad).values())
    # 103 is a fourth Team 1 player, so the draft must sell one of Team 1's to fit it in.
    assert set(draft.bought) >= {100, 103}
    assert set(draft.sold) & {3, 8, 13}
    assert draft.gain > 0
    assert draft.draft_points == pytest.approx(evaluate_squad(draft.squad, xp)[1], abs=0.01)
    spent = int(pool.set_index("id").loc[draft.bought, "now_cost"].sum())
    raised = int(squad.set_index("id").loc[draft.sold, "selling_price"].sum())
    assert draft.bank == 5 + raised - spent >= 0
    assert len(draft.sold) == len(draft.bought)


@pytest.mark.parametrize(
    ("draft_gain", "transfer_gain", "left", "expected"),
    [(5.0, 2.0, 1, "last_chance"), (20.0, 3.0, 7, "consider"), (20.0, 6.0, 7, "hold"), (10.0, 0.0, 3, "soon"), (10.0, -2.0, 8, "hold")],
)
def test_wildcard_call(draft_gain: float, transfer_gain: float, left: int, expected: str) -> None:
    assert wildcard_call(draft_gain, transfer_gain, left) == expected


def test_squad_fixture_summary_counts_blanks_and_doubles() -> None:
    counts = pd.Series({(1, 30): 2, (2, 30): 1, (1, 31): 1})

    summary = squad_fixture_summary([1, 2], counts, [30, 31])

    assert summary.to_dict("records") == [{"gw": 30, "blanks": 0, "doubles": 1}, {"gw": 31, "blanks": 1, "doubles": 0}]


def test_price_outlook_reports_the_first_update_past_the_threshold() -> None:
    players = pd.DataFrame({
        "id": [1, 2, 3],
        "price_change_projections": [
            [{"offset": 0, "projected_percent": -98.0}, {"offset": 1, "projected_percent": -142.0}],
            [{"offset": 0, "projected_percent": 104.0}],
            [{"offset": 0, "projected_percent": 40.0}],
        ],
    })

    outlook = price_outlook(players).set_index("id")

    assert outlook.loc[1, ["direction", "updates"]].tolist() == [-1, 1]
    assert outlook.loc[2, ["direction", "updates"]].tolist() == [1, 0]
    assert 3 not in outlook.index


def test_top_targets_skip_owned_flagged_and_highly_owned_players() -> None:
    players = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "position": ["MID", "MID", "MID", "FWD", "DEF"],
        "status": ["a", "a", "i", "a", "a"],
        "selected_pct": [50.0, 4.0, 1.0, 8.0, 2.0],
        "xp_gw5": [9.0, 6.0, 10.0, 7.0, 3.0],
        "xp_gw6": [8.0, 5.0, 10.0, 7.0, 3.0],
    })

    assert top_targets(players, [5, 6], exclude_ids=[4])["id"].tolist() == [5, 1, 2]
    assert top_targets(players, [5, 6], per_position=1, max_ownership=10.0)["id"].tolist() == [5, 2, 4]

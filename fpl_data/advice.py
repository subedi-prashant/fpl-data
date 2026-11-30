"""The weekly calls an FPL pundit makes, built on the xP model and the transfer planner.

Captaincy, chip timing, Wildcard and Free Hit drafts, price changes and transfer targets.
Everything here is pure pandas/numpy so it can be unit tested without Streamlit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fpl_data.projections import POSITIONS, Projections
from fpl_data.recommendations import DECAY_BASE, PlannerSettings, evaluate_squad, plan_transfers, suggest_lineup

CHIP_LABELS = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}
TEAM_CHIPS = {"bboost": "bench_boost", "3xc": "triple_captain"}
# Used when bootstrap-static has no `chips` list: one of each chip for the whole season.
DEFAULT_CHIP_RULES = [
    {"name": name, "start_event": 2 if name in {"wildcard", "freehit"} else 1, "stop_event": 38}
    for name in CHIP_LABELS
]
# FPL's price predictor reports progress toward a change; past ±100% the change is expected.
PRICE_THRESHOLD = 100.0
# A Wildcard is worth playing early when the redrafted squad beats your best free transfer by
# roughly six good transfers' worth of points over the planning window.
WILDCARD_GAIN_THRESHOLD = 15.0
SQUAD_COLUMNS = ["id", "web_name", "team_id", "team_short", "position", "now_cost", "status"]
CAPTAIN_COLUMNS = ["player_id", "web_name", "team_short", "position", "fixtures", "xp", "return_chance", "xmins", "selected_pct", "penalties_order", "status"]


def return_chances(by_fixture: pd.DataFrame, scoring: Mapping) -> pd.Series:
    """Chance of at least one goal or assist, per (player_id, gw). Doubles combine both matches."""
    if by_fixture.empty:
        return pd.Series(dtype=float)
    goal_points = by_fixture["position"].map(scoring["goals_scored"]).astype(float).replace(0.0, np.nan)
    involvements = (by_fixture["pts_goals"] / goal_points).fillna(0.0) + by_fixture["pts_assists"] / float(scoring["assists"])
    blank = np.exp(-involvements.clip(lower=0.0))
    return 1.0 - blank.groupby([by_fixture["player_id"], by_fixture["gw"]]).prod()


def captain_options(squad_ids: Iterable[int], projections: Projections, gameweek: int, scoring: Mapping, limit: int = 5) -> pd.DataFrame:
    """Your best captaincy options for one gameweek, highest projected points first."""
    ids = {int(player_id) for player_id in squad_ids}
    by_gameweek = projections.by_gameweek
    week = by_gameweek[(by_gameweek["gw"] == gameweek) & by_gameweek["player_id"].isin(ids)]
    if week.empty:
        return pd.DataFrame(columns=CAPTAIN_COLUMNS)
    chances = return_chances(projections.by_fixture[projections.by_fixture["gw"] == gameweek], scoring)
    info = projections.players.set_index("id")[["web_name", "team_short", "position", "selected_pct", "penalties_order", "status"]]
    options = week.assign(return_chance=[float(chances.get((player_id, gameweek), 0.0)) for player_id in week["player_id"]])
    options = options.join(info, on="player_id")
    return options.sort_values(["xp", "return_chance"], ascending=False).head(limit).reset_index(drop=True)[CAPTAIN_COLUMNS]


def captain_pick(options: pd.DataFrame, close_margin: float = 0.3) -> dict:
    """Captain and vice. When the top two are within `close_margin` points, it's a close call and
    the more-owned player is the safer pick for protecting rank."""
    if options.empty:
        return {"captain": None, "vice": None, "close_call": False, "safer": None, "margin": 0.0}
    top = options.iloc[0]
    vice = options.iloc[1] if len(options) > 1 else None
    margin = float(top["xp"] - vice["xp"]) if vice is not None else float(top["xp"])
    close = vice is not None and margin < close_margin
    safer = vice if close and float(vice["selected_pct"]) > float(top["selected_pct"]) else top
    return {
        "captain": int(top["player_id"]),
        "vice": int(vice["player_id"]) if vice is not None else None,
        "close_call": bool(close),
        "safer": int(safer["player_id"]),
        "margin": round(margin, 2),
    }


def chip_windows(chip_rules: Iterable[Mapping] | None, played_chips: Iterable[Mapping] | None, next_gameweek: int | None) -> pd.DataFrame:
    """Every chip in the season's rules with its window and whether you've used it.

    Since 2025/26 each chip comes twice: one set for GW1-19 and one for GW20-38. A chip played
    inside a window uses that window's copy; unused copies expire when the window closes.
    """
    columns = ["chip", "label", "start", "stop", "status", "used_in"]
    next_gameweek = 39 if next_gameweek is None else int(next_gameweek)
    rules = [rule for rule in (list(chip_rules or []) or DEFAULT_CHIP_RULES) if rule.get("name") in CHIP_LABELS]
    remaining = [dict(chip) for chip in played_chips or [] if chip.get("event") is not None]
    rows = []
    for rule in sorted(rules, key=lambda item: (int(item["start_event"]), list(CHIP_LABELS).index(item["name"]))):
        start, stop = int(rule["start_event"]), int(rule["stop_event"])
        used = next((chip for chip in remaining if chip.get("name") == rule["name"] and start <= int(chip["event"]) <= stop), None)
        if used is not None:
            remaining.remove(used)
            status = "used"
        elif stop < next_gameweek:
            status = "expired"
        elif start > next_gameweek:
            status = "later"
        else:
            status = "available"
        rows.append({
            "chip": rule["name"],
            "label": CHIP_LABELS[rule["name"]],
            "start": start,
            "stop": stop,
            "status": status,
            "used_in": int(used["event"]) if used is not None else None,
        })
    return pd.DataFrame(rows, columns=columns)


def fixture_counts(by_fixture: pd.DataFrame) -> pd.Series:
    """Number of fixtures per (player_id, gw); 2 or more is a double gameweek."""
    if by_fixture.empty:
        return pd.Series(dtype=int)
    return by_fixture.groupby(["player_id", "gw"]).size()


def team_chip_values(squad: pd.DataFrame, xp: pd.DataFrame, counts: pd.Series | None = None) -> pd.DataFrame:
    """Per gameweek, the extra points from Bench Boost (your bench) and Triple Captain (your captain)."""
    counts = counts if counts is not None else pd.Series(dtype=int)
    rows = []
    for gameweek in xp.columns:
        points = {int(player_id): float(value) for player_id, value in xp[gameweek].items()}
        lineup = suggest_lineup(squad, points)
        captain = lineup["captain"]
        doubles = lambda player_ids: sum(int(counts.get((player_id, int(gameweek)), 1)) >= 2 for player_id in player_ids)
        rows.append({
            "gw": int(gameweek),
            "bench_boost": round(sum(points.get(player_id, 0.0) for player_id in lineup["bench"]), 2),
            "triple_captain": round(points.get(captain, 0.0), 2) if captain is not None else 0.0,
            "captain_id": captain,
            "bench_doubles": doubles(lineup["bench"]),
            "captain_double": bool(captain is not None and doubles([captain])),
        })
    return pd.DataFrame(rows, columns=["gw", "bench_boost", "triple_captain", "captain_id", "bench_doubles", "captain_double"])


def plan_team_chips(windows: pd.DataFrame, values: pd.DataFrame, next_gameweek: int) -> pd.DataFrame:
    """Best projected week for each Bench Boost and Triple Captain you can still play.

    If the chip's window closes inside the projections, its best week is the recommendation, so
    it isn't wasted. If the window runs past them, a double gameweek may still come, so the chip
    is saved unless the best projected week is itself a double. Both chips can't share a week:
    the one that gains more over its next-best week keeps it.
    """
    columns = ["chip", "label", "stop", "best_gw", "value", "average", "double", "covers_window", "play_now", "action"]
    if values.empty:
        return pd.DataFrame(columns=columns)
    last_projected = int(values["gw"].max())
    ranked: dict[str, pd.DataFrame] = {}
    meta: dict[str, Mapping] = {}
    for window in windows[(windows["status"] == "available") & windows["chip"].isin(TEAM_CHIPS)].itertuples():
        column = TEAM_CHIPS[window.chip]
        weeks = values[(values["gw"] >= max(int(window.start), next_gameweek)) & (values["gw"] <= int(window.stop))]
        if weeks.empty:
            continue
        ranked[window.chip] = weeks.assign(value=weeks[column]).sort_values(["value", "gw"], ascending=[False, True])
        meta[window.chip] = {"label": window.label, "stop": int(window.stop)}
    if len(ranked) == 2:
        first, second = (frame.iloc[0]["gw"] for frame in ranked.values())
        if first == second:
            margins = {chip: float(frame.iloc[0]["value"] - (frame.iloc[1]["value"] if len(frame) > 1 else 0.0)) for chip, frame in ranked.items()}
            loser = min(margins, key=margins.get)
            if len(ranked[loser]) > 1:
                ranked[loser] = ranked[loser].iloc[1:]
    rows = []
    for chip, weeks in ranked.items():
        best = weeks.iloc[0]
        double = bool(best["bench_doubles"] >= 2) if chip == "bboost" else bool(best["captain_double"])
        covers = meta[chip]["stop"] <= last_projected
        play_now = int(best["gw"]) == next_gameweek and (covers or double)
        action = "play_now" if play_now else "best_week" if covers or double else "save"
        rows.append({
            "chip": chip,
            "label": meta[chip]["label"],
            "stop": meta[chip]["stop"],
            "best_gw": int(best["gw"]),
            "value": float(best["value"]),
            "average": float(weeks["value"].mean()),
            "double": double,
            "covers_window": covers,
            "play_now": play_now,
            "action": action,
        })
    return pd.DataFrame(rows, columns=columns)


@dataclass
class Draft:
    """A squad rebuilt with unlimited free transfers, as on a Wildcard or Free Hit."""

    squad: pd.DataFrame
    bank: int
    sold: list[int]
    bought: list[int]
    current_points: float
    draft_points: float
    gameweeks: list[int] = field(default_factory=list)

    @property
    def gain(self) -> float:
        return round(self.draft_points - self.current_points, 2)


def draft_squad(
    squad: pd.DataFrame,
    players: pd.DataFrame,
    xp: pd.DataFrame,
    bank: int,
    decay: float = DECAY_BASE,
    allowed_statuses: frozenset[str] = frozenset({"a"}),
    max_rounds: int = 20,
    min_gain: float = 0.1,
) -> Draft:
    """Hill-climb from your squad with free one- and two-player swaps until nothing improves it.

    Each round applies the planner's best legal move (budget, positions, three per club), so the
    draft respects FPL's rules. Sale prices carry over: players you sell go at your sale price,
    and players the draft buys sell back at their cost. A local search, not a full optimiser.
    """
    settings = PlannerSettings(free_transfers=15, max_transfers=2, decay=decay, free_transfer_value=0.0, allowed_statuses=allowed_statuses)
    gameweeks = [int(gameweek) for gameweek in xp.columns]
    original = squad[[*SQUAD_COLUMNS, "selling_price"]].copy()
    original["id"] = original["id"].astype(int)
    current = original.copy()
    lookup = players.drop_duplicates("id").set_index("id")
    for _ in range(max_rounds):
        plan = plan_transfers(current, players, xp, bank, settings, keep_single=1, keep_pair=1)
        if plan.moves.empty or float(plan.moves.iloc[0]["weighted_gain"]) < min_gain:
            break
        move = plan.moves.iloc[0]
        incoming = lookup.loc[list(move["in_ids"])].reset_index()[SQUAD_COLUMNS]
        incoming = incoming.assign(selling_price=incoming["now_cost"].astype(int))
        current = pd.concat([current[~current["id"].isin(move["out_ids"])], incoming], ignore_index=True)
        bank = int(move["bank_after"])
    _, current_points = evaluate_squad(original, xp, decay)
    _, draft_points = evaluate_squad(current, xp, decay)
    before, after = set(original["id"]), set(current["id"].astype(int))
    return Draft(
        squad=current.reset_index(drop=True),
        bank=int(bank),
        sold=sorted(before - after),
        bought=sorted(after - before),
        current_points=round(float(current_points), 2),
        draft_points=round(float(draft_points), 2),
        gameweeks=gameweeks,
    )


def wildcard_call(draft_gain: float, transfer_gain: float, gameweeks_left: int, threshold: float = WILDCARD_GAIN_THRESHOLD) -> str:
    """'last_chance' in the chip's final week, 'consider' when the draft beats your best free
    transfer by `threshold` points over the window, 'soon' with three weeks or fewer left, else 'hold'."""
    if gameweeks_left <= 1:
        return "last_chance"
    if draft_gain - max(transfer_gain, 0.0) >= threshold:
        return "consider"
    return "soon" if gameweeks_left <= 3 else "hold"


def squad_fixture_summary(squad_ids: Iterable[int], counts: pd.Series, gameweeks: Iterable[int]) -> pd.DataFrame:
    """Blank (no fixture) and double gameweek counts for your squad, the weeks a Free Hit is for."""
    ids = [int(player_id) for player_id in squad_ids]
    rows = []
    for gameweek in gameweeks:
        fixtures = [int(counts.get((player_id, int(gameweek)), 0)) for player_id in ids]
        rows.append({"gw": int(gameweek), "blanks": sum(count == 0 for count in fixtures), "doubles": sum(count >= 2 for count in fixtures)})
    return pd.DataFrame(rows, columns=["gw", "blanks", "doubles"])


def price_outlook(players: pd.DataFrame) -> pd.DataFrame:
    """Players FPL's price predictor expects to rise or fall within its projection window.

    `updates` counts overnight price updates until the change: 0 means the next one. FPL says
    the predictor is a guide, not a guarantee.
    """
    columns = ["id", "direction", "updates", "projected_percent"]
    if "price_change_projections" not in players:
        return pd.DataFrame(columns=columns)
    rows = []
    for player_id, projections in zip(players["id"], players["price_change_projections"]):
        for projection in sorted(projections if isinstance(projections, list) else [], key=lambda item: item["offset"]):
            percent = float(projection["projected_percent"])
            if abs(percent) >= PRICE_THRESHOLD:
                rows.append({"id": int(player_id), "direction": 1 if percent > 0 else -1, "updates": int(projection["offset"]), "projected_percent": percent})
                break
    return pd.DataFrame(rows, columns=columns)


def top_targets(
    players: pd.DataFrame,
    gameweeks: list[int],
    exclude_ids: Iterable[int] = (),
    per_position: int = 3,
    max_ownership: float | None = None,
    statuses: Iterable[str] = ("a",),
) -> pd.DataFrame:
    """The highest projected players per position you don't own, optionally only differentials."""
    xp_columns = [f"xp_gw{gameweek}" for gameweek in gameweeks]
    pool = players[players["status"].isin(list(statuses)) & ~players["id"].isin(list(exclude_ids))]
    if max_ownership is not None:
        pool = pool[pool["selected_pct"] < max_ownership]
    pool = pool.assign(xp_window=pool[xp_columns].sum(axis=1) if xp_columns else 0.0)
    pool = pool.sort_values("xp_window", ascending=False).groupby("position", sort=False).head(per_position)
    order = {position: index for index, position in enumerate(POSITIONS)}
    return pool.assign(_order=pool["position"].map(order)).sort_values(["_order", "xp_window"], ascending=[True, False]).drop(columns="_order").reset_index(drop=True)

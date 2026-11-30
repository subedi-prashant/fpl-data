"""Gameweek brief: the weekly calls an FPL pundit's preview covers, for your team, on one page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import ui
from dashboard.components import captain_summary, fixture_run_text, squad_alerts, team_chip_text
from dashboard.data import PLANNER_COLUMNS, load_league, load_projections, run_draft, run_planner
from fpl_data.advice import (
    WILDCARD_GAIN_THRESHOLD,
    captain_options,
    captain_pick,
    chip_windows,
    fixture_counts,
    plan_team_chips,
    squad_fixture_summary,
    team_chip_values,
    top_targets,
    wildcard_call,
)
from fpl_data.recommendations import PlannerSettings, validate_squad


def call_card(title: str, icon: str, headline: str, detail: str) -> None:
    with st.container(border=True):
        st.caption(f"{icon} {title}")
        st.markdown(f"**{headline}**")
        st.caption(detail)


def player_table(players: pd.DataFrame, gameweeks: list[int], team_fixtures: pd.DataFrame, key: str) -> None:
    table = players.assign(
        price=players["now_cost"] / 10,
        fixtures=[fixture_run_text(team_fixtures[team_fixtures["team_id"] == team_id], gameweeks[:3]) for team_id in players["team_id"]],
    )
    st.dataframe(
        table[["web_name", "team_short", "position", "price", "xp_window", "fixtures", "selected_pct"]],
        hide_index=True,
        height="content",
        key=key,
        column_config={
            "web_name": st.column_config.TextColumn("Player", pinned=True),
            "team_short": st.column_config.TextColumn("Club"),
            "position": st.column_config.TextColumn("Pos."),
            "price": st.column_config.NumberColumn("Price", format="£%.1fm"),
            "xp_window": st.column_config.NumberColumn("xP", format="%.1f", help=f"Projected points over {ui.gameweek_span(gameweeks)}."),
            "fixtures": st.column_config.TextColumn("Next 3 fixtures"),
            "selected_pct": st.column_config.NumberColumn("Owned", format="%.1f%%"),
        },
    )


def draft_lists(draft, summary: pd.DataFrame) -> None:
    names = summary.set_index("id")
    sell, buy = st.columns(2)
    sell.markdown("**:material/logout: Out**\n\n" + "\n".join(f"- {names.loc[player_id, 'web_name']} ({names.loc[player_id, 'team_short']})" for player_id in draft.sold))
    buy.markdown("**:material/login: In**\n\n" + "\n".join(f"- {names.loc[player_id, 'web_name']} ({names.loc[player_id, 'team_short']}, {ui.money(names.loc[player_id, 'now_cost'])})" for player_id in draft.bought))
    st.caption(f"Bank after: {ui.money(draft.bank)}. A local search from your squad with one- and two-player swaps, so a full rebuild may find a little more.")


manager = ui.require_manager()
league = load_league()
projections = load_projections()

if not projections.gameweeks:
    st.info("There are no upcoming gameweeks to preview.", icon=":material/event_busy:")
    st.stop()
if not all(validate_squad(manager.squad).values()):
    st.error("The brief is paused because FPL returned an incomplete 15-player squad. Try Refresh data.", icon=":material/error:")
    st.stop()

next_gw = projections.gameweeks[0]
summary = projections.players
window = ui.window(projections, ui.DEFAULT_HORIZON)
team_fixtures = ui.team_runs(projections, projections.gameweeks)
xp = projections.xp_matrix()
price_moves = ui.price_moves(summary)
squad = manager.squad.merge(summary[["id", "xp_next", "xmins_next", "availability_note", "ban_risk"]], on="id", how="left")
squad_ids = set(manager.squad["id"].astype(int))
names = summary.set_index("id")["web_name"]

# Transfer: the planner's best move over the default window, with your free transfers.
settings = PlannerSettings(free_transfers=manager.free_transfers, max_transfers=2 if manager.free_transfers >= 2 else 1)
plan = run_planner(manager.squad[[*PLANNER_COLUMNS, "selling_price"]], summary[PLANNER_COLUMNS], xp[window], manager.bank, settings)
best_move = plan.best

# Captain.
options = captain_options(squad_ids, projections, next_gw, league.scoring)
pick = captain_pick(options)

# Chips.
windows = chip_windows(league.chip_rules, manager.history.get("chips", []), next_gw)
counts = fixture_counts(projections.by_fixture)
team_plan = plan_team_chips(windows, team_chip_values(manager.squad, xp, counts), next_gw)
available = windows[windows["status"] == "available"].set_index("chip")
chip_now = team_plan[team_plan["play_now"]]
wildcard_draft = None
wildcard_action = None
if "wildcard" in available.index:
    wildcard_draft = run_draft(manager.squad[[*PLANNER_COLUMNS, "selling_price"]], summary[PLANNER_COLUMNS], xp[window], manager.bank)
    transfer_gain = float(best_move["points_gain"]) if best_move is not None else 0.0
    wildcard_action = wildcard_call(wildcard_draft.gain, transfer_gain, int(available.loc["wildcard", "stop"]) - next_gw + 1)

alerts = squad_alerts(squad, price_moves)

st.title(f"GW{next_gw} brief")
st.caption(f"{manager.team_name} · Deadline {ui.deadline_text(league)} · The calls a weekly FPL preview makes, worked out for your squad from the projections.")

with st.container(horizontal=True, gap="small"):
    if best_move is not None:
        cost = "free" if best_move["hits"] == 0 else f"after a −{int(best_move['hit_cost'])} hit"
        call_card("Transfer", ":material/swap_horiz:", f"{best_move['player_out']} → {best_move['player_in']}", f"{best_move['points_gain']:+.1f} pts over {ui.gameweek_span(window)}, {cost}.")
    else:
        call_card("Transfer", ":material/pause_circle:", "Roll your free transfer", f"No move beats saving it. You'd have {min(5, manager.free_transfers + 1)} next week.")
    if pick["captain"] is not None:
        captain = options.set_index("player_id").loc[pick["captain"]]
        call_card("Captain", ":material/copyright:", str(captain["web_name"]), f"{captain['xp']:.1f} xP · vice {names.get(pick['vice'], '—')}" + (" · close call" if pick["close_call"] else ""))
    if not chip_now.empty:
        chip = chip_now.iloc[0]
        call_card("Chip", ":material/bolt:", f"Play {chip['label']}", f"Its best week before it expires after GW{chip['stop']}.")
    elif wildcard_action == "last_chance":
        call_card("Chip", ":material/bolt:", "Play your Wildcard", f"It expires after GW{int(available.loc['wildcard', 'stop'])}.")
    else:
        call_card("Chip", ":material/bolt:", "No chip this week", "See the chip plan below.")
    call_card("Squad alerts", ":material/medical_services:", f"{len(alerts)} alert{'s' if len(alerts) != 1 else ''}" if alerts else "All clear", "Injuries, bans, rotation and price falls.")

st.subheader("Captaincy")
st.markdown(captain_summary(options, pick))
most_captained = league.gameweeks.loc[league.gameweeks["id"] == league.current_gw, "most_captained"]
if not most_captained.empty and pd.notna(most_captained.iloc[0]) and int(most_captained.iloc[0]) in names.index:
    st.caption(f"Most captained in GW{league.current_gw}: {names[int(most_captained.iloc[0])]}.")
st.dataframe(
    options.assign(pens=options["penalties_order"].map(lambda order: "1st" if order == 1 else ""), return_chance=options["return_chance"] * 100),
    hide_index=True,
    height="content",
    column_order=["web_name", "team_short", "position", "fixtures", "xp", "return_chance", "xmins", "pens", "selected_pct"],
    column_config={
        "web_name": st.column_config.TextColumn("Player", pinned=True),
        "team_short": st.column_config.TextColumn("Club"),
        "position": st.column_config.TextColumn("Pos."),
        "fixtures": st.column_config.TextColumn(f"GW{next_gw}"),
        "xp": st.column_config.NumberColumn("xP", format="%.1f"),
        "return_chance": st.column_config.ProgressColumn("Goal or assist", format="%.0f%%", min_value=0.0, max_value=100.0, help="Chance of at least one goal or FPL assist."),
        "xmins": st.column_config.NumberColumn("xMins", format="%.0f"),
        "pens": st.column_config.TextColumn("Pens", help="First-choice penalty taker, from FPL."),
        "selected_pct": st.column_config.NumberColumn("Owned", format="%.1f%%"),
    },
)

st.subheader("Transfer")
if best_move is not None:
    st.markdown(
        f"**{best_move['player_out']} → {best_move['player_in']}** gains **{best_move['points_gain']:+.1f} pts** over {ui.gameweek_span(window)} "
        f"(decision value {best_move['net_gain']:+.1f} after the value of saving a free transfer). Bank after: {ui.money(best_move['bank_after'])}."
    )
elif not plan.moves.empty:
    top = plan.moves.iloc[0]
    st.markdown(f"**Roll the transfer.** The best option, {top['player_out']} → {top['player_in']}, changes your projection by {top['points_gain']:+.1f} pts, less than a saved free transfer is worth.")
else:
    st.markdown("**Roll the transfer.** No legal move fits your budget and the club limit.")
st.page_link("app_pages/planner.py", label="Compare every option in the transfer planner", icon=":material/swap_horiz:")

st.subheader("Chips")
later = windows[windows["status"] == "later"]
if windows["status"].isin(["available", "later"]).sum() == 0:
    st.markdown("You've used or lost every chip this season.")
elif (windows["status"] == "available").sum() == 0:
    st.markdown("No chips to play right now.")
for chip in windows[windows["status"] == "available"].itertuples():
    badge = f":blue-badge[Until GW{chip.stop}]"
    if chip.chip in set(team_plan["chip"]):
        row = team_plan.set_index("chip").loc[chip.chip]
        st.markdown(f"{badge} {team_chip_text({**row.to_dict(), 'chip': chip.chip}, next_gw)}")
    elif chip.chip == "wildcard" and wildcard_draft is not None:
        verdict = {
            "last_chance": "**Play it this week**: this is the last week before it expires",
            "consider": f"**Worth considering**: it beats your best free transfer by {WILDCARD_GAIN_THRESHOLD:.0f}+ pts",
            "soon": f"**Plan when to play it**: it expires after GW{chip.stop}",
            "hold": "**Hold it** for now",
        }[wildcard_action]
        st.markdown(f"{badge} **Wildcard.** {verdict}. A redrafted squad projects **{wildcard_draft.gain:+.1f} pts** over {ui.gameweek_span(window)} against your current one.")
        with st.expander("Wildcard draft", icon=":material/edit_note:"):
            draft_lists(wildcard_draft, summary)
    elif chip.chip == "freehit":
        fixtures_by_week = squad_fixture_summary(squad_ids, counts, [gw for gw in projections.gameweeks if gw <= chip.stop])
        special = fixtures_by_week[(fixtures_by_week["blanks"] > 0) | (fixtures_by_week["doubles"] > 0)]
        if special.empty:
            note = "No blank or double gameweeks for your squad in the projections, so a Free Hit gains less than usual."
        else:
            note = "Weeks to look at: " + ", ".join(f"GW{row.gw} ({row.blanks} blank, {row.doubles} double)" for row in special.itertuples()) + "."
        st.markdown(f"{badge} **Free Hit.** Best kept for a blank or double gameweek, but it expires after GW{chip.stop}. {note}")
        with st.expander("Free Hit draft", icon=":material/edit_note:"):
            choices = [gw for gw in projections.gameweeks if gw <= chip.stop]
            week = st.selectbox("Gameweek", choices, format_func=lambda gw: f"GW{gw}", key="brief_free_hit_gw")
            free_hit = run_draft(manager.squad[[*PLANNER_COLUMNS, "selling_price"]], summary[PLANNER_COLUMNS], xp[[week]], manager.bank)
            st.markdown(f"A one-week squad projects **{free_hit.gain:+.1f} pts** more than yours in GW{week}.")
            draft_lists(free_hit, summary)
for start, group in later.groupby("start"):
    st.markdown(f":gray-badge[GW{start}–{int(group['stop'].max())}] Your next {', '.join(group['label'])} unlock from GW{start}.")
st.caption("Chip values assume your current squad; transfers you make before then will change them. Triple Captain compares your best captain each week, Bench Boost your four substitutes.")

st.subheader("Squad alerts")
st.markdown("\n\n".join(alerts) if alerts else "No injuries, bans, rotation risks or price falls in your squad.")

st.subheader("Prices")
outlook = pd.DataFrame([{"id": player_id, "direction": move[0], "updates": move[1]} for player_id, move in price_moves.items()])
if outlook.empty:
    st.markdown("FPL's predictor doesn't expect any price changes at the next updates.")
else:
    outlook = outlook.merge(summary[["id", "web_name", "team_short", "selected_pct"]], on="id")
    rising = outlook[(outlook["direction"] > 0) & (outlook["updates"] == 0)].nlargest(6, "selected_pct")
    falling = outlook[(outlook["direction"] < 0) & (outlook["updates"] == 0)].nlargest(6, "selected_pct")
    rise_column, fall_column = st.columns(2)
    rise_column.markdown("**:material/trending_up: Expected to rise next update**\n\n" + ("\n".join(f"- {row.web_name} ({row.team_short}, {row.selected_pct:.0f}% owned)" for row in rising.itertuples()) or "None"))
    fall_column.markdown("**:material/trending_down: Expected to fall next update**\n\n" + ("\n".join(f"- {row.web_name} ({row.team_short}, {row.selected_pct:.0f}% owned)" for row in falling.itertuples()) or "None"))
    st.caption("From FPL's own price predictor, which is a guide rather than a guarantee. Prices update overnight.")

st.subheader("Players to target")
windowed = ui.with_window_xp(summary, window)
targets = top_targets(windowed, window, exclude_ids=squad_ids, per_position=3)
differentials = top_targets(windowed, window, exclude_ids=squad_ids, per_position=2, max_ownership=10.0)
st.markdown(f"**Top picks you don't own, {ui.gameweek_span(window)}**")
player_table(targets, window, team_fixtures, "brief_targets")
st.markdown("**Differentials, under 10% owned**")
player_table(differentials, window, team_fixtures, "brief_differentials")

with st.expander("How the brief is made", icon=":material/calculate:"):
    st.markdown(
        f"""
Every call comes from the same projections as the rest of the app: expected points per fixture from team strength, each player's per-90 output, minutes, injuries and suspension risk.

- **Transfer**: the transfer planner's best move over {ui.gameweek_span(window)} with your free transfers, hits and the value of rolling a transfer included.
- **Captain**: your highest projected player, with the chance of a goal or FPL assist. Within 0.3 pts it's a close call, and the more-owned option is the safer pick for rank.
- **Chips**: chip windows come from FPL's rules (one set for GW1–19, one for GW20–38). Bench Boost and Triple Captain are timed to their best projected week before they expire, and saved for a double gameweek when the window runs past the projections. The Wildcard and Free Hit drafts rebuild your squad with unlimited free transfers within your budget.
- **Prices**: FPL's own price predictor. Past ±100% of the threshold, a change is expected at that update.
"""
    )

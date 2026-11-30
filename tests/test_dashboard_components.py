from __future__ import annotations

import pandas as pd

from dashboard.components import (
    captain_summary,
    fixture_badges,
    fixture_run_text,
    formation_label,
    heat_style,
    move_reasons,
    price_move_text,
    render_pitch,
    squad_alerts,
    status_badge,
    team_chip_text,
)


def make_squad() -> pd.DataFrame:
    positions = ["GKP", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID", "FWD", "FWD", "FWD", "GKP", "DEF", "MID", "FWD"]
    rows = []
    for squad_pos, position in enumerate(positions, start=1):
        rows.append({
            "id": squad_pos,
            "web_name": "<Captain>" if squad_pos == 9 else f"Player {squad_pos}",
            "team_short": "ARS",
            "position": position,
            "squad_pos": squad_pos,
            "is_captain": squad_pos == 9,
            "is_vice_captain": squad_pos == 10,
            "event_points": squad_pos,
            "selling_price": 50,
            "status": "a",
            "next_fixture": "CHE (H)",
            "xp_next": 4.25,
        })
    return pd.DataFrame(rows)


def make_fixtures() -> pd.DataFrame:
    return pd.DataFrame([
        {"team_id": 1, "gw": 9, "label": "CHE (H)", "difficulty": 2},
        {"team_id": 1, "gw": 10, "label": "LIV (A)", "difficulty": 5},
        {"team_id": 1, "gw": 10, "label": "BUR (H)", "difficulty": 1},
        {"team_id": 2, "gw": 9, "label": "ARS (A)", "difficulty": 4},
    ])


def test_formation_label_uses_starting_xi_position_counts() -> None:
    assert formation_label(make_squad()) == "3-4-3"


def test_render_pitch_groups_formation_and_bench() -> None:
    html = render_pitch(make_squad(), gameweek=4)

    assert "Formation 3-4-3" in html
    assert html.count('class="pitch-row"') == 4
    assert "Bench" in html
    assert "GW4 points" in html
    assert "&lt;Captain&gt;" in html
    assert "<Captain>" not in html


def test_render_pitch_projection_mode_shows_fixture_xp_and_accessible_flags() -> None:
    squad = make_squad()
    squad.loc[squad["id"] == 2, ["status", "chance_of_playing", "status_label"]] = ["d", 75, "Doubtful"]
    squad.loc[squad["id"] == 3, ["status", "status_label"]] = ["i", "Injured"]

    html = render_pitch(squad, gameweek=9, mode="projection")

    assert "GW9 projection" in html
    assert "CHE (H) · 4.2 xP" in html
    assert ">75%<" in html and ">OUT<" in html
    assert 'aria-label="Player 2, ARS, Doubtful, CHE (H), 4.2 projected points"' in html
    assert 'aria-label="&lt;Captain&gt;, ARS, captain, CHE (H), 4.2 projected points"' in html


def test_status_badge_pairs_colour_with_icon_and_words() -> None:
    assert status_badge({"status": "a"}) == ":green-badge[:material/check_circle: Available]"
    assert status_badge({"status": "d", "chance_of_playing": 50}) == ":orange-badge[:material/medical_services: 50% chance]"
    assert status_badge({"status": "i"}) == ":red-badge[:material/personal_injury: Injured]"
    assert status_badge({"status": "u"}) == ":gray-badge[:material/block: Unavailable]"


def test_fixture_badges_include_difficulty_numbers_doubles_and_blanks() -> None:
    fixtures = make_fixtures()

    badges = fixture_badges(fixtures[fixtures["team_id"] == 1], [9, 10, 11])

    assert badges == ":green-badge[CHE (H) · 2] :red-badge[LIV (A) · 5] :green-badge[BUR (H) · 1] :gray-badge[GW11 blank]"
    assert fixture_run_text(fixtures[fixtures["team_id"] == 1], [9, 10, 11]) == "CHE (H), LIV (A) + BUR (H), Blank"


def test_heat_style_caps_intensity_for_readable_text() -> None:
    assert heat_style(16.0, 8.0) == "background-color: rgba(0, 138, 85, 0.55); color: #211a23"
    assert heat_style(0.0, 8.0).startswith("background-color: rgba(0, 138, 85, 0.00)")
    assert heat_style(float("nan"), 8.0) == ""


def test_move_reasons_explain_projection_injury_fixtures_and_form() -> None:
    outgoing = pd.DataFrame([{
        "web_name": "Hurt", "team_id": 2, "position": "MID", "xp_window": 3.0, "status": "i",
        "availability_note": "Knee injury - Expected back 21 Nov", "xmins_next": 0.0, "xgi90_recent": 0.1,
    }])
    incoming = pd.DataFrame([{
        "web_name": "Fit", "team_id": 1, "position": "MID", "xp_window": 18.5, "status": "a",
        "availability_note": "", "xmins_next": 85.0, "xgi90_recent": 0.6,
    }])

    reasons = move_reasons(outgoing, incoming, make_fixtures(), horizon=2)

    assert reasons[0] == "**Fit** projects **18.5** points over the next 2 gameweeks, against **3.0** for **Hurt**."
    assert "**Hurt** is flagged: Knee injury - Expected back 21 Nov." in reasons
    assert "**Fit** is a nailed starter: about 85 expected minutes next gameweek." in reasons
    assert any(reason.startswith("Easier fixtures") for reason in reasons)
    assert any(reason.startswith("Stronger recent form") for reason in reasons)


def test_move_reasons_mention_bans_and_price_changes() -> None:
    outgoing = pd.DataFrame([{"id": 1, "web_name": "Booked", "team_id": 1, "position": "DEF", "xp_window": 4.0, "status": "a", "xmins_next": 88.0, "xgi90_recent": 0.1, "ban_risk": 1}])
    incoming = pd.DataFrame([{"id": 2, "web_name": "Riser", "team_id": 1, "position": "DEF", "xp_window": 6.0, "status": "a", "xmins_next": 60.0, "xgi90_recent": 0.1, "ban_risk": 0}])

    reasons = move_reasons(outgoing, incoming, make_fixtures(), horizon=1, price_moves={1: (-1, 0), 2: (1, 1)})

    assert "**Booked** is one booking from a 1-match ban." in reasons
    assert "Selling **Booked** now beats the drop: FPL's predictor expects a price fall at the next price update." in reasons
    assert "Buying **Riser** now beats the rise: FPL's predictor expects a price rise within 2 price updates." in reasons


def test_squad_alerts_list_flags_bans_rotation_and_price_falls() -> None:
    squad = make_squad().assign(team_short="ARS", xmins_next=85.0, ban_risk=0, availability_note="")
    squad.loc[squad["id"] == 2, ["status", "availability_note"]] = ["i", "Knee injury - Expected back 21 Nov"]
    squad.loc[squad["id"] == 3, "ban_risk"] = 1
    squad.loc[squad["id"] == 4, "xmins_next"] = 40.0
    squad.loc[squad["id"] == 13, "xmins_next"] = 10.0

    alerts = squad_alerts(squad, price_moves={5: (-1, 0), 6: (1, 0)})

    assert alerts == [
        ":red-badge[:material/personal_injury: Injured] **Player 2** (ARS) · Knee injury - Expected back 21 Nov",
        ":orange-badge[:material/style: Ban risk] **Player 3** (ARS) · One booking from a 1-match ban",
        ":gray-badge[:material/schedule: Rotation risk] **Player 4** (ARS) · about 40 expected minutes next gameweek",
        f":orange-badge[:material/trending_down: Price fall] **Player 5** (ARS) · {price_move_text(-1, 0)}",
    ]


def test_captain_summary_explains_a_close_call() -> None:
    options = pd.DataFrame([
        {"player_id": 1, "web_name": "Diff", "xp": 6.1, "return_chance": 0.55, "fixtures": "LEE (H)", "selected_pct": 8.0},
        {"player_id": 2, "web_name": "Template", "xp": 6.0, "return_chance": 0.5, "fixtures": "CRY (H)", "selected_pct": 70.0},
    ])
    pick = {"captain": 1, "vice": 2, "close_call": True, "safer": 2, "margin": 0.1}

    text = captain_summary(options, pick)

    assert text.startswith("Captain **Diff**: 6.1 xP, 55% chance of a goal or assist (LEE (H)). Vice **Template** (6.0 xP).")
    assert "**Template** is the safer pick at 70% owned, **Diff** the differential at 8%." in text


def test_team_chip_text_covers_play_wait_and_save() -> None:
    row = {"chip": "bboost", "label": "Bench Boost", "stop": 19, "best_gw": 13, "value": 12.4, "average": 9.0, "double": False, "action": "play_now"}

    assert team_chip_text(row, 13).startswith("**Play Bench Boost this week.** GW13 is its best week before it expires after GW19: your bench projects 12.4 pts")
    assert team_chip_text({**row, "chip": "3xc", "label": "Triple Captain", "best_gw": 15, "action": "best_week"}, 13).startswith("**Save Triple Captain for GW15**: your captain projects 12.4 pts")
    assert team_chip_text({**row, "stop": 38, "action": "save"}, 13).startswith("**Save Bench Boost.** Its window runs to GW38")

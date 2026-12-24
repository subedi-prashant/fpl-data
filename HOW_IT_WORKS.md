# How My FPL works

A deep dive into the project: how it is put together, where the data comes from and how it moves, how
expected points are projected, and how those projections become transfer, captain and chip advice.

The [README](README.md) covers setup and usage. This document covers the internals. Line references point
at the code as of commit `c75aa01`.

**Contents**

1. [The short version](#1-the-short-version)
2. [Repository map](#2-repository-map)
3. [Architecture](#3-architecture)
4. [How the data works](#4-how-the-data-works)
5. [How the projection model works](#5-how-the-projection-model-works)
6. [How recommendations work](#6-how-recommendations-work)
7. [Validation: the backtest](#7-validation-the-backtest)
8. [Dashboard pages and what feeds them](#8-dashboard-pages-and-what-feeds-them)
9. [Known limitations and quirks](#9-known-limitations-and-quirks)
10. [Where to change things](#10-where-to-change-things)

---

## 1. The short version

My FPL is a Streamlit app that does the job of a weekly FPL preview video, for your own squad. It reads only
public, unauthenticated FPL API endpoints. You give it a manager ID and it:

1. pulls the league state (players, fixtures, scoring rules, per-gameweek stats) and your public squad,
2. projects **expected points (xP)** for every player in each of the next 8 gameweeks, fixture by fixture,
3. searches legal one- and two-transfer moves, scoring each resulting squad as *best XI + captain + a small
   bench weighting*, with nearer gameweeks weighted more,
4. recommends the move only if it beats the cost of any points hit **and** the value of saving a free
   transfer. Otherwise it tells you to roll the transfer,
5. layers on captaincy, chip timing, Wildcard/Free Hit drafts, squad alerts, price changes and targets.

All the modelling lives in `fpl_data/` as pure pandas/numpy (no Streamlit), so it is unit tested
(93 tests, all passing). The dashboard in `dashboard/` is a thin presentation layer over it.

---

## 2. Repository map

The workspace `C:\Project\My-FPL` holds the app plus AI-tooling folders. Only `fpl-data/` is the
application, and it is its own git repository.

```
My-FPL/
├── fpl-data/                  ← the application (git repo)
│   ├── fpl_data/              ← engine: pure Python, no Streamlit
│   │   ├── client.py          HTTP session, retries, bootstrap cache (CLI path)
│   │   ├── frames.py          raw API JSON → tidy pandas DataFrames
│   │   ├── projections.py     the expected-points model          (756 lines, the core)
│   │   ├── recommendations.py FPL rules + transfer planner        (486 lines)
│   │   ├── advice.py          captain, chips, drafts, prices, targets (305 lines)
│   │   ├── backtest.py        walk-forward model evaluation
│   │   ├── cli.py             `fpl-data` Typer CLI
│   │   ├── models.py          dataclasses for the SQLite path
│   │   ├── storage.py         raw JSON archive + SQLite upserts
│   │   └── analysis.py        legacy SQLite analysis (unused, see §9)
│   ├── dashboard/
│   │   ├── app.py             Streamlit entrypoint: sidebar + st.navigation
│   │   ├── data.py            live API loading + caching → League, Manager, Projections
│   │   ├── ui.py              shared page helpers (manager loading, windows, money)
│   │   ├── components.py      pure HTML/markdown builders (pitch, badges, explanations)
│   │   └── app_pages/         brief, planner, team, review, players, fixtures, injuries
│   ├── tests/                 93 tests; synthetic.py builds a tiny controlled season
│   └── data/                  gitignored: raw JSON + fpl.db from the CLI
├── data/                      stray older copy of the CLI data dir (near-empty DB)
├── .agents/ .claude/ .devin/ .windsurf/   the same UI/UX skill copied per AI tool
└── .playwright-mcp/           browser-automation artefacts
```

---

## 3. Architecture

There are **two independent data paths**. The dashboard never touches SQLite.

```mermaid
flowchart LR
    API[("Public FPL API")]

    subgraph LIVE["Dashboard path: live, in-memory, no database"]
        D["dashboard/data.py<br/>parallel fetch + Streamlit cache"] --> F["fpl_data/frames.py<br/>tidy DataFrames"]
        F --> P["fpl_data/projections.py<br/>xP per player per fixture"]
        P --> R["fpl_data/recommendations.py<br/>FPL rules + transfer planner"]
        P --> A["fpl_data/advice.py<br/>captain, chips, drafts, prices"]
        R --> A
        R --> UI["dashboard/app_pages/*"]
        A --> UI
    end

    subgraph OFFLINE["CLI path: offline archive"]
        C["fpl_data/cli.py"] --> CL["fpl_data/client.py"]
        CL --> S["fpl_data/storage.py<br/>data/raw/*.json + data/fpl.db"]
        C --> BT["fpl_data/backtest.py<br/>reuses frames + projections"]
    end

    API --> D
    API --> CL
```

Design choices that shape everything else:

- **Pure engine, thin UI.** `projections`, `recommendations` and `advice` take DataFrames and return
  DataFrames or dataclasses. Pages only arrange the results. Even the HTML builders in
  `dashboard/components.py` are pure functions so they can be tested without Streamlit.
- **One model feeds every page.** `load_projections()` builds a single `Projections` object per cache
  window. The planner, brief, team view, player table, fixture ticker and injury list all read from it, so
  the pages can't disagree with each other.
- **Money stays in tenths.** FPL prices are integers in tenths of £1m (`55` = £5.5m). Every budget
  calculation stays in tenths. Values are only divided by 10 when displayed (`ui.money`).

---

## 4. How the data works

### 4.1 Sources

| Endpoint | Used by | What the project takes from it |
|---|---|---|
| `bootstrap-static/` | dashboard, CLI, backtest | Players (price, status, news, `chance_of_playing_next_round`, ownership, `scout_risks`, `price_change_projections`, penalty order), teams and strengths, gameweeks (deadlines, `is_next`, averages, most captained), `game_config.scoring`, and `chips` (the chip windows) |
| `fixtures/` | dashboard, CLI, backtest | Every fixture: gameweek, kickoff, scores, `finished`, `finished_provisional`, `started`, FPL's difficulty |
| `event/{gw}/live/` | dashboard, backtest | Per player per gameweek: minutes, starts, goals, assists, xG, xA, xGC, saves, bonus, BPS, cards, `defensive_contribution`, points. **This is the model's main training data.** |
| `entry/{id}/` | dashboard, CLI | Manager profile, rank, `current_event` |
| `entry/{id}/history/` | dashboard, CLI | Per-gameweek transfers, hits, bench points, bank and value, plus chips played |
| `entry/{id}/transfers/` | dashboard, CLI | Every transfer with `element_in_cost`, used to rebuild purchase prices |
| `entry/{id}/event/{gw}/picks/` | dashboard, CLI | The 15-man squad, captain and vice for a gameweek |
| `element-summary/{id}/` | CLI only | Per-player match history (fills the `player_history` table) |

### 4.2 The live path (dashboard)

`dashboard/data.py` assembles three objects:

- **`League`** (`data.py:25`): scoring rules, chip rules, and the teams, players, gameweeks, fixtures and
  per-gameweek stats frames, plus `current_gw` and `next_gw`.
- **`Projections`** (`projections.py:121`): the model output, described in §5.8.
- **`Manager`** (`data.py:51`): profile, squad with sale prices, free transfers, history and transfers.

Load order inside `load_league()` (`data.py:108`):

1. Fetch `bootstrap-static` and `fixtures` in parallel (`_get_all` uses a 4-thread pool and a shared
   `requests.Session`).
2. Build the teams, gameweeks and fixtures frames (`frames.py`).
3. Work out which gameweeks are **finished** and which are **provisional**, meaning FPL hasn't marked them
   finished but at least one match has reached full time (`provisional_gameweeks`, `projections.py:320`).
4. Fetch `event/{gw}/live/` for every finished gameweek (6-hour cache) and every provisional one
   (15-minute cache), then flatten them into one row per player per gameweek (`build_gameweek_stats`,
   `frames.py:192`).

`load_manager()` (`data.py:158`) fetches the profile, history and transfers in parallel, then the picks for
`current_event`, and builds the squad (§4.5).

#### Caching

| Data | Function | Cache | TTL |
|---|---|---|---|
| bootstrap + fixtures | `_fetch_league_payloads` | `cache_data` | 15 min |
| live stats, finished gameweeks | `_fetch_gameweek_stats` | `cache_data` | 6 h. The key is the tuple of finished gameweek ids, so a newly finished gameweek refetches straight away |
| live stats, provisional gameweeks | `_fetch_provisional_stats` | `cache_data` | 15 min |
| `League`, `Projections` | `load_league`, `load_projections` | `cache_resource` (kept in memory, not pickled) | 15 min |
| manager payloads, picks | `_fetch_manager_payloads`, `_fetch_picks` | `cache_data`, 200 managers | 15 min |
| planner results, drafts | `run_planner` (64 entries), `run_draft` (32 entries) | `cache_resource` | 15 min |

The sidebar's **Refresh data** button clears everything (`data.refresh`). The manager ID is bound to the
`?manager=` query parameter, so links go straight to a team.

#### Freshness rules

These three functions make sure the next deadline is planned from the weekend just played:

- **`played_fixtures`** (`projections.py:311`) counts a match as played at full time
  (`finished_provisional`), not a day later when FPL confirms bonus and sets `finished`.
- **`completed_stats`** (`projections.py:327`) drops stats for any team whose match in that gameweek has
  started but not finished, so half-played games never distort per-90 rates.
- **`upcoming_gameweeks`** (`projections.py:149`) starts at FPL's `is_next` gameweek (or the first
  unfinished one) and returns up to `MAX_HORIZON = 8` gameweeks, capped at GW38.

### 4.3 Normalisation (`frames.py`)

`frames.py` turns raw JSON into flat frames with stable column names and safe types. String numbers like
`"5.3"` go through `_float`, missing values get defaults, and timestamps become UTC datetimes.

| Frame | One row per | Notable columns |
|---|---|---|
| `build_players` | player | `position` (GKP/DEF/MID/FWD), `now_cost` (tenths), `cost_change_start`, `status` (`a` available, `d` doubtful, `i` injured, `s` suspended, `u` unavailable, `n` not eligible), `chance_of_playing`, `news`, `news_added`, `selected_pct`, `scout_risks` (list), `price_change_projections` (list of `{offset, projected_percent}`), `penalties_order` |
| `build_teams` | club | `strength_overall_*`, `strength_attack_*`, `strength_defence_*` |
| `build_fixtures` | fixture | `gw`, `team_h_id`, `team_a_id`, scores, `finished`, `finished_provisional`, `started`, `kickoff_time` |
| `build_gameweeks` | gameweek | `deadline_time`, `finished`, `is_current`, `is_next`, `average_entry_score`, `most_captained` |
| `build_gameweek_stats` | player × gameweek | the 16 stats in `GAMEWEEK_STAT_COLUMNS`. Double gameweeks are summed by FPL into one row |

### 4.4 The offline path (CLI + SQLite)

`fpl-data fetch-all | fetch-players | fetch-fixtures | refresh | fetch-manager | list-seasons | backtest`
(`cli.py`).

- **`FPLClient`** (`client.py:39`) uses one `requests.Session` with 5 retries and exponential backoff on
  429/5xx. It caches `bootstrap_static.json` on disk with a TTL (6 h by default; `refresh` forces 0) and
  sleeps 0.3 s between `element-summary` calls to be polite. With roughly 600 players, `fetch-all` takes a
  few minutes.
- **`Storage`** (`storage.py:158`) archives every response as timestamped JSON in `data/raw/` and upserts
  dataclass rows (`models.py`) into SQLite with `INSERT OR REPLACE`. Tables: `teams`, `players`,
  `fixtures`, `gameweeks`, `player_history`, `user_profile`, `user_team`, `user_transfers`,
  `user_history`, `user_seasons`.
- **`backtest`** does not use SQLite. It fetches bootstrap, fixtures and every finished gameweek's live
  stats, then runs the same `frames` → `projections` pipeline as the dashboard (§7).

`analysis.py` holds SQL-backed helpers from the original DB-mode dashboard. Nothing imports it any more.

### 4.5 Data derived for your squad

The public API doesn't give sale prices or free transfers, so the engine rebuilds them.

**Purchase price** (`infer_purchase_prices`, `recommendations.py:52`): the cost on your latest transfer *in*
of that player, ignoring Free Hit weeks because the squad reverts. If you never transferred them in, they
have been held since your first squad, so the price is `now_cost − cost_change_start`, the season-start
price.

**Sale price** (`calculate_selling_price`, `recommendations.py:44`): this is the FPL rule. You keep half of
any rise, rounded down, and take the whole of any fall.

| Bought | Now | You sell for |
|---|---|---|
| £6.0m | £6.3m | £6.1m |
| £6.0m | £6.4m | £6.2m |
| £6.0m | £5.7m | £5.7m |

**Free transfers** (`infer_free_transfers`, `recommendations.py:166`) are replayed from the gameweek
history. You have 1 after GW1, then each deadline gives
`min(5, max(previous − transfers_used, 0) + 1)`. Wildcard and Free Hit weeks keep the bank and add 1.
For example, transfers of 0, 0, 1, 0 and 3 in GW1–5 give 1 → 2 → 2 → 3 → **1**. Transfers already made for
the upcoming deadline aren't public, so the planner lets you override the count.

**Squad validity** (`validate_squad`, `recommendations.py:117`) checks 15 unique players, 2/5/5/3 by
position and at most 3 per club. The brief and planner stop with a message if FPL returns anything else.

---

## 5. How the projection model works

Entry point: `project_players()` (`projections.py:655`). It follows the component approach of public FPL
models such as AIrsenal. The idea is to model the *team* match first, then each player's *share* of it,
then apply FPL's scoring rules term by term.

```mermaid
flowchart TD
    S["Per-gameweek stats<br/>(event/live)"] --> CS["completed_stats<br/>drop in-progress matches"]
    CS --> TX["team_fixture_xg<br/>team xG per played fixture"]
    TX --> TR["fit_team_ratings<br/>Poisson attack/defence/home"]
    TR --> TF["build_team_fixtures<br/>xG for/against, CS%, difficulty<br/>per upcoming fixture"]
    CS --> PR["_player_rates<br/>per-90 rates + price prior<br/>+ FPL-assist scaling"]
    CS --> MM["_minutes_model<br/>P(start), mins, P(60)"]
    PL["Player status, news,<br/>scout_risks"] --> AV["fixture_availability<br/>per fixture"]
    TF --> SC["Scoring per player per fixture<br/>appearance, goals, assists, CS,<br/>conceded, saves, DC, bonus, cards"]
    PR --> SC
    MM --> SC
    AV --> SC
    SC --> OUT["Projections<br/>by_fixture → by_gameweek → players"]
```

### 5.1 Team model: how good is each fixture?

`fit_team_ratings` (`projections.py:395`) fits a **Poisson regression** on every played match, with one row
per team per match:

```
log E[goals for team i vs team j] = intercept + home·[i at home] + attack_i − defence_j
```

- **Target**: `0.7 × team xG + 0.3 × actual goals` (`team_xg_weight`). Team xG for a fixture is the sum of
  its players' xG that gameweek, split evenly if the team played twice (`team_fixture_xg`,
  `projections.py:350`).
- **Recency**: each match is weighted `0.5^(age / 12 gameweeks)` (`team_half_life`).
- **Regularisation**: a Gaussian prior (ridge penalty) pulls ratings toward FPL's own strengths, so
  early-season ratings stay sensible. Each rating's prior is worth 6 matches (`team_prior_matches`), and home
  advantage is held close to 0.2 by a much stronger prior. FPL currently returns `0` for the attack and defence strengths, so the
  prior falls back to the centred log of `strength_overall_*` scaled by 0.4 (`_strength_prior`,
  `projections.py:367`).
- **Solver**: Newton–Raphson, at most 50 iterations, with attack and defence re-centred to mean zero
  afterwards.

`build_team_fixtures` (`projections.py:466`) then gives every upcoming fixture, from each team's side:

- `xg_for`, `xg_against`: expected goals from the ratings (`TeamRatings.expected_goals`)
- `cs_prob`: P(0 conceded) under a negative binomial (see §5.5)
- `difficulty` (1–5) from expected goal difference, using cut-offs at +0.7, +0.25, −0.25 and −0.7.
  For example, a difference of +1.0 → 1 (very easy), 0 → 3, −1.0 → 5. This is **the model's** difficulty,
  not FPL's static FDR, and it is what the Fixtures page colours.

### 5.2 Player rates: what does a player produce per 90?

`_player_rates` (`projections.py:521`) estimates seven per-90 rates: xG, xA, saves, defensive contributions
(CBIT/CBIRT), bonus, yellow cards and red cards.

```
rate = (Σ_w stat  +  prior × 5) / (Σ_w minutes/90  +  5)
```

- `Σ_w` is a recency-weighted sum over gameweeks, `0.5^(age / 4)` (`form_half_life`).
- **Price prior** (`_price_prior`, `projections.py:499`): within each position, a minutes-weighted linear
  fit of the rate against price, over players with 270+ minutes (at least 8 needed, otherwise
  `FALLBACK_RATES`). The fit is clipped to 0.25×–3× the positional mean. The prior is worth 5 × 90 =
  **450 pseudo-minutes** (`prior_minutes`), so a few big games don't make a £4.5m defender look like a
  £7m one, and players with few minutes are priced sensibly.
- **FPL-assist scaling** (`assist_multipliers`, `projections.py:543`): FPL awards assists that Opta's xA
  doesn't count (rebounds, deflections, penalties won). xA is multiplied per position by
  `(FPL assists + 1.25×20) / (xA + 20)` measured over this season. For 2026/27 GW1–11 this came to about
  1.1× for defenders, 1.3× for midfielders and 3.0× for forwards.

### 5.3 Minutes model: will he play, and for how long?

`_minutes_model` (`projections.py:565`) uses recency weighting `0.5^(age / 3)` (`minutes_half_life`) and
counts only gameweeks where the team actually played:

| Output | Meaning | Prior |
|---|---|---|
| `p_start` | P(starts a fixture) | Start share regressed on price per position, clipped to 0.05–0.75 and worth 0.5 weeks (`_start_share_prior`) |
| `p_sub` | P(comes off the bench) | 0.1, worth 0.5 weeks. Capped at `1 − p_start` |
| `mins_start` | minutes when starting | the league average for the position over single-fixture starts (keepers ≈ 90), worth one start |
| `mins_sub` | minutes as a sub | 20, capped at 45 |
| `p60_start` | P(60+ minutes when starting) | the positional average |

Rotation-prone players end up with lower `p_start` and fewer expected minutes, so they project lower.

### 5.4 Availability: is he fit for this fixture?

`fixture_availability` (`projections.py:232`) returns a probability for each upcoming fixture in kickoff
order. These are real outputs for six weekly fixtures:

| Situation | Rule | Fixtures 1→6 |
|---|---|---|
| Available (`a`) | 1.0 | 1, 1, 1, 1, 1, 1 |
| Doubtful 75% | `1 − (1 − chance) × 0.5^n`, recovering week by week | 0.75, 0.875, 0.94, 0.97, 0.98, 0.99 |
| Injured, news says "Expected back 09 Jan" | 0 before the date, 0.8 on the first match back, then 1 | 0, 0, 0.8, 1, 1, 1 |
| Injured, no date | 0 for three fixtures, then ramps up to a 0.6 cap | 0, 0, 0, 0.2, 0.4, 0.6 |
| Suspended, no date | assumed to be a one-match ban | 0, 1, 1, 1, 1, 1 |
| Unavailable / not eligible | 0 | 0, 0, 0, 0, 0, 0 |

Two more adjustments are applied on top:

- **Return dates** come from the news text (`parse_return_date`, `projections.py:205`) using a regex for
  "expected back / suspended until / back on / returns on" + day + month. If that date falls more than 45
  days before the news was posted, it is assumed to mean next year.
- **Loan restrictions** (`scout_risks` with `loan_ineligible`) set availability to 0 for those gameweeks.
- **Ban risk**: if FPL flags a player as one booking from a ban (`suspension_risk`), `_ban_probability`
  (`projections.py:281`) chains P(first booking) through each fixture from his yellow-card rate and
  expected minutes. Each booking puts the following 1, 2 or 3 fixtures at risk, but only up to the Premier
  League cut-offs (GW19 for a 1-match ban, GW32 for 2 matches, GW38 for 3).

### 5.5 Scoring: turning all of that into points

Once the team, rate, minutes and availability parts exist, each player × fixture row is scored with FPL's
**live** rules (`scoring_from_bootstrap` reads `game_config.scoring`, with defaults in `DEFAULT_SCORING`).
This is the block at `projections.py:682–719`:

```
p_start = availability × p_start        p_sub  = availability × p_sub
p_play  = min(1, p_start + p_sub)       p60    = p_start × p60_start
xmins   = p_start × mins_start + p_sub × mins_sub
attack_mult  = fixture xG_for     / team's neutral baseline xG_for
defence_mult = fixture xG_against / team's neutral baseline xG_against
```

| Component | Formula (per fixture) |
|---|---|
| Appearance | `2 × p60 + 1 × (p_play − p60)` |
| Goals | `xG90 × xmins/90 × attack_mult × goal points (GK 10, DEF 6, MID 5, FWD 4)` |
| Assists | `xA90 × xmins/90 × attack_mult × 3` |
| Clean sheet | `p60 × P(0 conceded while on the pitch) × CS points (GK/DEF 4, MID 1)` |
| Goals conceded | `p_start × E[floor(conceded / 2)] × −1` (GK/DEF) |
| Saves (GK) | `p_start × E[floor(saves / 3)]`, with the save mean scaled by `defence_mult` |
| Defensive contribution | `p_start × P(CBIT ≥ 10 for DEF, CBIRT ≥ 12 for MID/FWD) × 2` |
| Bonus | `bonus90 × xmins/90 × √attack_mult` for MID/FWD, or `√(CS% / baseline CS%)` for GK/DEF |
| Cards | `(yc90 × −1 + rc90 × −3) × xmins/90` |

"While on the pitch" scales expected goals conceded by `mins_start / 90`.

**Why a negative binomial?** Saves, defensive actions and goals conceded vary more from match to match than a
Poisson allows (in 2026/27 the variance of defensive contributions was about twice their mean). That matters
most for **thresholds**. The model uses dispersion 6 for defensive contributions, 8 for saves and 5 for goals
(`count_pmf`, `projections.py:164`). For a player averaging 5 CBIT:

| | Poisson | Negative binomial |
|---|---|---|
| P(CBIT ≥ 10) at mean 5 | 3.2% | **8.2%** |
| P(clean sheet) at 1.2 expected goals against | 30.1% | **34.1%** |

Results are summed per gameweek, so **double gameweeks add up naturally and blanks are zero**.

### 5.6 Worked example

Here is a nailed defender at home against a weak side. The inputs are illustrative, and each component was
computed by calling the model's own helper functions:

| Input | Value |
|---|---|
| Team xG for / against this fixture | 1.80 / 0.85 (neutral baselines both 1.35) |
| `p_start`, `p_sub`, `mins_start`, `p60_start` | 0.92, 0.04, 88, 0.95 |
| Per 90: xG, xA (after assist scaling), CBIT, bonus, yellows | 0.10, 0.12, 11.0, 0.30, 0.15 |

| Derived | Value |
|---|---|
| `p60` / `p_play` / `xmins` | 0.874 / 0.96 / 81.8 |
| attack multiplier | 1.333 |
| P(clean sheet while on pitch) | 46.4% |
| P(CBIT ≥ 10) | 53.8% |

| Component | xP |
|---|---|
| Appearance | +1.83 |
| Goals | +0.73 |
| Assists | +0.44 |
| Clean sheet | +1.62 |
| Goals conceded | −0.21 |
| Defensive contribution | +0.99 |
| Bonus | +0.33 |
| Cards | −0.15 |
| **Total** | **5.58** |

For a defender like this, about 80% of the projection (4.44 of 5.58) comes from appearance, clean sheet
and defensive contribution points, not attacking returns. That is why the model sometimes prefers a nailed defender to a
cheap forward.

### 5.7 Model settings (`ModelConfig`, `projections.py:72`)

| Setting | Default | Effect |
|---|---|---|
| `form_half_life` | 4.0 GW | How fast per-90 output forgets old games |
| `minutes_half_life` | 3.0 GW | How fast start and minutes patterns update |
| `prior_minutes` | 450 | Weight of the price-based prior on per-90 rates |
| `team_half_life` | 12.0 GW | Recency weighting of the team model |
| `team_xg_weight` | 0.7 | xG vs goals blend in the team-model target |
| `team_prior_matches` | 6.0 | Pull of team ratings toward FPL strengths |
| `home_advantage_prior` | 0.2 | Log home advantage, held firmly |
| `doubtful_recovery` | 0.5 | How fast doubtful players recover per fixture |
| `goals_dispersion` / `dc_dispersion` / `saves_dispersion` | 5 / 6 / 8 | Negative binomial shapes (`None` = Poisson) |
| `assist_prior_ratio`, `assist_prior_xa` | 1.25, 20 | FPL-assist scaling and its shrinkage |
| `start_prior_strength`, `start_prior_cap` | 0.5, 0.75 | Start-probability prior |

These defaults were chosen with the walk-forward backtest (§7). Re-run `fpl-data backtest` before changing
them.

### 5.8 Model output (`Projections`)

| Attribute | Contents |
|---|---|
| `gameweeks` | The projected gameweeks (up to 8) |
| `by_fixture` | One row per player per upcoming fixture with every `pts_*` component, `availability`, `xmins`, `p_play` |
| `by_gameweek` | Summed per player per gameweek, with the fixture label(s) and the hardest difficulty |
| `players` | One row per player: `xp_gw{N}`, `xp_next`, `xp_total`, `xmins_next`, `availability_next`, `availability_note`, `return_date`, `ban_risk`, `p_start`, `xg90`/`xa90`, `recent_points` (last 5), `xgi90_recent` (last 4) |
| `team_fixtures` | Per team per upcoming fixture: `xg_for`, `xg_against`, `cs_prob`, `difficulty`, label |
| `ratings` | The fitted `TeamRatings` |
| `xp_matrix()` | **player × gameweek matrix of xP: the single input to every recommendation** |

---

## 6. How recommendations work

Every recommendation is a question about the xP matrix: *which squad, line-up or chip week scores the most
projected points, after FPL's costs?*

```mermaid
flowchart LR
    XP["xp_matrix()<br/>player × gameweek"] --> EV["Squad evaluator<br/>best XI + captain + bench, decayed"]
    EV --> PL["plan_transfers<br/>score legal 1–2 moves"]
    PL --> DEC{"net_gain > 0 ?"}
    DEC -- yes --> MOVE["Recommend move"]
    DEC -- no --> ROLL["Roll the transfer"]
    PL --> DR["draft_squad<br/>hill-climb, unlimited free swaps"]
    DR --> WC["Wildcard / Free Hit call"]
    XP --> LU["suggest_lineup<br/>formation, captain, bench"]
    LU --> CH["team_chip_values → plan_team_chips<br/>Bench Boost / Triple Captain week"]
    XP --> CAP["captain_options / captain_pick"]
```

### 6.1 How a squad is scored (`_SquadEvaluator`, `recommendations.py:225`)

For each gameweek *g* in the window:

```
value_g = best GK
        + best outfield 10 across the 8 legal formations (3-4-3 … 5-4-1)
        + captain (the squad's top xP counted a second time)
        + 0.03 × backup GK
        + 0.21 / 0.06 / 0.002 × outfield bench, sorted by xP
```

Then the window total is `Σ 0.84^k × value_g`. The bench weights and the 0.84 decay come from the
open-source FPL optimisation tools (Solio Analytics). The bench weights stand for how often each bench spot
actually gets autosubbed on. The decay says a projection *k* weeks out is less certain. Over a 5-week window
the weights are **1, 0.84, 0.71, 0.59, 0.50**, so the window counts like about 3.6 "full" weeks.

The evaluator is vectorised. It pre-sorts the squad's xP by position into prefix sums, then for each
candidate inserts the 1–2 incoming players and reads off the top-k sums for every formation, every
gameweek and every candidate at once, so each outgoing player's candidates are scored in a single numpy
pass instead of rebuilding the squad for every one.

### 6.2 The transfer planner (`plan_transfers`, `recommendations.py:343`)

**Candidates**

- The pool is players you don't own whose status is in `allowed_statuses` (`{"a"}` by default; the
  planner's toggle adds doubtful) and whose decay-weighted xP is above 0, sorted by weighted xP.
- **One transfer**: for each outgoing player, walk the same-position pool in weighted-xP order and keep
  the first **30** that are affordable (`cost ≤ sale price + bank`) and keep the 3-per-club limit. Score
  them all and keep the best 25.
- **Two transfers** (when `max_transfers = 2`): for each position, a shortlist of the top 10 by weighted
  xP plus the top 10 by weighted xP per £. For every pair of outgoing players, try every shortlisted
  incoming pair that fits the combined budget and club limit. Keep the best 3 per outgoing pair. Two-move
  combinations are checked together, so one move can free the budget for the other.

**Costs** (`transfer_costs`, `recommendations.py:186`)

- **Hits**: each transfer beyond your free transfers costs 4 points.
- **Free-transfer value**: rolling a transfer banks one more, up to 5, and a banked transfer is worth
  `FREE_TRANSFER_VALUE = 1.5` points. A move is charged for the banked transfers it gives up.

| Moves | Free transfers | Hits | Hit cost | Free-transfer value given up |
|---|---|---|---|---|
| 1 | 1 | 0 | 0 | 1.5 |
| 2 | 1 | 1 | 4 | 1.5 |
| 1 | 2 | 0 | 0 | 1.5 |
| 2 | 2 | 0 | 0 | 3.0 |
| 1 | 5 | 0 | 0 | **0** (at the cap, a transfer you don't use is lost anyway) |

**The two numbers shown for each move**

| Column | Formula | Purpose |
|---|---|---|
| `points_gain`, shown as **Projected gain** | raw (undecayed) squad xP gain − hit cost | Easy to read: points over the window |
| `net_gain`, shown as **Decision value** | **decayed** squad xP gain − hit cost − free-transfer value given up | **The decision.** Moves are sorted by it |

`TransferPlan.best` (`recommendations.py:220`) is the top move with `net_gain > 0`. If none qualifies, the
app says **roll the transfer**. So with 1 free transfer a single move needs more than **+1.5** decayed
points to be recommended, and a two-move plan with a −4 hit needs more than **+5.5**. A move can show a
positive Projected gain and still lose to rolling. The UI says so explicitly.

Gains are measured at **squad level**, not player against player. A good incoming player who would sit on
your bench adds very little, and selling a benched player who never starts costs very little. That's why
the planner sometimes suggests a move that looks odd in a player-against-player comparison.

### 6.3 Line-up and captain for one gameweek

`suggest_lineup` (`recommendations.py:303`) tries the 8 formations and keeps the highest-scoring XI. The
captain is the top starter by xP and the vice is second. The bench order is the backup GK first, then
outfielders by xP. It drives the My team pitch, the planner's suggested roles and the chip values.

### 6.4 The Gameweek brief (`advice.py`, `dashboard/app_pages/brief.py`)

The brief runs all of the following for your squad over the default 5-gameweek window.

**Transfer**: `plan_transfers` with your inferred free transfers. Two-move plans are considered only if you
have 2 or more free transfers.

**Captain** (`captain_options`, `advice.py:44`; `captain_pick`, `advice.py:58`)

- Your top 5 players by next-gameweek xP, each with a **return chance**: P(at least one goal or FPL
  assist) = `1 − e^(−λ)`, where λ is the expected goals plus expected FPL assists for that fixture
  (`return_chances`, `advice.py:34`). Doubles multiply the blank probabilities.
- If the top two are within **0.3 xP**, it's flagged as a close call. The more-owned player is named the
  *safer* pick for protecting rank and the other the *differential*.

**Chips** (`chip_windows`, `advice.py:77`)

- Chip windows come from `bootstrap-static.chips`: since 2025/26 there are two sets, GW1–19 and GW20–38.
  Each chip is marked used, expired, available or later. If the bootstrap has no chip list, the app
  assumes one of each chip for the whole season.
- **Bench Boost / Triple Captain** (`team_chip_values` → `plan_team_chips`, `advice.py:118` and `:138`):
  for each projected gameweek (all 8, not just 5), the BB value is your suggested bench's xP and the TC
  value is your captain's xP. Then:
  - if the chip's window **closes inside the projections**, the best projected week is the plan, so the
    chip isn't wasted;
  - if the window runs **past the projections**, the chip is saved for a double gameweek unless the best
    projected week already is one;
  - both chips can't share a week. The chip that gains less over its own next-best week moves to that week.
- **Wildcard** (`draft_squad`, `advice.py:205`): a **hill-climb**. It starts from your squad and repeatedly
  applies the planner's best free one- or two-player swap (15 free transfers, no free-transfer value)
  until no swap gains 0.1 points or 20 rounds pass. Budget, positions and club limits are enforced on every
  step. Players you sell go at your sale price, and players it buys sell back at cost. Then
  `wildcard_call` (`advice.py:250`) decides:
  - `last_chance` in the chip's final gameweek;
  - `consider` if the draft beats your best normal transfer by **15+ points** over the window
    (`WILDCARD_GAIN_THRESHOLD`, about six good transfers);
  - `soon` with 3 or fewer gameweeks left;
  - otherwise `hold`.
- **Free Hit**: `squad_fixture_summary` (`advice.py:260`) counts blanks and doubles in your squad for each
  gameweek. The Free Hit draft is the same hill-climb run over a single gameweek you pick.

**Squad alerts** (`squad_alerts`, `components.py:120`): flagged players, starters under 60 expected minutes
(rotation risk), players one booking from a ban, and predicted price falls.

**Prices** (`price_outlook`, `advice.py:270`): FPL's own predictor (`price_change_projections`). The first
update where progress passes ±100% is when a change is expected, and the brief lists the most-owned risers
and fallers at the next update. FPL calls it a guide, not a guarantee.

**Targets** (`top_targets`, `advice.py:289`): the top 3 per position you don't own by window xP, plus 2 per
position under 10% ownership as differentials.

### 6.5 "Why this move"

`move_reasons` (`components.py:172`) turns the model inputs into plain-language reasons. These are fixed
rules, not text generated by a language model:

| Reason | Shown when |
|---|---|
| Projected points in vs out | always |
| Outgoing player flagged / rotation risk / ban risk | status not `a` / under 55 expected minutes / `ban_risk > 0` |
| Beat a price fall or rise | FPL's predictor expects the change |
| Incoming player is a nailed starter | 75+ expected minutes |
| Easier or tougher fixtures | model difficulty differs by at least 0.4 |
| Stronger recent form | xGI per 90 over the last 4 gameweeks up by at least 0.15 (not keepers) |

---

## 7. Validation: the backtest

`fpl_data/backtest.py` runs a **walk-forward** test. For each finished gameweek *G* it:

1. rebuilds every player's season-to-date totals from gameweeks before *G* only (`players_as_of`) and hides
   all results from *G* onward (`fixtures_as_of`);
2. projects *G* with the xP model, and with the previous heuristic for comparison (`legacy_projection`:
   `0.55·form + 0.30·PPG + 0.15·ep_next`, scaled by FPL difficulty and minutes share);
3. scores both against actual points, for players who played in the three gameweeks before *G*.

It reports RMSE, MAE, Spearman rank correlation, and the actual points of each model's top 20 picks.

**Results, GW4–16 of 2026/27** (13 gameweeks, about 378 players each, rerun on 2026-12-24):

| Metric | Legacy heuristic | xP model | Better in |
|---|---|---|---|
| RMSE (points per player-gameweek) | 2.862 | **2.721** | 12 of 13 GWs |
| MAE | 1.955 | **1.905** | 11 of 13 GWs |
| Spearman rank correlation | 0.422 | **0.463** | 13 of 13 GWs |
| Top-20 picks, actual points per GW | 89.7 | **102.2** | 12 of 13 GWs |

Ranking matters most for transfer decisions, and that's where the model is clearly ahead: better rank
correlation every week and about 12.5 more points per gameweek from its top 20. The test **understates** the
real gain because historical injury flags aren't published, so every player is treated as available.
Availability is a big part of the live model.

Reproduce it with:

```powershell
cd fpl-data
.\.venv\Scripts\python.exe -m fpl_data.cli backtest --from-gw 4
```

---

## 8. Dashboard pages and what feeds them

| Page | File | Engine calls |
|---|---|---|
| Gameweek brief | `app_pages/brief.py` | `plan_transfers`, `captain_options`/`captain_pick`, `chip_windows`, `team_chip_values`, `plan_team_chips`, `draft_squad`, `wildcard_call`, `squad_fixture_summary`, `price_outlook`, `top_targets`, `squad_alerts` |
| Transfer planner | `app_pages/planner.py` | `plan_transfers` (window 1/3/5, free transfers, 1–2 moves, position, forced sale, doubtful toggle), `suggest_lineup`, `move_reasons`, `squad_alerts` |
| My team | `app_pages/team.py` | `suggest_lineup`, `render_pitch` (projection or last-gameweek points) |
| Decision review | `app_pages/review.py` | No model. Raw public history: points vs average, hits, bench points, transfers, chips |
| Players | `app_pages/players.py` | `projections.players` with window xP, xP per £, recent form, expected minutes |
| Fixtures | `app_pages/fixtures.py` | `projections.team_fixtures`: difficulty, attack (xG) or defence (CS%) views |
| Injuries & news | `app_pages/injuries.py` | Flagged players with `return_date` mapped to the first gameweek back, and injury-discounted xP |

Pages are registered in `dashboard/app.py` through `st.navigation`, and their file names are their URL paths.
`ui.require_manager()` shows the onboarding empty state on "Your team" pages until a valid manager ID loads.

---

## 9. Known limitations and quirks

These are worth knowing before trusting a recommendation or changing the code.

**Modelling**

1. **The planner searches a pruned set, not every legal move.** Single moves consider the top 30 affordable
   candidates per outgoing player. Pairs use a shortlist of at most 20 per position. In practice the best
   single move is almost always found, but an unusual pair outside the shortlist can be missed.
2. **It plans at most two transfers, one deadline at a time.** There is no multi-week sequencing (such as
   "roll now, two moves next week"). The 1.5-point free-transfer value is a stand-in for that future
   flexibility.
3. **Drafts are a local search.** The Wildcard and Free Hit drafts hill-climb from your squad; they aren't a
   full optimiser. A from-scratch rebuild could find a little more, and the UI says so.
4. **Defensive contributions aren't adjusted for the opponent.** Goals, assists, bonus and saves scale with
   the fixture, but CBIT/CBIRT uses only the player's own rate.
5. **Double gameweeks in the team fit**: a team's gameweek xG is split evenly across its two matches.
6. **Return dates rely on English news phrasing.** Other wording falls back to the status and
   chance-of-playing rules. A suspension with no date is assumed to be one match.
7. **Chip values assume your current squad.** Transfers before then will change them.

**Data**

8. **Your squad is as of the last deadline.** Transfers already made for the next deadline aren't public,
   so the squad and free-transfer count can be stale. The planner lets you override free transfers.
9. **The backtest can't see historical injuries** (see §7).

**Code and repository**

10. `analysis.py` is legacy and unused. Its `optimal_team_suggestion` is a greedy form-and-difficulty
    heuristic that builds a 14-player squad with one keeper. Don't build on it.
11. `ManagerProfile.season` (`models.py:196`) stores FPL's `current_event` (a gameweek number), not the
    season year. This only affects the SQLite `user_profile.season` column.
12. The root-level `My-FPL/data/` folder is an older, near-empty copy. The CLI's real data directory is
    `fpl-data/data/`.
13. Streamlit hot-reloads page scripts but not `dashboard/data.py`, `ui.py` or `components.py`. Restart
    the server after editing those.

---

## 10. Where to change things

| To change… | Edit |
|---|---|
| Model calibration (half-lives, priors, dispersion) | `ModelConfig`, `projections.py:72`. Re-run the backtest |
| Scoring rules | Read live from the API. Defaults are in `DEFAULT_SCORING`, `projections.py:30` |
| Bench weights, decay, free-transfer value, hit cost | Constants at `recommendations.py:11–18` |
| How many candidates the planner tries | `PlannerSettings.single_candidates` / `pair_candidates`, `recommendations.py:200` |
| Captain close-call margin | `captain_pick(close_margin=0.3)`, `advice.py:58` |
| When a Wildcard is "worth considering" | `WILDCARD_GAIN_THRESHOLD`, `advice.py:29` |
| Projection horizon / window choices | `MAX_HORIZON` in `dashboard/data.py:20`; `HORIZON_OPTIONS`, `DEFAULT_HORIZON` in `dashboard/ui.py` |
| Cache lifetimes | `CACHE_TTL` and the decorators in `dashboard/data.py` |
| "Why this move" wording or rules | `move_reasons`, `dashboard/components.py:172` |
| Squad alert rules | `squad_alerts`, `dashboard/components.py:120` |
| Add a page | New file in `dashboard/app_pages/`, registered in the `pages` dict in `dashboard/app.py` |

Tests live in `tests/`. `tests/synthetic.py` builds a small, fully controlled season in raw API shape (4 teams,
3 played and 3 upcoming gameweeks), so model behaviour can be asserted exactly. HTTP is mocked with
`responses`. Run them with:

```powershell
cd fpl-data
.\.venv\Scripts\python.exe -m pytest -q
```

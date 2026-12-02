"""Build opponent-adjusted team and player rates from data/raw."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import polars as pl

from simbball.reports import (
    Injury,
    canonical_team,
    load_depth_charts,
    load_injuries,
    load_returns,
    match_person,
    match_players,
    person_hits,
    resolve_team,
)
from simbball.teams import TeamInfo, load_directory

# Games of league-average prior mixed into team ratings. The 2026-27
# sample before a given night is only ~10 games, so this keeps one hot
# week from dominating the projection. Team offense, defense, and pace
# stay on this season: last year's roster is a different team.
TEAM_PRIOR_GAMES = 6
# Rookies, and anyone without a prior-season sample, shrink toward the
# league by this many minutes.
PLAYER_PRIOR_MIN = 96.0
DECAY = 0.90
# A player who appeared in any of the team's recent games stays on the
# roster. The injury file only removes someone it lists as out or doubtful.
# It does not have to name a healthy player for him to be included.
# returns.txt puts back a player who has been out long enough to fall off
# that window, including someone with no games this season.
ROSTER_GAMES = 8
_POSITIONS = ("PG", "SG", "SF", "PF", "C")
# Less than one recent start, so a real replacement beats the depth chart
# and the chart only fills a spot the box scores never covered.
_DEPTH_BONUS = (0.25, 0.15, 0.08)
# Veteran skills shrink toward the player's own 2023-24 through 2025-26
# line. Recent seasons count more. Going further back starts describing
# a different player.
HISTORY_WINDOWS = (
    ("2025-10-01", 1.00),
    ("2024-10-01", 0.55),
    ("2023-10-01", 0.30),
)


@dataclass
class Player:
    person_id: int
    first: str
    last: str
    jersey: str
    usage: float
    p3: float
    fg2: float
    fg3: float
    ft: float
    oreb: float
    dreb: float
    ast: float
    stl: float
    blk: float
    pf: float
    target_sec: float
    starter: bool
    guard: bool
    center: bool
    # Listed in returns.txt. He may have no recent games, so a copied
    # night from this season has to be given his minutes.
    returning: bool = False

    @property
    def last_upper(self) -> str:
        return self.last.upper()


@dataclass
class TeamModel:
    team_id: int
    city: str
    name: str
    abbrev: str
    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    ink: tuple[int, int, int]
    players: list[Player]
    starter_idx: list[int]
    ortg: float
    drtg: float
    pace: float
    p_tov: float
    p_sfl: float
    p_shot: float
    oreb_share: float
    dreb_share: float
    blk_per_miss: float
    steal_share: float
    tov_forced: float
    games: int
    # Observed regulation lineups from this season's substitutions.
    # Each night is (date, players who appeared, 96 five-man slots, early exits).
    rotations: list = field(default_factory=list)
    assist2: float = 0.57
    assist3: float = 0.80


@dataclass
class League:
    ppg: float
    poss: float
    ortg: float
    fga: float
    fg3a: float
    fta: float
    tov: float
    oreb: float
    fg2: float
    fg3: float
    ft: float
    p3: float
    oreb_share: float
    dreb_share: float
    blk_per_miss: float
    steal_share: float
    tov_forced: float
    home_court: float
    score_sd: float
    matchups: object | None = None


@dataclass
class ScheduledGame:
    game_id: str
    tip_est: str
    arena: str
    home_id: int
    away_id: int


@dataclass
class World:
    as_of: date
    league: League
    teams: dict[int, TeamModel]
    games: list[ScheduledGame]


def _clean_jersey(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _flag(value) -> bool:
    return str(value).strip() in {"1", "1.0"}


def _is_out(comment) -> bool:
    if comment is None:
        return False
    text = str(comment).strip()
    if not text or "Rest" in text or text.startswith("DNP"):
        return False
    return True


def _shrink(value: float, sample: float, prior: float, prior_n: float) -> float:
    return (value + prior_n * prior) / (sample + prior_n)


def load_schedule(raw: Path, day: date) -> list[ScheduledGame]:
    key = day.isoformat()
    found: dict[str, ScheduledGame] = {}
    for name in (
        "LeagueSchedule26_27.csv",
        "LeagueSchedule25_26.csv",
        "LeagueSchedule24_25.csv",
    ):
        path = raw / name
        if not path.exists():
            continue
        frame = pl.read_csv(path, infer_schema_length=5000, ignore_errors=True)
        lower = {c.lower(): c for c in frame.columns}
        date_col = lower.get("gamedatetimeest")
        id_col = lower.get("gameid")
        if not date_col or not id_col:
            continue
        home_col = lower.get("hometeamid") or lower.get("hometeamid")
        away_col = lower.get("awayteamid") or lower.get("awayteamid")
        if home_col is None or away_col is None:
            continue
        home_city = lower.get("hometeamcity")
        home_name = lower.get("hometeamname")
        arena = lower.get("arenaname")
        city = lower.get("arenacity")
        for row in frame.iter_rows(named=True):
            stamp = str(row[date_col])
            if not stamp.startswith(key):
                continue
            game_id = str(row[id_col])
            arena_bits = []
            if arena and row.get(arena):
                arena_bits.append(str(row[arena]))
            if city and row.get(city):
                arena_bits.append(str(row[city]))
            found[game_id] = ScheduledGame(
                game_id=game_id,
                tip_est=stamp,
                arena=", ".join(arena_bits),
                home_id=int(row[home_col]),
                away_id=int(row[away_col]),
            )
    games = list(found.values())
    games.sort(key=lambda g: g.tip_est)
    return games


def _read_player_logs(raw: Path, day: date) -> pl.DataFrame:
    numeric = [
        "points",
        "assists",
        "blocks",
        "steals",
        "fieldGoalsAttempted",
        "fieldGoalsMade",
        "threePointersAttempted",
        "threePointersMade",
        "freeThrowsAttempted",
        "freeThrowsMade",
        "reboundsDefensive",
        "reboundsOffensive",
        "reboundsTotal",
        "foulsPersonal",
        "turnovers",
        "home",
        "win",
    ]
    overrides = {col: pl.Float64 for col in numeric}
    overrides.update(
        {
            "numMinutes": pl.Utf8,
            "plusMinusPoints": pl.Utf8,
            "fieldGoalsPercentage": pl.Utf8,
            "threePointersPercentage": pl.Utf8,
            "freeThrowsPercentage": pl.Utf8,
            "comment": pl.Utf8,
            "startingPosition": pl.Utf8,
        }
    )
    logs = pl.scan_csv(
        raw / "PlayerStatistics.csv",
        schema_overrides=overrides,
        ignore_errors=True,
    ).filter(
        (pl.col("gameType") == "Regular Season")
        & (pl.col("gameDateTimeEst") >= "2026-10-01")
        & (pl.col("gameDateTimeEst") < day.isoformat())
    ).with_columns(
        pl.col("numMinutes").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("comment").fill_null(""),
        pl.col("startingPosition").fill_null(""),
    ).collect()
    stat_cols = [c for c in numeric if c not in {"home", "win"}]
    logs = logs.with_columns([pl.col(c).fill_null(0.0) for c in stat_cols])
    return logs


def _league_player_priors(league: League) -> dict[str, float]:
    return {
        "usage": (league.fga + 0.44 * league.fta + league.tov) / 240.0,
        "p3": league.p3,
        "fg2": league.fg2,
        "fg3": league.fg3,
        "ft": league.ft,
        "oreb": league.oreb / 240.0,
        "dreb": 32.0 / 240.0,
        "ast": 26.0 / 240.0,
        "stl": 8.4 / 240.0,
        "blk": 5.0 / 240.0,
        "pf": 20.0 / 240.0,
    }


def _history_priors(raw: Path, league: League) -> dict[int, dict]:
    """Personal skill prior from the three seasons before 2026-27.

    Shooting and per-minute rates are regressed toward this season's league
    average, so a short prior sample cannot overwhelm a real one.
    """
    numeric = {
        "fieldGoalsAttempted": "fga",
        "fieldGoalsMade": "fgm",
        "threePointersAttempted": "fg3a",
        "threePointersMade": "fg3m",
        "freeThrowsAttempted": "fta",
        "freeThrowsMade": "ftm",
        "reboundsOffensive": "oreb",
        "reboundsDefensive": "dreb",
        "assists": "ast",
        "steals": "stl",
        "blocks": "blk",
        "turnovers": "tov",
        "foulsPersonal": "pf",
    }
    overrides = {col: pl.Float64 for col in numeric}
    overrides.update({"numMinutes": pl.Utf8, "personId": pl.Int64, "gameDateTimeEst": pl.Utf8, "gameType": pl.Utf8})
    weight = pl.when(pl.col("gameDateTimeEst") >= HISTORY_WINDOWS[0][0]).then(HISTORY_WINDOWS[0][1])
    for start, value in HISTORY_WINDOWS[1:]:
        weight = weight.when(pl.col("gameDateTimeEst") >= start).then(value)
    weight = weight.otherwise(HISTORY_WINDOWS[-1][1])
    frame = (
        pl.scan_csv(raw / "PlayerStatistics.csv", schema_overrides=overrides, ignore_errors=True)
        .filter(
            (pl.col("gameType") == "Regular Season")
            & (pl.col("gameDateTimeEst") >= HISTORY_WINDOWS[-1][0])
            & (pl.col("gameDateTimeEst") < "2026-10-01")
        )
        .with_columns(
            pl.col("numMinutes").cast(pl.Float64, strict=False).fill_null(0.0).alias("numMinutes"),
            weight.alias("w"),
            *[pl.col(src).fill_null(0.0) for src in numeric],
        )
        .filter(pl.col("numMinutes") > 0)
        .group_by("personId")
        .agg(
            [(pl.col("w") * pl.col("numMinutes")).sum().alias("min")]
            + [(pl.col("w") * pl.col(src)).sum().alias(dst) for src, dst in numeric.items()]
        )
        .collect()
    )
    league_prior = _league_player_priors(league)
    priors: dict[int, dict] = {}
    for row in frame.iter_rows(named=True):
        minutes = float(row["min"])
        if minutes <= 0:
            continue
        anchor = 400.0
        fga = float(row["fga"])
        fg3a = float(row["fg3a"])
        fta = float(row["fta"])
        fg2a = max(fga - fg3a, 0.0)
        fg2m = float(row["fgm"]) - float(row["fg3m"])
        usage_events = fga + 0.44 * fta + float(row["tov"])

        def per_minute(total: float, key: str) -> float:
            return (total + anchor * league_prior[key]) / (minutes + anchor)

        priors[int(row["personId"])] = {
            "minutes": minutes,
            "usage": (usage_events + anchor * league_prior["usage"]) / (minutes + anchor),
            "p3": _shrink(fg3a, fga, league_prior["p3"], 80.0),
            "fg2": _shrink(fg2m, fg2a, league_prior["fg2"], 100.0),
            "fg3": _shrink(float(row["fg3m"]), fg3a, league_prior["fg3"], 80.0),
            "ft": _shrink(float(row["ftm"]), fta, league_prior["ft"], 40.0),
            "oreb": per_minute(float(row["oreb"]), "oreb"),
            "dreb": per_minute(float(row["dreb"]), "dreb"),
            "ast": per_minute(float(row["ast"]), "ast"),
            "stl": per_minute(float(row["stl"]), "stl"),
            "blk": per_minute(float(row["blk"]), "blk"),
            "pf": per_minute(float(row["pf"]), "pf"),
        }
    return priors


def _team_games(logs: pl.DataFrame) -> pl.DataFrame:
    grouped = logs.group_by(["gameId", "playerteamId"]).agg(
        [
            pl.col("gameDateTimeEst").first(),
            pl.col("opponentteamId").first(),
            pl.col("home").max(),
            pl.col("playerteamCity").first(),
            pl.col("playerteamName").first(),
            pl.col("numMinutes").sum().alias("minutes"),
            pl.col("points").sum().alias("pts"),
            pl.col("fieldGoalsAttempted").sum().alias("fga"),
            pl.col("fieldGoalsMade").sum().alias("fgm"),
            pl.col("threePointersAttempted").sum().alias("fg3a"),
            pl.col("threePointersMade").sum().alias("fg3m"),
            pl.col("freeThrowsAttempted").sum().alias("fta"),
            pl.col("freeThrowsMade").sum().alias("ftm"),
            pl.col("reboundsOffensive").sum().alias("oreb"),
            pl.col("reboundsDefensive").sum().alias("dreb"),
            pl.col("assists").sum().alias("ast"),
            pl.col("steals").sum().alias("stl"),
            pl.col("blocks").sum().alias("blk"),
            pl.col("turnovers").sum().alias("tov"),
            pl.col("foulsPersonal").sum().alias("pf"),
        ]
    )
    opp = grouped.select(
        [
            pl.col("gameId"),
            pl.col("playerteamId").alias("opponentteamId"),
            pl.col("pts").alias("opp_pts"),
            pl.col("fga").alias("opp_fga"),
            pl.col("fgm").alias("opp_fgm"),
            pl.col("fg3a").alias("opp_fg3a"),
            pl.col("fg3m").alias("opp_fg3m"),
            pl.col("fta").alias("opp_fta"),
            pl.col("oreb").alias("opp_oreb"),
            pl.col("dreb").alias("opp_dreb"),
            pl.col("tov").alias("opp_tov"),
            pl.col("minutes").alias("opp_minutes"),
        ]
    )
    return grouped.join(opp, on=["gameId", "opponentteamId"], how="inner")


def _league_from_games(games: pl.DataFrame) -> tuple[League, dict]:
    g = games.height
    def mean(col: str) -> float:
        return float(games[col].mean())

    fga = mean("fga")
    fgm = mean("fgm")
    fg3a = mean("fg3a")
    fg3m = mean("fg3m")
    fta = mean("fta")
    ftm = mean("ftm")
    oreb = mean("oreb")
    dreb = mean("dreb")
    tov = mean("tov")
    pts = mean("pts")
    minutes = mean("minutes")
    opp_dreb = mean("opp_dreb")
    opp_oreb = mean("opp_oreb")
    opp_fga = mean("opp_fga")
    opp_fgm = mean("opp_fgm")
    opp_tov = mean("opp_tov")
    opp_minutes = mean("opp_minutes")
    blk = mean("blk")
    stl = mean("stl")
    poss = fga - oreb + tov + 0.44 * fta
    pace = poss * 240.0 / max(minutes, 1.0)
    misses = max(fga - fgm, 1.0)
    opp_misses = max(opp_fga - opp_fgm, 1.0)
    opp_poss = opp_fga - opp_oreb + opp_tov + 0.44 * mean("opp_fta")
    live_oreb = oreb + opp_dreb
    live_dreb = dreb + opp_oreb
    fg2a = max(fga - fg3a, 1.0)
    fg2m = fgm - fg3m
    home = games.filter(pl.col("home") == 1)
    if home.height:
        home_court = float((home["pts"] - home["opp_pts"]).mean())
    else:
        home_court = 1.8
    league = League(
        ppg=pts,
        poss=pace,
        ortg=pts / poss * 100.0,
        fga=fga * 240.0 / max(minutes, 1.0),
        fg3a=fg3a * 240.0 / max(minutes, 1.0),
        fta=fta * 240.0 / max(minutes, 1.0),
        tov=tov * 240.0 / max(minutes, 1.0),
        oreb=oreb * 240.0 / max(minutes, 1.0),
        fg2=fg2m / fg2a,
        fg3=fg3m / max(fg3a, 1.0),
        ft=ftm / max(fta, 1.0),
        p3=fg3a / max(fga, 1.0),
        oreb_share=oreb / max(live_oreb, 1.0),
        dreb_share=dreb / max(live_dreb, 1.0),
        blk_per_miss=blk / opp_misses,
        steal_share=stl / max(tov, 1.0),
        tov_forced=opp_tov / max(opp_poss, 1.0),
        home_court=home_court,
        score_sd=12.0,
    )
    raw = {
        "poss": poss,
        "trips": poss + oreb,
        "fga": fga,
        "fg3a": fg3a,
        "fta": fta,
        "tov": tov,
        "oreb": oreb,
        "minutes": minutes,
        "pts": pts,
        "opp_pts": mean("opp_pts"),
        "opp_poss": opp_poss,
        "opp_minutes": opp_minutes,
    }
    return league, raw


def _weighted_team_row(rows: list[dict], league: League, league_raw: dict) -> dict:
    rows = sorted(rows, key=lambda r: r["gameDateTimeEst"], reverse=True)
    weights = [DECAY ** i for i in range(len(rows))]
    wsum = sum(weights) or 1.0

    def wmean(key: str) -> float:
        return sum(w * float(r[key]) for w, r in zip(weights, rows)) / wsum

    minutes = wmean("minutes")
    scale = 240.0 / max(minutes, 1.0)
    fga = wmean("fga") * scale
    fgm = wmean("fgm") * scale
    fg3a = wmean("fg3a") * scale
    fg3m = wmean("fg3m") * scale
    fta = wmean("fta") * scale
    ftm = wmean("ftm") * scale
    oreb = wmean("oreb") * scale
    dreb = wmean("dreb") * scale
    tov = wmean("tov") * scale
    pts = wmean("pts") * scale
    stl = wmean("stl") * scale
    blk = wmean("blk") * scale
    opp_pts = wmean("opp_pts") * (240.0 / max(wmean("opp_minutes"), 1.0))
    opp_fga = wmean("opp_fga") * scale
    opp_fgm = wmean("opp_fgm") * scale
    opp_oreb = wmean("opp_oreb") * scale
    opp_dreb = wmean("opp_dreb") * scale
    opp_tov = wmean("opp_tov") * scale
    opp_fta = wmean("opp_fta") * scale
    poss = fga - oreb + tov + 0.44 * fta
    opp_poss = opp_fga - opp_oreb + opp_tov + 0.44 * opp_fta
    k = TEAM_PRIOR_GAMES
    poss_s = _shrink(poss, 1.0, league.poss, k)  # already per game; mix k games
    # _shrink(value, sample=1, prior, k) treats the weighted mean as one observation.
    # Use the real game count as the sample size.
    n = float(len(rows))
    poss_s = _shrink(poss * n, n, league.poss, k) / 1.0
    poss_s = (poss * n + league.poss * k) / (n + k)
    pts_s = (pts * n + league.ppg * k) / (n + k)
    opp_pts_s = (opp_pts * n + league.ppg * k) / (n + k)
    opp_poss_s = (opp_poss * n + league.poss * k) / (n + k)
    fga_s = (fga * n + league.fga * k) / (n + k)
    fg3a_s = (fg3a * n + league.fg3a * k) / (n + k)
    fta_s = (fta * n + league.fta * k) / (n + k)
    tov_s = (tov * n + league.tov * k) / (n + k)
    oreb_s = (oreb * n + league.oreb * k) / (n + k)
    live_oreb = oreb + opp_dreb
    live_dreb = dreb + opp_oreb
    oreb_share = _shrink(oreb, live_oreb, league.oreb_share, 80.0)
    dreb_share = _shrink(dreb, live_dreb, league.dreb_share, 80.0)
    misses_against = max(opp_fga - opp_fgm, 1.0)
    blk_per_miss = _shrink(blk, misses_against, league.blk_per_miss, 40.0)
    # Share of opponent turnovers that become steals.
    steal_share = _shrink(stl, max(opp_tov, 1.0), league.steal_share, 30.0)
    tov_forced = (opp_tov * n + league.tov_forced * league.poss * k) / max(opp_poss * n + league.poss * k, 1.0)
    trips = poss_s + oreb_s
    # Shooting-foul trips are the FTA that are not and-1s. About 3 and-1s
    # per game leave the rest as 2-shot (or rare 3-shot) trips.
    sfl_trips = max((fta_s - 3.0) / 2.08, 1.0)
    p_tov = tov_s / trips
    p_sfl = sfl_trips / trips
    p_shot = fga_s / trips
    total = p_tov + p_sfl + p_shot
    return {
        "ortg": pts_s / poss_s * 100.0,
        "drtg": opp_pts_s / opp_poss_s * 100.0,
        "pace": poss_s,
        "p_tov": p_tov / total,
        "p_sfl": p_sfl / total,
        "p_shot": p_shot / total,
        "oreb_share": oreb_share,
        "dreb_share": dreb_share,
        "blk_per_miss": blk_per_miss,
        "steal_share": steal_share,
        "tov_forced": tov_forced,
        "games": len(rows),
        "fg2": (fgm - fg3m) / max(fga - fg3a, 1.0),
        "fg3": fg3m / max(fg3a, 1.0),
        "ft": ftm / max(fta, 1.0),
        "p3": fg3a / max(fga, 1.0),
        "city": rows[0]["playerteamCity"],
        "name": rows[0]["playerteamName"],
    }


def _best_position(slots: list[tuple[str, int]] | None) -> str | None:
    if not slots:
        return None
    return min(slots, key=lambda item: (item[1], _POSITIONS.index(item[0])))[0]


def _rank_at(slots: list[tuple[str, int]] | None, position: str | None) -> int | None:
    if not slots or position is None:
        return None
    ranks = [rank for pos, rank in slots if pos == position]
    return min(ranks) if ranks else None


def _depth_charts(raw: Path, directory: dict[int, TeamInfo], names_by_team: dict[int, list[tuple[int, str, str]]]) -> dict[int, dict[int, list[tuple[str, int]]]]:
    path = raw / "depth-charts.txt"
    if not path.exists():
        return {}
    full_names = {team_id: f"{info.city} {info.name}" for team_id, info in directory.items()}
    by_team: dict[int, dict[int, list[tuple[str, int]]]] = {}
    slots_by_label: dict[str, list] = {}
    for slot in load_depth_charts(path):
        slots_by_label.setdefault(slot.team, []).append(slot)
    for label, slots in slots_by_label.items():
        resolved = resolve_team(label, list(full_names.values()))
        if resolved is None:
            continue
        team_id = next(team_id for team_id, name in full_names.items() if name == resolved)
        chart: dict[int, list[tuple[str, int]]] = {}
        people = names_by_team.get(team_id, [])
        for slot in slots:
            person_id = match_person(slot.name, people)
            if person_id is None:
                continue
            chart.setdefault(person_id, []).append((slot.position, slot.rank))
        by_team[team_id] = chart
    return by_team


def _choose_starters(
    players: list[Player],
    by_player: dict[int, list[dict]],
    game_ids: list,
    held_out: set[int],
    chart: dict[int, list[tuple[str, int]]],
) -> None:
    """Pick the five who usually start. An injured starter's spot goes to whoever has started when he sat, with the depth chart used when that sample is thin."""
    available = {player.person_id for player in players}
    age = {game_id: index for index, game_id in enumerate(reversed(game_ids))}
    weights: dict[int, float] = {}
    started_in: dict[object, set[int]] = {}
    for person_id, games in by_player.items():
        weight = 0.0
        for game in games:
            if not str(game.get("startingPosition") or "").strip():
                continue
            weight += DECAY ** age.get(game["gameId"], len(game_ids))
            started_in.setdefault(game["gameId"], set()).add(person_id)
        if weight > 0:
            weights[person_id] = weight

    ranked = sorted(
        (person_id for person_id in available | held_out if weights.get(person_id, 0.0) > 0),
        key=lambda person_id: (weights[person_id], -person_id),
        reverse=True,
    )
    usual = ranked[:5]
    holes = sorted((person_id for person_id in usual if person_id not in available), key=lambda person_id: weights[person_id], reverse=True)
    chosen = [person_id for person_id in usual if person_id in available]

    for hole in holes:
        position = _best_position(chart.get(hole))
        charted = sorted(
            (
                (_rank_at(chart.get(person_id), position), person_id)
                for person_id in available
                if person_id not in chosen and _rank_at(chart.get(person_id), position) is not None
            ),
            key=lambda item: (item[0], item[1]),
        )
        bonus = {
            person_id: _DEPTH_BONUS[index] if index < len(_DEPTH_BONUS) else 0.04
            for index, (_, person_id) in enumerate(charted)
        }
        best_id = None
        best_key = None
        for person_id in available:
            if person_id in chosen:
                continue
            history = 0.0
            for game_id, starters in started_in.items():
                if hole in starters or person_id not in starters:
                    continue
                history += DECAY ** age.get(game_id, len(game_ids))
            score = history + bonus.get(person_id, 0.0)
            if score <= 0:
                continue
            key = (score, history, -(_rank_at(chart.get(person_id), position) or 99))
            if best_key is None or key > best_key:
                best_key = key
                best_id = person_id
        if best_id is not None:
            chosen.append(best_id)

    chosen_ids = set(chosen)
    for player in players:
        player.starter = player.person_id in chosen_ids


def _season_floor(stamp: str) -> str:
    year = int(stamp[:4])
    month = int(stamp[5:7])
    start_year = year if month >= 10 else year - 1
    return f"{start_year}-10-01"


def _latest_team_ids(raw: Path, person_ids: set[int], day: date) -> dict[int, int]:
    if not person_ids:
        return {}
    frame = (
        pl.scan_csv(
            raw / "PlayerStatistics.csv",
            schema_overrides={"personId": pl.Int64, "playerteamId": pl.Float64, "gameDateTimeEst": pl.Utf8},
            ignore_errors=True,
        )
        .filter(
            pl.col("personId").is_in(list(person_ids))
            & pl.col("gameDateTimeEst").is_not_null()
            & (pl.col("gameDateTimeEst") < day.isoformat())
        )
        .group_by("personId")
        .agg(pl.col("playerteamId").sort_by("gameDateTimeEst").last())
        .collect()
    )
    found: dict[int, int] = {}
    for row in frame.iter_rows(named=True):
        team_id = row["playerteamId"]
        if team_id is None:
            continue
        found[int(row["personId"])] = int(team_id)
    return found


def _prior_minutes(raw: Path, person_ids: set[int]) -> dict[int, float]:
    """Average minutes from the last games of the most recent season he played."""
    if not person_ids:
        return {}
    frame = (
        pl.scan_csv(
            raw / "PlayerStatistics.csv",
            schema_overrides={
                "personId": pl.Int64,
                "numMinutes": pl.Utf8,
                "gameDateTimeEst": pl.Utf8,
                "gameType": pl.Utf8,
            },
            ignore_errors=True,
        )
        .filter(
            pl.col("personId").is_in(list(person_ids))
            & (pl.col("gameType") == "Regular Season")
            & pl.col("gameDateTimeEst").is_not_null()
            & (pl.col("gameDateTimeEst") < "2026-10-01")
        )
        .with_columns(pl.col("numMinutes").cast(pl.Float64, strict=False).fill_null(0.0))
        .filter(pl.col("numMinutes") > 0)
        .select(["personId", "gameDateTimeEst", "numMinutes"])
        .collect()
    )
    found: dict[int, float] = {}
    for person_id in person_ids:
        rows = frame.filter(pl.col("personId") == person_id).sort("gameDateTimeEst")
        if rows.is_empty():
            continue
        start = _season_floor(str(rows["gameDateTimeEst"][-1]))
        sample = rows.filter(pl.col("gameDateTimeEst") >= start).tail(ROSTER_GAMES)
        found[person_id] = float(sample["numMinutes"].mean())
    return found


def _resolve_returns(
    raw: Path,
    day: date,
    directory: dict[int, TeamInfo],
    people: list[tuple[int, str, str]],
) -> tuple[dict[int, int], list[str]]:
    """person_id -> team_id for returns.txt, plus lines that matched nobody."""
    lines = load_returns(raw / "returns.txt")
    if not lines:
        return {}, []
    full_names = [f"{info.city} {info.name}" for info in directory.values()]
    team_of = {f"{info.city} {info.name}": team_id for team_id, info in directory.items()}
    current: int | None = None
    pending: list[tuple[int | None, str, set[int]]] = []
    unmatched: list[str] = []
    for line in lines:
        resolved = resolve_team(line, full_names)
        hits = person_hits(line, people)
        if resolved is not None and len(hits) != 1:
            current = team_of[resolved]
            continue
        if not hits:
            unmatched.append(line)
            continue
        pending.append((current, line, hits))
    needed = {person_id for _, _, hits in pending for person_id in hits}
    latest = _latest_team_ids(raw, needed, day)
    assigned: dict[int, int] = {}
    for team_id, line, hits in pending:
        choices = set(hits)
        if len(choices) > 1 and team_id is not None:
            on_team = {person_id for person_id in choices if latest.get(person_id) == team_id}
            if on_team:
                choices = on_team
        if len(choices) != 1:
            unmatched.append(line)
            continue
        person_id = next(iter(choices))
        destination = team_id if team_id is not None else latest.get(person_id)
        if destination is None or destination not in directory:
            unmatched.append(line)
            continue
        assigned[person_id] = destination
    return assigned, unmatched


def _seat_returners(players: list[Player], chart: dict[int, list[tuple[str, int]]]) -> None:
    """A returning player who is first on the depth chart at his position starts."""
    wanted: list[int] = []
    for player in players:
        if not player.returning:
            continue
        position = _best_position(chart.get(player.person_id))
        if _rank_at(chart.get(player.person_id), position) != 1:
            continue
        player.starter = True
        wanted.append(player.person_id)
    protected = set(wanted)
    while wanted:
        starters = [player for player in players if player.starter]
        if len(starters) <= 5:
            return
        demote = [player for player in starters if player.person_id not in protected]
        if not demote:
            return

        def key(player: Player) -> tuple:
            worst = None
            for person_id in wanted:
                position = _best_position(chart.get(person_id))
                rank = _rank_at(chart.get(player.person_id), position)
                if rank is None:
                    continue
                worst = rank if worst is None else max(worst, rank)
            return (worst is None, -(worst or 0), player.target_sec)

        demote.sort(key=key)
        demote[0].starter = False


def _player_pool(
    logs: pl.DataFrame,
    team_id: int,
    info: dict,
    career: dict[int, dict],
    held_out: set[int] | None = None,
    cleared: set[int] | None = None,
    latest_team: dict[int, int] | None = None,
    name_map: dict[int, tuple[str, bool, bool]] | None = None,
    chart: dict[int, list[tuple[str, int]]] | None = None,
    coming_back: dict[int, float] | None = None,
    return_names: dict[int, tuple[str, str]] | None = None,
    short_games: set[tuple[str, int]] | None = None,
) -> list[Player]:
    held_out = held_out or set()
    cleared = cleared or set()
    latest_team = latest_team or {}
    name_map = name_map or {}
    chart = chart or {}
    coming_back = coming_back or {}
    return_names = return_names or {}
    short_games = short_games or set()
    team_logs = logs.filter(pl.col("playerteamId") == team_id).sort("gameDateTimeEst")
    games = (
        team_logs.select(["gameId", "gameDateTimeEst"])
        .unique()
        .sort("gameDateTimeEst")
    )
    game_ids = games["gameId"].to_list()
    last_ids = set(game_ids[-ROSTER_GAMES:])
    by_player: dict[int, list[dict]] = {}
    for row in team_logs.iter_rows(named=True):
        by_player.setdefault(int(row["personId"]), []).append(row)

    # Anyone who appeared in a recent game is on the team. The injury
    # report sits the players it lists. A healthy player does not have to
    # be named there, and one missing box-score row does not drop him.
    roster: list[dict] = []
    for person_id, games_played in by_player.items():
        if person_id in held_out:
            continue
        if latest_team.get(person_id, team_id) != team_id:
            continue
        recent = [game for game in games_played if game["gameId"] in last_ids]
        if not recent and person_id not in cleared:
            continue
        row = dict(recent[-1] if recent else games_played[-1])
        meta = name_map.get(person_id)
        if meta:
            row["_guard"] = "1" if meta[1] else "0"
            row["_center"] = "1" if meta[2] else "0"
        else:
            row["_guard"] = "0"
            row["_center"] = "0"
        roster.append(row)

    players: list[Player] = []
    for row in roster:
        pid = int(row["personId"])
        season_logs = by_player.get(pid, [])
        rate_num = {k: 0.0 for k in ("min", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pts")}
        rate_w = 0.0
        minute_samples: list[float] = []
        censored_recent = False
        # Walk team games from newest so the decay matches the team model.
        order = {gid: i for i, gid in enumerate(reversed(game_ids))}
        for game in season_logs:
            if game["gameId"] not in last_ids and float(game["numMinutes"]) <= 0:
                continue
            played_on = str(game.get("gameDateTimeEst") or "")[:10]
            left_early = (played_on, pid) in short_games
            # A scratch is a night he sat. It does not pull down the minutes
            # he plays when he is in the game.
            if game["gameId"] in last_ids and not _is_out(game["comment"]) and float(game["numMinutes"]) > 0:
                if left_early:
                    censored_recent = True
                else:
                    minute_samples.append(float(game["numMinutes"]))
            if float(game["numMinutes"]) <= 0 or _is_out(game["comment"]):
                continue
            w = DECAY ** order.get(game["gameId"], 8)
            rate_w += w
            mins = float(game["numMinutes"])
            rate_num["min"] += w * mins
            for src, dst in (
                ("fieldGoalsAttempted", "fga"),
                ("fieldGoalsMade", "fgm"),
                ("threePointersAttempted", "fg3a"),
                ("threePointersMade", "fg3m"),
                ("freeThrowsAttempted", "fta"),
                ("freeThrowsMade", "ftm"),
                ("reboundsOffensive", "oreb"),
                ("reboundsDefensive", "dreb"),
                ("assists", "ast"),
                ("steals", "stl"),
                ("blocks", "blk"),
                ("turnovers", "tov"),
                ("foulsPersonal", "pf"),
                ("points", "pts"),
            ):
                rate_num[dst] += w * float(game[src])
        if not minute_samples and (pid in cleared or censored_recent):
            for game in reversed(season_logs):
                played_on = str(game.get("gameDateTimeEst") or "")[:10]
                if (played_on, pid) in short_games:
                    continue
                if float(game["numMinutes"]) > 0 and not _is_out(game["comment"]):
                    minute_samples.append(float(game["numMinutes"]))
                if len(minute_samples) >= ROSTER_GAMES:
                    break
        if not minute_samples:
            continue
        target = sum(minute_samples) / len(minute_samples)
        minutes = rate_num["min"]
        players.append(
            _make_player(row, info, rate_num, minutes, target, False, career.get(pid))
        )
    present = {player.person_id for player in players}
    empty = {key: 0.0 for key in ("min", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pts")}
    for pid, target in coming_back.items():
        if pid in present:
            continue
        if pid in held_out or target <= 0 or career.get(pid) is None:
            continue
        meta = name_map.get(pid, ("", False, False))
        first, last = return_names.get(pid, (meta[0], ""))
        row = {
            "personId": pid,
            "firstName": first or meta[0],
            "lastName": last,
            "_guard": "1" if meta[1] else "0",
            "_center": "1" if meta[2] else "0",
        }
        players.append(_make_player(row, info, dict(empty), 0.0, target, False, career.get(pid)))
    for player in players:
        if player.person_id in coming_back:
            player.returning = True
    _choose_starters(players, by_player, game_ids, held_out, chart)
    _seat_returners(players, chart)
    return players


def _make_player(row: dict, info: dict, num: dict, minutes: float, target_min: float, started: bool, skill: dict | None) -> Player:
    fga = num["fga"]
    fg3a = num["fg3a"]
    fta = num["fta"]
    fg2a = max(fga - fg3a, 0.0)
    fg2m = num["fgm"] - num["fg3m"]
    usage_events = fga + 0.44 * fta + num["tov"]
    # A veteran shrinks toward his own prior seasons. Usage uses a shorter
    # memory than shooting, because role changes faster than touch.
    if skill is not None:
        prior = skill
        minute_n = 480.0
        usage_n = 160.0
        n_p3, n_fg2, n_fg3, n_ft = 150.0, 180.0, 120.0, 80.0
    else:
        prior = info["priors"]
        minute_n = PLAYER_PRIOR_MIN
        usage_n = PLAYER_PRIOR_MIN
        n_p3, n_fg2, n_fg3, n_ft = 30.0, 60.0, 40.0, 25.0

    def per_minute(total: float, key: str, anchor: float) -> float:
        return (total + anchor * prior[key]) / (minutes + anchor)

    return Player(
        person_id=int(row["personId"]),
        first=str(row["firstName"]),
        last=str(row["lastName"]),
        jersey="",
        usage=max(0.02, per_minute(usage_events, "usage", usage_n)),
        p3=_shrink(fg3a, fga, prior["p3"], n_p3),
        fg2=_shrink(fg2m, fg2a, prior["fg2"], n_fg2),
        fg3=_shrink(num["fg3m"], fg3a, prior["fg3"], n_fg3),
        ft=_shrink(num["ftm"], fta, prior["ft"], n_ft),
        oreb=max(0.01, per_minute(num["oreb"], "oreb", minute_n)),
        dreb=max(0.02, per_minute(num["dreb"], "dreb", minute_n)),
        ast=max(0.01, per_minute(num["ast"], "ast", minute_n)),
        stl=max(0.01, per_minute(num["stl"], "stl", minute_n)),
        blk=max(0.005, per_minute(num["blk"], "blk", minute_n)),
        pf=max(0.02, per_minute(num["pf"], "pf", minute_n)),
        target_sec=max(0.0, target_min * 60.0),
        starter=started,
        guard=_flag(row.get("_guard")),
        center=_flag(row.get("_center")),
    )


def _finish_roster(players: list[Player], jerseys: dict[int, str], names: dict[int, tuple[str, bool, bool]]) -> tuple[list[Player], list[int]]:
    for player in players:
        first, guard, center = names.get(player.person_id, (player.first, player.guard, player.center))
        player.first = first or player.first
        player.guard = guard
        player.center = center
        player.jersey = jerseys.get(player.person_id, "")
    starters = [p for p in players if p.starter]
    if len(starters) < 5:
        rest = sorted((p for p in players if not p.starter), key=lambda p: p.target_sec, reverse=True)
        starters = starters + rest[: 5 - len(starters)]
    if len(starters) > 5:
        starters = sorted(starters, key=lambda p: p.target_sec, reverse=True)[:5]
    starter_ids = {p.person_id for p in starters}
    for player in players:
        player.starter = player.person_id in starter_ids
    pool = [p for p in players if p.starter or p.target_sec >= 4 * 60]
    if len(pool) < 8:
        pool = sorted(players, key=lambda p: p.target_sec, reverse=True)[:8]
    if len(pool) < 5:
        raise RuntimeError("Rotation has fewer than 5 available players")
    if len(pool) > 11:
        must = [p for p in pool if p.starter]
        bench = sorted((p for p in pool if not p.starter), key=lambda p: p.target_sec, reverse=True)
        pool = must + bench[: 11 - len(must)]
    # A played-game average ignores the nights a bench player sat, so the
    # raw targets can sum to more than 48 minutes. Take that excess off the
    # low end. A player whose games are 30 minutes keeps 30. Minutes left
    # open by someone who is out stay with whoever played them on the copied
    # night, instead of being spread onto the stars.
    team_min = 240.0 * 60.0
    total = sum(p.target_sec for p in pool)
    if total <= 0:
        for player in pool:
            player.target_sec = team_min / len(pool)
    elif total > team_min:
        extra = total - team_min
        bench = sorted((player for player in pool if player.target_sec < 24.0 * 60.0), key=lambda player: player.target_sec)
        for player in bench:
            if extra <= 0:
                break
            cut = min(player.target_sec, extra)
            player.target_sec -= cut
            extra -= cut
        total = sum(player.target_sec for player in pool)
        if extra > 0 and total > 0:
            scale = team_min / total
            for player in pool:
                player.target_sec *= scale
    cap = 38.0 * 60.0
    for _ in range(8):
        over = [player for player in pool if player.target_sec > cap + 0.5]
        if not over:
            break
        extra = sum(player.target_sec - cap for player in over)
        for player in over:
            player.target_sec = cap
        under = [player for player in pool if player.target_sec < cap - 1.0]
        room = sum(cap - player.target_sec for player in under)
        if not under or room <= 0:
            break
        for player in under:
            player.target_sec += extra * (cap - player.target_sec) / room
    used: set[str] = set()
    for player in pool:
        jersey = player.jersey
        if not jersey or jersey in used:
            n = player.person_id % 98 + 1
            while str(n) in used:
                n = n % 99 + 1
            jersey = str(n)
        player.jersey = jersey
        used.add(jersey)

    def starter_key(player: Player):
        role = 0 if player.guard and not player.center else (2 if player.center and not player.guard else 1)
        return (role, -player.usage)

    starter_players = sorted((p for p in pool if p.starter), key=starter_key)
    bench_players = sorted((p for p in pool if not p.starter), key=lambda p: p.target_sec, reverse=True)
    ordered = starter_players + bench_players
    index = {p.person_id: i for i, p in enumerate(ordered)}
    starter_idx = [index[p.person_id] for p in starter_players]
    return ordered, starter_idx


def build_world(raw: Path, day: date | None = None) -> World:
    day = day or datetime.now().astimezone().date()
    directory = load_directory(raw)
    schedule = [g for g in load_schedule(raw, day) if g.home_id in directory and g.away_id in directory]
    logs = _read_player_logs(raw, day)
    games = _team_games(logs)
    league, league_raw = _league_from_games(games)
    from simbball.matchups import build_matchup_book

    league.matchups = build_matchup_book(raw, day)
    from simbball.stints import load_court

    court = load_court(raw, day)
    history = _history_priors(raw, league)
    players_file = pl.read_csv(
        raw / "Players.csv",
        schema_overrides={
            "personId": pl.Int64,
            "jersey": pl.Utf8,
            "guard": pl.Utf8,
            "forward": pl.Utf8,
            "center": pl.Utf8,
            "firstName": pl.Utf8,
            "lastName": pl.Utf8,
        },
        ignore_errors=True,
    )
    jersey_map: dict[int, str] = {}
    name_map: dict[int, tuple[str, bool, bool]] = {}
    for row in players_file.iter_rows(named=True):
        pid = int(row["personId"])
        jersey_map[pid] = _clean_jersey(row.get("jersey"))
        name_map[pid] = (str(row.get("firstName") or ""), _flag(row.get("guard")), _flag(row.get("center")))

    needed = {g.home_id for g in schedule} | {g.away_id for g in schedule}
    injury_path = raw / "injuries.txt"
    injuries_by_team: dict[str, list[Injury]] = {}
    if injury_path.exists():
        for injury in load_injuries(injury_path):
            injuries_by_team.setdefault(canonical_team(injury.team), []).append(injury)
    names_by_team: dict[int, list[tuple[int, str, str]]] = {}
    for row in logs.select(["playerteamId", "personId", "firstName", "lastName"]).unique().iter_rows(named=True):
        names_by_team.setdefault(int(row["playerteamId"]), []).append(
            (int(row["personId"]), str(row["firstName"] or ""), str(row["lastName"] or ""))
        )
    everyone = [
        (int(row["personId"]), str(row.get("firstName") or ""), str(row.get("lastName") or ""))
        for row in players_file.iter_rows(named=True)
    ]
    returning, return_misses = _resolve_returns(raw, day, directory, everyone)
    return_names = {person_id: (first, last) for person_id, first, last in everyone if person_id in returning}
    prior_minutes = _prior_minutes(raw, set(returning))
    for person_id, team_id in returning.items():
        known = {pid for pid, _, _ in names_by_team.get(team_id, [])}
        if person_id in known:
            continue
        first, last = return_names.get(person_id, ("", ""))
        names_by_team.setdefault(team_id, []).append((person_id, first, last))
    ruled_out: list[str] = []
    ruled_in: list[str] = []
    unmatched: list[str] = []
    added_names: list[str] = []
    latest_rows = (
        logs.sort("gameDateTimeEst")
        .group_by("personId", maintain_order=True)
        .agg(pl.col("playerteamId").last())
    )
    latest_team = {int(person_id): int(team) for person_id, team in latest_rows.iter_rows()}
    charts = _depth_charts(raw, directory, names_by_team)
    # Ratings for every NBA team keep an opponent lookup available even if
    # the slate is short. Building all 30 is cheap once the logs are in memory.
    if not needed:
        needed = set(directory)
    models: dict[int, TeamModel] = {}
    team_ids = games["playerteamId"].unique().to_list()
    rows_by_team: dict[int, list[dict]] = {}
    for row in games.iter_rows(named=True):
        rows_by_team.setdefault(int(row["playerteamId"]), []).append(row)

    for team_id in team_ids:
        team_id = int(team_id)
        if team_id not in directory and team_id not in needed:
            continue
        info_row = _weighted_team_row(rows_by_team[team_id], league, league_raw)
        info = TeamInfo(
            team_id=team_id,
            city=str(info_row["city"]),
            name=str(info_row["name"]),
            abbrev=directory[team_id].abbrev if team_id in directory else "NBA",
            primary=directory[team_id].primary if team_id in directory else (40, 70, 110),
            secondary=directory[team_id].secondary if team_id in directory else (200, 200, 200),
            ink=directory[team_id].ink if team_id in directory else (255, 255, 255),
        )
        if team_id not in needed:
            continue
        last_game = max(rows_by_team[team_id], key=lambda r: r["gameDateTimeEst"])["gameId"]
        roster_rows = logs.filter(
            (pl.col("playerteamId") == team_id) & (pl.col("gameId") == last_game)
        ).to_dicts()
        info_row["priors"] = _league_player_priors(league)
        team_key = canonical_team(f"{info.city} {info.name}")
        matched, missed = match_players(injuries_by_team.get(team_key, []), names_by_team.get(team_id, []))
        held_out = {pid for pid, injury in matched.items() if injury.unavailable}
        cleared = {pid for pid, injury in matched.items() if not injury.unavailable}
        coming_back = {
            person_id: prior_minutes.get(person_id, 0.0)
            for person_id, destination in returning.items()
            if destination == team_id
        }
        # The returns file is the override. A stale "out" row does not sit him.
        held_out -= set(coming_back)
        cleared |= set(coming_back)
        for injury in missed:
            unmatched.append(f"{info.abbrev} {injury.name}")
        on_last = {int(row["personId"]): row for row in roster_rows}
        roster = _player_pool(
            logs,
            team_id,
            info_row,
            history,
            held_out,
            cleared,
            latest_team,
            name_map,
            charts.get(team_id, {}),
            coming_back,
            return_names,
            court.short_games,
        )
        ordered, starter_idx = _finish_roster(roster, jersey_map, name_map)
        added = [player for player in ordered if player.person_id not in on_last]
        if added:
            added_names.append(
                info.abbrev + " " + ", ".join(f"{player.first} {player.last}" for player in added)
            )
        playing_ids = {player.person_id for player in ordered}
        for pid, injury in matched.items():
            label = f"{info.abbrev} {injury.name} ({injury.designation or injury.status})"
            row = on_last.get(pid)
            played_last = row is not None and float(row["numMinutes"] or 0) > 0
            was_out = row is None or _is_out(row["comment"])
            if injury.unavailable and played_last:
                ruled_out.append(label)
            elif not injury.unavailable and was_out and pid in playing_ids:
                ruled_in.append(label)
        last_names: dict[str, int] = {}
        for player in ordered:
            last_names[player.last] = last_names.get(player.last, 0) + 1
        for player in ordered:
            if last_names[player.last] > 1 and player.first:
                player.last = f"{player.first[:1]}. {player.last}"
        models[team_id] = TeamModel(
            team_id=team_id,
            city=info.city,
            name=info.name,
            abbrev=info.abbrev,
            primary=info.primary,
            secondary=info.secondary,
            ink=info.ink,
            players=ordered,
            starter_idx=starter_idx,
            ortg=info_row["ortg"],
            drtg=info_row["drtg"],
            pace=info_row["pace"],
            p_tov=info_row["p_tov"],
            p_sfl=info_row["p_sfl"],
            p_shot=info_row["p_shot"],
            oreb_share=info_row["oreb_share"],
            dreb_share=info_row["dreb_share"],
            blk_per_miss=info_row["blk_per_miss"],
            steal_share=info_row["steal_share"],
            tov_forced=info_row["tov_forced"],
            games=info_row["games"],
            rotations=court.rotations.get(team_id, []),
            assist2=court.assist2.get(team_id, court.league_assist2),
            assist3=court.assist3.get(team_id, court.league_assist3),
        )
    if added_names:
        print("Roster  last 8 games; the injury report only sits players it lists", flush=True)
        for line in added_names:
            print("  added     " + line, flush=True)
    if ruled_out or ruled_in or unmatched:
        print("Injury report  out and doubtful sit; questionable and probable play", flush=True)
        if ruled_out:
            print("  sitting   " + ", ".join(ruled_out), flush=True)
        if ruled_in:
            print("  playing   " + ", ".join(ruled_in), flush=True)
        if unmatched:
            print("  unmatched " + ", ".join(unmatched), flush=True)
    back = []
    left_out: list[str] = []
    for team_id, model in models.items():
        names = [f"{player.first} {player.last}" for player in model.players if player.returning]
        if names:
            back.append(f"{model.abbrev} " + ", ".join(names))
        playing = {player.person_id for player in model.players}
        for person_id, destination in returning.items():
            if destination != team_id or person_id in playing:
                continue
            first, last = return_names.get(person_id, ("", ""))
            left_out.append(f"{model.abbrev} {first} {last}".strip())
    if back or return_misses or left_out:
        print("Returns file  listed players are available", flush=True)
        for line in back:
            print("  back      " + line, flush=True)
        if left_out:
            print("  no rating " + ", ".join(left_out), flush=True)
        if return_misses:
            print("  unmatched " + ", ".join(return_misses), flush=True)
    return World(as_of=day, league=league, teams=models, games=schedule)

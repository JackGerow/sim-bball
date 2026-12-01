"""Regulation lineups and assist rates from this season's play-by-play.

Box scores say how many minutes a player finished with. The substitutions
say when he was actually on the floor, and with whom. Dates for these rows
live in gameDateTimeEst_g. The team id lives in playerteamId.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import polars as pl

from simbball.matchups import _pid

_CLOCK = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")
SEASON_START = "2026-10-01"


@dataclass
class CourtHistory:
    rotations: dict[int, list[tuple]] = field(default_factory=dict)
    assist2: dict[int, float] = field(default_factory=dict)
    assist3: dict[int, float] = field(default_factory=dict)
    league_assist2: float = 0.57
    league_assist3: float = 0.80
    # (date, person_id) for a night cut short by an early exit. The minute
    # target skips these games. A copied rotation still uses the night, then
    # gives that player his minutes from the games he finished.
    short_games: set[tuple[str, int]] = field(default_factory=set)


def _clock_seconds(text: str | None) -> float | None:
    if not text:
        return None
    match = _CLOCK.fullmatch(str(text).strip())
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0)


def _elapsed(period: int | None, clock: str | None) -> float | None:
    if period is None or period < 1 or period > 4:
        return None
    remaining = _clock_seconds(clock)
    if remaining is None:
        return None
    remaining = min(720.0, max(0.0, remaining))
    return (period - 1) * 720.0 + (720.0 - remaining)


def _slots(intervals: list[tuple[float, float, tuple[int, ...] | None]], starters: tuple[int, ...]) -> tuple | None:
    width = 2880.0 / 96
    raw: list[tuple[int, ...] | None] = []
    for index in range(96):
        mid = (index + 0.5) * width
        five = None
        for start, end, lineup in intervals:
            if start <= mid < end:
                five = lineup
                break
        raw.append(five)
    last: tuple[int, ...] | None = starters if len(starters) == 5 else None
    filled: list[tuple[int, ...] | None] = []
    for five in raw:
        if five is not None:
            last = five
        filled.append(last)
    if any(item is None for item in filled):
        first = next((item for item in filled if item is not None), None)
        if first is None:
            return None
        filled = [item if item is not None else first for item in filled]
    if any(item is None or len(item) != 5 for item in filled):
        return None
    return tuple(filled)


def load_court(raw: Path, day: date) -> CourtHistory:
    end = day.isoformat()
    starters = _season_starters(raw, end)
    events = (
        pl.scan_parquet(raw / "PlayByPlay.parquet")
        .filter(
            (pl.col("gameDateTimeEst_g") >= SEASON_START)
            & (pl.col("gameDateTimeEst_g") < end)
            & (pl.col("gameType_g") == "Regular Season")
            & pl.col("actionType").is_in(["substitution", "2pt", "3pt"])
        )
        .select(
            [
                "gameId",
                "orderNumber",
                "period",
                "clock",
                "actionType",
                "subType",
                "personId",
                "playerteamId",
                "shotResult",
                "assistPersonId",
                pl.col("gameDateTimeEst_g").str.slice(0, 10).alias("played"),
            ]
        )
        .collect()
        .sort(["gameId", "orderNumber"])
    )
    rotations: dict[int, list[tuple]] = {}
    makes = {2: {}, 3: {}}
    assisted = {2: {}, 3: {}}
    current = None
    lineups: dict[int, set[int]] = {}
    cursor = {}
    intervals: dict[int, list] = {}
    game_date = ""

    def paint(up_to: float) -> None:
        for team_id, lineup in lineups.items():
            start = cursor.get(team_id, 0.0)
            if up_to <= start:
                continue
            five = tuple(sorted(lineup)) if len(lineup) == 5 else None
            intervals.setdefault(team_id, []).append((start, up_to, five))
            cursor[team_id] = up_to

    def finish_game() -> None:
        if not lineups:
            return
        paint(2880.0)
        for team_id, starter_ids in (starters.get(str(current), {}) or {}).items():
            opening = tuple(sorted(starter_ids))
            slots = _slots(intervals.get(team_id, []), opening)
            if slots is None:
                continue
            played = {pid for five in slots for pid in five}
            rotations.setdefault(team_id, []).append((game_date, tuple(sorted(played)), slots))

    for game_id, _order, period, clock, action, sub_type, person, team, result, assist, played in events.iter_rows():
        if game_id != current:
            finish_game()
            current = game_id
            game_date = str(played or "")
            base = starters.get(str(game_id), {})
            lineups = {tid: set(pids) for tid, pids in base.items() if len(pids) == 5}
            cursor = {tid: 0.0 for tid in lineups}
            intervals = {tid: [] for tid in lineups}
        elapsed = _elapsed(period, clock)
        if elapsed is None:
            continue
        paint(elapsed)
        team_id = _pid(team)
        person_id = _pid(person)
        if action == "substitution":
            members = lineups.get(team_id)
            if members is None or not person_id:
                continue
            if sub_type == "out":
                members.discard(person_id)
            elif sub_type == "in" and person_id not in members and len(members) < 5:
                members.add(person_id)
            continue
        if result != "Made" or team_id not in lineups:
            continue
        points = 3 if action == "3pt" else 2
        makes[points][team_id] = makes[points].get(team_id, 0) + 1
        if _pid(assist):
            assisted[points][team_id] = assisted[points].get(team_id, 0) + 1
    finish_game()

    short_games = _mark_early_exits(rotations)
    for nights in rotations.values():
        nights.sort(reverse=True)

    def rates(points: int, fallback: float) -> tuple[dict[int, float], float]:
        total_makes = sum(makes[points].values())
        total_assists = sum(assisted[points].values())
        league = (total_assists / total_makes) if total_makes else fallback
        by_team = {}
        for team_id, count in makes[points].items():
            if count < 40:
                continue
            by_team[team_id] = assisted[points].get(team_id, 0) / count
        return by_team, league

    assist2, league2 = rates(2, 0.57)
    assist3, league3 = rates(3, 0.80)
    nights = sum(len(rows) for rows in rotations.values())
    print(
        f"Court time  {nights} team-nights  "
        f"assists {league2:.1%} of twos  {league3:.1%} of threes  "
        f"early exits {len(short_games)}",
        flush=True,
    )
    return CourtHistory(
        rotations=rotations,
        assist2=assist2,
        assist3=assist3,
        league_assist2=league2,
        league_assist3=league3,
        short_games=short_games,
    )


def _exit_shape(slots: tuple) -> set[int]:
    """Players who left and did not return while teammates kept playing.

    Missing the last 12 minutes is not enough on its own. At least three
    teammates who played 24 minutes have to still be on the floor after he
    is gone, so a blowout where the starters sit together is not an exit.
    """
    last: dict[int, int] = {}
    count: dict[int, int] = {}
    for index, five in enumerate(slots):
        for pid in five:
            count[pid] = count.get(pid, 0) + 1
            last[pid] = index
    regulars = {pid for pid, slots_played in count.items() if slots_played >= 48}
    exited: set[int] = set()
    for pid, end in last.items():
        if count[pid] < 2 or 95 - end < 24:
            continue
        continued = 0
        for other in regulars:
            if other == pid:
                continue
            after = sum(1 for index in range(end + 1, 96) if other in slots[index])
            if after >= 12:
                continued += 1
        if continued >= 3:
            exited.add(pid)
    return exited


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _mark_early_exits(rotations: dict[int, list[tuple]]) -> set[tuple[str, int]]:
    """Drop one short night from a player's minutes when his other games are full.

    Several short nights in a row are a role, so those games stay.
    Each stored night becomes (date, players, slots, person ids who exited).
    """
    short: set[tuple[str, int]] = set()
    for team_id, nights in rotations.items():
        order = sorted(range(len(nights)), key=lambda index: nights[index][0])
        appeared: dict[int, list[tuple[int, float, bool]]] = {}
        shapes = [_exit_shape(slots) for _date, _played, slots in nights]
        for index in order:
            counts: dict[int, int] = {}
            for five in nights[index][2]:
                for pid in five:
                    counts[pid] = counts.get(pid, 0) + 1
            for pid, slots_played in counts.items():
                appeared.setdefault(pid, []).append((index, slots_played * 0.5, pid in shapes[index]))
        censored: dict[int, set[int]] = {index: set() for index in range(len(nights))}
        for pid, samples in appeared.items():
            recent = samples[-8:]
            if len(recent) < 4:
                continue
            typical = _median([minutes for _index, minutes, _shape in recent])
            if typical <= 0:
                continue
            low = [item for item in recent if item[2] and item[1] < 0.70 * typical]
            if len(low) != 1:
                continue
            censored[low[0][0]].add(pid)
        rebuilt = []
        for index, (game_date, played, slots) in enumerate(nights):
            exits = frozenset(censored[index])
            rebuilt.append((game_date, played, slots, exits))
            for pid in exits:
                short.add((game_date, pid))
        rotations[team_id] = rebuilt
    return short


def _season_starters(raw: Path, end: str) -> dict[str, dict[int, list[int]]]:
    frame = (
        pl.scan_csv(
            raw / "PlayerStatistics.csv",
            schema_overrides={
                "gameId": pl.Utf8,
                "personId": pl.Utf8,
                "playerteamId": pl.Utf8,
                "startingPosition": pl.Utf8,
                "gameDateTimeEst": pl.Utf8,
                "gameType": pl.Utf8,
            },
            ignore_errors=True,
        )
        .filter(
            (pl.col("gameType") == "Regular Season")
            & (pl.col("gameDateTimeEst") >= SEASON_START)
            & (pl.col("gameDateTimeEst") < end)
            & (pl.col("startingPosition").fill_null("") != "")
        )
        .select(["gameId", "personId", "playerteamId"])
        .collect()
    )
    out: dict[str, dict[int, list[int]]] = {}
    for game_id, person, team in frame.iter_rows():
        pid = _pid(person)
        tid = _pid(team)
        if not pid or not tid:
            continue
        roster = out.setdefault(str(game_id), {}).setdefault(tid, [])
        if pid not in roster and len(roster) < 5:
            roster.append(pid)
    return out

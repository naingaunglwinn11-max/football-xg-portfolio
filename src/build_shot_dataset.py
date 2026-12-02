from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
EVENTS_DIR = DATA_DIR / "events"
OUTPUT_PATH = DATA_DIR / "shots_dataset.csv"

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_CENTER_Y = 40.0
GOAL_POST_OFFSET = 4.0
PENALTY_AREA_X = 102.0
PRESSURE_RADIUS = 5.0


def shot_distance(x: float, y: float) -> float:
    return math.sqrt((PITCH_LENGTH - x) ** 2 + (GOAL_CENTER_Y - y) ** 2)


def shot_angle(x: float, y: float) -> float:
    dx = max(PITCH_LENGTH - x, 0.01)
    y1 = abs((GOAL_CENTER_Y + GOAL_POST_OFFSET) - y)
    y2 = abs((GOAL_CENTER_Y - GOAL_POST_OFFSET) - y)
    angle = math.atan2(8 * dx, (dx * dx + y1 * y2))
    return max(angle, 0.0)


def shot_zone(x: float, y: float) -> str:
    vertical_band = "central"
    if y < PITCH_WIDTH / 3:
        vertical_band = "left"
    elif y > (PITCH_WIDTH * 2 / 3):
        vertical_band = "right"

    area_band = "box" if x >= PENALTY_AREA_X else "outside_box"
    return f"{vertical_band}_{area_band}"


def play_context(play_pattern: str) -> str:
    value = (play_pattern or "").lower()
    if "counter" in value:
        return "counterattack"
    if "corner" in value or "free kick" in value or "throw in" in value or "kick off" in value:
        return "set_piece"
    return "open_play"


def euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def freeze_frame_context(freeze_frame: Iterable[dict] | None, shot_x: float, shot_y: float) -> dict:
    nearest_defender = None
    nearest_teammate = None
    goalkeeper_distance = None
    defenders_within_5m = 0
    teammates_within_5m = 0
    defenders_total = 0
    teammates_total = 0

    if not freeze_frame:
        return {
            "nearest_defender_distance": None,
            "nearest_teammate_distance": None,
            "goalkeeper_distance": None,
            "defenders_within_5m": 0,
            "teammates_within_5m": 0,
            "defenders_total": 0,
            "teammates_total": 0,
        }

    for player in freeze_frame:
        location = player.get("location") or []
        if len(location) < 2:
            continue

        px, py = float(location[0]), float(location[1])
        distance = euclidean_distance(shot_x, shot_y, px, py)
        teammate = bool(player.get("teammate", False))
        position_name = player.get("position", {}).get("name", "")

        if teammate:
            teammates_total += 1
            if distance <= PRESSURE_RADIUS:
                teammates_within_5m += 1
            nearest_teammate = distance if nearest_teammate is None else min(nearest_teammate, distance)
        else:
            defenders_total += 1
            if distance <= PRESSURE_RADIUS:
                defenders_within_5m += 1
            nearest_defender = distance if nearest_defender is None else min(nearest_defender, distance)
            if position_name.lower() == "goalkeeper":
                goalkeeper_distance = distance if goalkeeper_distance is None else min(goalkeeper_distance, distance)

    return {
        "nearest_defender_distance": nearest_defender,
        "nearest_teammate_distance": nearest_teammate,
        "goalkeeper_distance": goalkeeper_distance,
        "defenders_within_5m": defenders_within_5m,
        "teammates_within_5m": teammates_within_5m,
        "defenders_total": defenders_total,
        "teammates_total": teammates_total,
    }


def load_events(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_shot_rows(events_path: Path) -> list[dict]:
    rows: list[dict] = []
    events = load_events(events_path)

    for event in events:
        if event.get("type", {}).get("name") != "Shot":
            continue

        location = event.get("location") or [None, None]
        x = location[0] if len(location) > 0 else None
        y = location[1] if len(location) > 1 else None
        shot = event.get("shot", {})
        outcome = shot.get("outcome", {}).get("name", "Unknown")
        end_location = shot.get("end_location") or [None, None, None]

        if x is None or y is None:
            continue

        rows.append(
            {
                "match_id": int(events_path.stem),
                "shot_id": event.get("id"),
                "period": event.get("period"),
                "minute": event.get("minute"),
                "second": event.get("second"),
                "team": event.get("team", {}).get("name", "Unknown"),
                "player": event.get("player", {}).get("name", "Unknown"),
                "position": event.get("position", {}).get("name", "Unknown"),
                "play_pattern": event.get("play_pattern", {}).get("name", "Unknown"),
                "body_part": shot.get("body_part", {}).get("name", "Unknown"),
                "shot_type": shot.get("type", {}).get("name", "Unknown"),
                "technique": shot.get("technique", {}).get("name", "Unknown"),
                "outcome": outcome,
                "under_pressure": int(bool(event.get("under_pressure", False))),
                "first_time": int(bool(shot.get("first_time", False))),
                "one_on_one": int(bool(shot.get("one_on_one", False))),
                "open_goal": int(bool(shot.get("open_goal", False))),
                "follows_dribble": int(bool(shot.get("follows_dribble", False))),
                "deflected": int(bool(shot.get("deflected", False))),
                "x": float(x),
                "y": float(y),
                "end_z": end_location[2] if len(end_location) > 2 else None,
                "distance": shot_distance(float(x), float(y)),
                "angle_radians": shot_angle(float(x), float(y)),
                "shot_zone": shot_zone(float(x), float(y)),
                "shot_area": "inside_box" if float(x) >= PENALTY_AREA_X else "outside_box",
                "shot_context": play_context(event.get("play_pattern", {}).get("name", "Unknown")),
                "statsbomb_xg": shot.get("statsbomb_xg"),
                "is_goal": int(outcome == "Goal"),
            }
        )

        rows[-1].update(
            freeze_frame_context(
                shot.get("freeze_frame"),
                float(x),
                float(y),
            )
        )

    return rows


def build_dataset() -> pd.DataFrame:
    event_files = sorted(EVENTS_DIR.glob("*.json"))
    all_rows: list[dict] = []

    for path in event_files:
        all_rows.extend(extract_shot_rows(path))

    shots = pd.DataFrame(all_rows)
    if shots.empty:
        raise RuntimeError("No shot data found. Check the downloaded event files.")

    shots["angle_degrees"] = shots["angle_radians"].apply(math.degrees)
    shots["is_header"] = shots["body_part"].eq("Head").astype(int)
    shots["is_left_foot"] = shots["body_part"].eq("Left Foot").astype(int)
    shots["is_right_foot"] = shots["body_part"].eq("Right Foot").astype(int)
    shots["is_open_play"] = shots["shot_context"].eq("open_play").astype(int)
    shots["is_set_piece"] = shots["shot_context"].eq("set_piece").astype(int)
    shots["is_counterattack"] = shots["shot_context"].eq("counterattack").astype(int)
    shots["shot_pressure"] = shots["under_pressure"].astype(int)

    return shots


def main() -> None:
    shots = build_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    shots.to_csv(OUTPUT_PATH, index=False)
    print(f"saved {len(shots)} shots to {OUTPUT_PATH}")
    print(shots[["is_goal", "distance", "angle_degrees", "body_part", "play_pattern"]].head())


if __name__ == "__main__":
    main()

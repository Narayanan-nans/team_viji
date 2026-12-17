"""Recovery summaries based on project-defined session statistics."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from ..database import rows


def recovery_summary(patient_id: str, body_part: str | None = None, exercise: str | None = None, source: str | None = None) -> dict:
    filters = ["s.patient_id=?", "s.end_time IS NOT NULL"]
    params = [patient_id]
    for column, value in (("s.body_part", body_part), ("s.exercise", exercise), ("json_extract(m.metrics, '$.source')", source)):
        if value:
            filters.append(f"{column}=?")
            params.append(value)
    sessions = rows("SELECT s.*, json_extract(m.metrics, '$.source') AS source FROM sessions s LEFT JOIN models m ON s.model_id=m.id WHERE " + " AND ".join(filters) + " ORDER BY s.start_time", tuple(params))
    periods = {"today": [], "week": [], "month": []}
    now = datetime.now(timezone.utc)
    trends: dict[str, list] = defaultdict(list)
    for item in sessions:
        started = datetime.fromisoformat(item["start_time"])
        age = (now - started).days
        if age == 0: periods["today"].append(item)
        if age < 7: periods["week"].append(item)
        if age < 31: periods["month"].append(item)
        trends[started.date().isoformat()].append(float(item["reliability"] or 0))
    def aggregate(items: list[dict]) -> dict:
        reps = sum(int(x["total_repetitions"] or 0) for x in items)
        correct = sum(int(x["correct_repetitions"] or 0) for x in items)
        incorrect = sum(int(x["incorrect_repetitions"] or 0) for x in items)
        return {"sessions": len(items), "repetitions": reps, "correct_percent": round(100 * correct / reps, 2) if reps else 0, "incorrect_percent": round(100 * incorrect / reps, 2) if reps else 0, "average_rom": round(sum((x["maximum_angle"] or 0) - (x["minimum_angle"] or 0) for x in items) / len(items), 2) if items else 0, "average_force": round(sum(x["average_force"] or 0 for x in items) / len(items), 2) if items else 0, "reliability": round(sum(x["reliability"] or 0 for x in items) / len(items), 2) if items else 0}
    history = [
        {key: item[key] for key in ("id", "body_part", "exercise", "start_time", "total_repetitions", "correct_repetitions", "reliability", "source")}
        | {"range_of_motion": round((item["maximum_angle"] or 0) - (item["minimum_angle"] or 0), 1)}
        for item in reversed(sessions[-30:])
    ]
    return {"patient_id": patient_id, "disclaimer": "Project-defined progress metrics; not a clinically validated medical score.", **{key: aggregate(value) for key, value in periods.items()}, "trend": [{"date": key, "score": round(sum(value) / len(value), 2)} for key, value in trends.items()], "sessions": history}


import glob
import json
import os
from collections import Counter


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def summarize_session(path):
    records = load_records(path)
    event_counts = Counter(record.get("event_type", "unknown") for record in records)

    start = next((r for r in records if r.get("event_type") == "session_start"), None)
    end = next((r for r in reversed(records) if r.get("event_type") == "session_end"), None)

    summary = {
        "file": os.path.basename(path),
        "events": len(records),
        "event_counts": dict(event_counts),
        "injury": start.get("payload", {}).get("injury") if start else None,
        "exercise": start.get("payload", {}).get("exercise_name") if start else None,
        "completed": end.get("payload", {}).get("completed") if end else None,
        "final_set": end.get("payload", {}).get("final_set") if end else None,
        "final_reps": end.get("payload", {}).get("final_reps") if end else None,
    }
    return summary


def main():
    paths = sorted(glob.glob("logs/session_*.jsonl"))
    if not paths:
        print("No session logs found in logs/.")
        return

    print("Found {} session logs".format(len(paths)))
    for path in paths:
        summary = summarize_session(path)
        print("- {file}: injury={injury}, exercise={exercise}, completed={completed}, final={final_set}/{final_reps}".format(**summary))


if __name__ == "__main__":
    main()

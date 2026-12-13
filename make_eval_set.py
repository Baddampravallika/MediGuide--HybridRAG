"""Build eval_set.json automatically from a patient's stored records.
Usage: python make_eval_set.py <patient_id> [out.json]
Each question has `relevant` = text a correct retrieved chunk must contain, and a `reference` answer."""
import json, sys
import database as db


def build(pid, cap=30):
    qs = []
    for m in db.active_meds(pid):
        qs.append({"patient_id": pid, "question": f"When should I take {m['name']}?", "relevant": [m["name"]],
                   "reference": f"{m['name']} {m['strength'] or ''}: {m['dose'] or ''} at {m['times'] or 'as needed'} {m['meal_relation'] or ''}".strip()})
        qs.append({"patient_id": pid, "question": f"What is the dose and duration of {m['name']}?", "relevant": [m["name"]],
                   "reference": f"{m['name']} {m['strength'] or ''}, {m['dose'] or ''}, {m['duration_days'] or 'duration not stated'} days"})
    for l in db.latest_labs(pid):
        val = l["value"] if l["value"] is not None else l["value_text"]
        qs.append({"patient_id": pid, "question": f"What was my {l['test']} result?", "relevant": [l["test"]],
                   "reference": f"{l['test']} {val} {l['unit'] or ''} {l['flag'] or ''}".strip()})
    conds = sorted({c["name"] for c in db.rows("conditions", patient_id=pid)})
    if conds:
        qs.append({"patient_id": pid, "question": "What diagnoses are mentioned in my reports?", "relevant": conds, "reference": ", ".join(conds)})
    return qs[:cap]


if __name__ == "__main__":
    out = build(int(sys.argv[1]))
    path = sys.argv[2] if len(sys.argv) > 2 else "eval_set.json"
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
    print(f"wrote {len(out)} questions to {path}")

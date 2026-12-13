"""Patient history: how well the patient followed the timetable on previous days, plus records, vitals and labs.
It is the patient's own read-only record - shown to the patient, and handed to their doctor at a visit.
There is no doctor account and nothing here recommends any medicine or treatment."""
from collections import Counter
from datetime import date, timedelta
import database as db, guardrails as gr, llm, reminders, retriever

STATUS_LABEL = {"taken": "✅ Followed", "skipped": "⏭ Skipped", "missed": "❌ Missed", "pending": "⏳ Not due yet",
                "upcoming": "🕒 Upcoming", "unrecorded": "➖ Not recorded"}


def timeline(pid, days=90):
    since = (date.today() - timedelta(days=days)).isoformat()
    ev = []
    for d in db.q("SELECT * FROM documents WHERE patient_id=? AND doc_date>=?", (pid, since)):
        ev.append((d["doc_date"], "Document", f"{d['doc_type']}: {d['filename']} - {d['summary'] or ''}"))
    for m in db.q("SELECT * FROM medications WHERE patient_id=? AND start_date>=?", (pid, since)):
        ev.append((m["start_date"], "Medication", f"Prescribed {m['name']} {m['strength'] or ''} ({m['frequency'] or ''}) "
                   f"{'[stopped/superseded]' if not m['active'] else ''}"))
    for l in db.q("SELECT * FROM labs WHERE patient_id=? AND date>=? AND flag IN ('high','low')", (pid, since)):
        ev.append((l["date"], "Abnormal lab", f"{l['test']} {l['value']} {l['unit'] or ''} ({l['flag']})"))
    for v in db.q("SELECT * FROM vitals WHERE patient_id=? AND date>=?", (pid, since)):
        ev.append((v["date"], "Vitals", ", ".join(f"{k} {v[k]}" for k in ("systolic", "diastolic", "glucose", "weight", "spo2") if v[k])))
    for c in db.q("SELECT * FROM chat WHERE patient_id=? AND role='user' AND date(ts)>=?", (pid, since)):
        ev.append((c["ts"][:10], "Patient question", c["content"][:150]))
    return sorted(ev, reverse=True)


def daily_history(rows):
    """Table rows (newest first) from reminders.log_rows."""
    return [{"Date": r["day"], "Time": r["time"], "Type": r["category"], "Item": r["label"], "Status": STATUS_LABEL.get(r["state"], r["state"])}
            for r in sorted(rows, key=lambda r: (r["day"], r["time"]), reverse=True)]


def _pct(a, b):
    return round(100 * a / b) if b else None


def kpis(rows):
    c = Counter(r["state"] for r in rows)
    tracked = c["taken"] + c["missed"] + c["skipped"]
    med = Counter(r["state"] for r in rows if r["category"] == "medicine")
    by_day = {}
    for r in rows:
        if r["state"] in ("taken", "missed", "skipped"):
            d = by_day.setdefault(r["day"], [0, 0])
            d[0] += r["state"] == "taken"
            d[1] += 1
    return {"followed_pct": _pct(c["taken"], tracked), "medicine_pct": _pct(med["taken"], med["taken"] + med["missed"] + med["skipped"]),
            "full_days": sum(1 for t, n in by_day.values() if t == n), "days_tracked": len(by_day), "missed": c["missed"],
            "skipped": c["skipped"], "unrecorded": c["unrecorded"], "coverage_pct": _pct(tracked, tracked + c["unrecorded"])}


def adherence_summary(pid, days=30):
    return kpis(reminders.log_rows(pid, days))


def search_history(pid, query, k=8):
    return [{"date": h["meta"].get("doc_date"), "source": h["meta"].get("source"), "text": h["text"], "score": round(h["score"], 2)}
            for h in retriever.search_patient(query, pid, top_n=k)]


def history_summary(pid, days=30) -> str:
    rows = reminders.log_rows(pid, days)
    by_day = {}
    for r in rows:
        if r["state"] in ("taken", "missed", "skipped"):
            d = by_day.setdefault(r["day"], [0, 0]); d[0] += r["state"] == "taken"; d[1] += 1
    days_txt = "; ".join(f"{d}: {t}/{n} followed" for d, (t, n) in sorted(by_day.items()))
    ev = "\n".join(f"{d} | {t} | {x}" for d, t, x in timeline(pid, days))
    ctx = f"{db.snapshot(pid)}\n\nTIMETABLE FOLLOWING (last {days} days): {kpis(rows)}\nBY DAY: {days_txt or 'none tracked'}\n\nTIMELINE:\n{ev}"
    text = llm.complete(
        "You write a short history summary of ONE patient for the doctor who will review it. Sections: Overview; How well the timetable "
        "was followed (which days / types / times of day were missed); Medicines on record; Abnormal labs and vitals trends; Documents. "
        "Use ONLY the data given, cite dates, say 'not documented' for gaps. Do not diagnose. NEVER recommend, suggest or name any "
        "medicine, dose or treatment change - all treatment decisions belong to the doctor. Be concise.", ctx, 1200)
    text, _ = gr.scrub_unknown_drugs(text, ctx)        # a medicine that is not in the record can never appear in the summary
    return text + "\n\n_AI-generated from the stored records - verify against the original documents._"

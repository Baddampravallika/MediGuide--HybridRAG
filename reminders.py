"""In-app reminder tracking and standards-compliant .ics calendar export. No email integration."""
from datetime import datetime, date, timedelta
import config, database as db

MISS_AFTER_MIN = 90
STATUS_LABEL = {"taken":"✅ Completed", "pending":"⏳ Pending", "missed":"❌ Missed", "skipped":"⏭ Skipped",
                "upcoming":"🕒 Upcoming", "unrecorded":"➖ Not recorded", "unscheduled":"🔕 Reminders off"}
ICON = {"medicine":"💊", "diet":"🥗", "activity":"🏃", "monitoring":"📈", "hydration":"💧"}

def sync(pid, timetable_items, categories=("medicine", "diet", "activity", "monitoring", "hydration")):
    today=date.today().isoformat()
    old={(r["time"],r["label"]):r.get("since") for r in db.q("SELECT time,label,since FROM reminders WHERE patient_id=?",(pid,))}
    db.x("DELETE FROM reminders WHERE patient_id=?",(pid,))
    seen=set()
    for item in timetable_items:
        if item["category"] in categories and (item["time"],item["title"]) not in seen:
            seen.add((item["time"],item["title"]))
            db.insert("reminders",patient_id=pid,time=item["time"],category=item["category"],label=item["title"],detail=item.get("detail",""),med_id=item.get("med_id"),since=old.get((item["time"],item["title"])) or today)

def tick(window_min=5, miss_after_min=90):
    now=datetime.now(); today=now.date().isoformat(); hm=now.hour*60+now.minute
    for r in db.q("SELECT * FROM reminders WHERE active=1"):
        h,m=map(int,r["time"].split(":"))
        if 0 <= hm-(h*60+m) <= window_min:
            try: db.insert("notifications",patient_id=r["patient_id"],reminder_id=r["id"],label=r["label"],category=r["category"],due_at=f"{today}T{r['time']}",day=today)
            except Exception: pass
    catch_up()
    for n in db.q("SELECT * FROM notifications WHERE status='pending'"):
        try:
            if now-datetime.fromisoformat(n["due_at"])>timedelta(minutes=miss_after_min): db.update("notifications",n["id"],status="missed")
        except Exception: continue

def catch_up(pid=None):
    """Makes the log complete WITHOUT the user having to open the app at each time: every scheduled item whose time has already
    passed, on any day after the day reminders were activated, gets a record - Pending (within 90 min of its time) or Missed
    (older). A dose the user answered keeps its answer. Runs on every page load and every scheduler tick, so it is automatic."""
    now = datetime.now()
    sql, args = "SELECT * FROM reminders WHERE active=1", ()
    if pid is not None: sql, args = sql + " AND patient_id=?", (pid,)
    meds = {}
    for r in db.q(sql, args):
        if r["patient_id"] not in meds:
            meds[r["patient_id"]] = {m["id"]: m for m in db.rows("medications", patient_id=r["patient_id"])}
        end = (meds[r["patient_id"]].get(r.get("med_id")) or {}).get("end_date")
        h, m = map(int, r["time"].split(":"))
        try: d = date.fromisoformat(r.get("since")) + timedelta(days=1)       # the activation day itself is handled live by tick
        except Exception: d = now.date()
        d = max(d, now.date() - timedelta(days=90))
        while d <= now.date():
            ds = d.isoformat()
            due = datetime.combine(d, datetime.min.time()).replace(hour=h, minute=m)
            if due <= now and not (end and end < ds):
                have = db.q("SELECT id, due_at FROM notifications WHERE patient_id=? AND day=? AND label=?", (r["patient_id"], ds, r["label"]))
                near = any(abs(int(x["due_at"][11:13]) * 60 + int(x["due_at"][14:16]) - (h * 60 + m)) <= 10 for x in have if x["due_at"])
                if not near:
                    try:
                        db.insert("notifications", patient_id=r["patient_id"], reminder_id=r["id"], label=r["label"], category=r["category"],
                                  due_at=f"{ds}T{r['time']}", day=ds, status="missed" if now - due > timedelta(minutes=MISS_AFTER_MIN) else "pending")
                    except Exception:
                        pass                                                    # UNIQUE(reminder_id, day): already there
            d += timedelta(days=1)


_started=False
def start():
    global _started
    if _started: return
    from apscheduler.schedulers.background import BackgroundScheduler
    scheduler=BackgroundScheduler(daemon=True)
    scheduler.add_job(tick,"interval",seconds=30,max_instances=1, id="mediguide_reminder_tick", replace_existing=True)
    scheduler.start(); _started=True

def pending(pid): return db.q("SELECT * FROM notifications WHERE patient_id=? AND status='pending' ORDER BY due_at",(pid,))
def mark(nid,status): db.update("notifications",nid,status=status,acted_at=datetime.now().isoformat(timespec="seconds"))

def today_status(pid,items):
    now=datetime.now(); hm=now.strftime("%H:%M")
    rem={(r["time"],r["label"]):r["id"] for r in db.q("SELECT id,time,label FROM reminders WHERE patient_id=? AND active=1",(pid,))}
    notes={n["reminder_id"]:n for n in db.q("SELECT * FROM notifications WHERE patient_id=? AND day=?",(pid,now.date().isoformat()))}
    out=[]
    for item in items:
        rid=rem.get((item["time"],item["title"]))
        if rid is None: out.append(("unscheduled",None))
        elif rid in notes: out.append((notes[rid]["status"],notes[rid]["id"]))
        else: out.append(("upcoming" if item["time"]>hm else "unrecorded",None))
    return out

def history(pid,days=14,category="medicine"):
    since=(date.today()-timedelta(days=days)).isoformat()
    sql,args="SELECT day,label,category,status,due_at,acted_at FROM notifications WHERE patient_id=? AND day>=?",[pid,since]
    if category: sql+=" AND category=?"; args.append(category)
    return db.q(sql+" ORDER BY day,due_at",tuple(args))

def adherence(pid,days=14,category=None):
    """[{day,status,n}] for the Calendar chart. Built from log_rows - the SAME numbers the Dashboard and Patient history use
    (all categories unless `category` is given; only recorded outcomes, not 'upcoming' / 'not recorded')."""
    c={}
    for r in log_rows(pid,days):
        if r["state"] in ("taken","pending","missed","skipped") and (category is None or r["category"]==category):
            c[(r["day"],r["state"])]=c.get((r["day"],r["state"]),0)+1
    return [dict(day=d,status=st,n=n) for (d,st),n in sorted(c.items())]

def _ics_escape(value):
    return str(value or "").replace("\\","\\\\").replace(";", "\\;").replace(",","\\,").replace("\r\n","\n").replace("\n","\\n")

def export_ics(pid,items):
    """Create importable recurring calendar events with display alarms; no Google login/email required by MediGuide."""
    from zoneinfo import ZoneInfo
    tz=config.TIMEZONE
    try: ZoneInfo(tz)
    except Exception: tz="Asia/Kolkata"
    now=datetime.now(); stamp=now.strftime("%Y%m%dT%H%M%SZ")
    lines=["BEGIN:VCALENDAR","VERSION:2.0","CALSCALE:GREGORIAN","METHOD:PUBLISH","PRODID:-//MediGuide//Patient reminders//EN",f"X-WR-TIMEZONE:{tz}"]
    meds={m["id"]:m for m in db.rows("medications",patient_id=pid)}
    for idx,item in enumerate(items):
        try: hh,mm=map(int,item["time"].split(":"))
        except Exception: continue
        start=datetime.combine(date.today(),datetime.min.time()).replace(hour=hh,minute=mm)
        end=start+timedelta(minutes=15)
        summary=f"{ICON.get(item.get('category'),'')} {item.get('category','Reminder').title()}: {item.get('title','Reminder')}".strip()
        desc=item.get("detail") or "MediGuide timetable reminder"
        med=meds.get(item.get("med_id")) if item.get("med_id") else None
        until=(med or {}).get("end_date")
        rule="FREQ=DAILY"+(f";UNTIL={until.replace('-','')}T235900" if until else "")
        lines += ["BEGIN:VEVENT",f"UID:mediguide-{pid}-{idx}@mediguide.local",f"DTSTAMP:{stamp}",f"DTSTART;TZID={tz}:{start:%Y%m%dT%H%M%S}",f"DTEND;TZID={tz}:{end:%Y%m%dT%H%M%S}",f"RRULE:{rule}",f"SUMMARY:{_ics_escape(summary)}",f"DESCRIPTION:{_ics_escape(desc)}","BEGIN:VALARM","ACTION:DISPLAY","DESCRIPTION:MediGuide reminder","TRIGGER:PT0M","END:VALARM","END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines)+"\r\n"

def set_state(pid,day,label,time_hm,category,taken:bool):
    due=f"{day}T{time_hm}"; rows=db.q("SELECT id FROM notifications WHERE patient_id=? AND day=? AND label=? AND due_at=?",(pid,day,label,due))
    status="taken" if taken else "missed"
    if rows: mark(rows[0]["id"],status); return
    r=db.q("SELECT id FROM reminders WHERE patient_id=? AND label=? AND time=? AND active=1",(pid,label,time_hm))
    nid=db.insert("notifications",patient_id=pid,reminder_id=r[0]["id"] if r else None,label=label,category=category,due_at=due,day=day)
    mark(nid,status)

def log_rows(pid, days=14):
    """Every timetable item of the last `days` days with its state, oldest first:
    taken / skipped / missed (overdue) / pending (due, not yet overdue) / upcoming (due later today) /
    unrecorded (it was scheduled but nothing was logged - the app was closed or the item was never ticked)."""
    now = datetime.now()
    today, hm = now.date(), now.strftime("%H:%M")
    start = today - timedelta(days=days - 1)
    rems = db.q("SELECT * FROM reminders WHERE patient_id=? AND active=1", (pid,))
    meds = {m["id"]: m for m in db.rows("medications", patient_id=pid)}
    rows, have = [], {}
    for n in db.q("SELECT * FROM notifications WHERE patient_id=? AND day>=?", (pid, start.isoformat())):
        t = (n["due_at"] or "")[11:16]
        st = n["status"]
        if st == "pending" and now - datetime.fromisoformat(n["due_at"]) > timedelta(minutes=MISS_AFTER_MIN):
            st = "missed"
        rows.append(dict(day=n["day"], time=t, label=n["label"], category=n["category"], state=st, nid=n["id"]))
        have.setdefault((n["day"], n["label"]), []).append(int(t[:2]) * 60 + int(t[3:5]) if t else -999)
    for r in rems:
        d = max(start, date.fromisoformat(r["since"]) if r["since"] else today)
        end = (meds.get(r["med_id"]) or {}).get("end_date")
        rm = int(r["time"][:2]) * 60 + int(r["time"][3:5])
        while d <= today:
            ds = d.isoformat()
            if not (end and end < ds) and not any(abs(rm - x) <= 10 for x in have.get((ds, r["label"]), [])):
                rows.append(dict(day=ds, time=r["time"], label=r["label"], category=r["category"], nid=None,
                                 state="upcoming" if (d == today and r["time"] > hm) else "unrecorded"))
            d += timedelta(days=1)
    best, rank = {}, {"taken": 6, "skipped": 5, "pending": 4, "missed": 3, "upcoming": 2, "unrecorded": 1}
    for r in rows:                                   # twins (same item twice in the timetable) must not count as a second, unanswered dose
        k = (r["day"], r["time"], r["label"])
        if k not in best or rank.get(r["state"], 0) > rank.get(best[k]["state"], 0):
            best[k] = r
    return sorted(best.values(), key=lambda x: (x["day"], x["time"], x["label"]))

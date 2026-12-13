import contextlib, sqlite3
from datetime import date
import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, sex TEXT,
  allergies TEXT DEFAULT '', email TEXT, telegram_chat TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, filename TEXT,
  doc_type TEXT, doc_date TEXT, doctor TEXT, summary TEXT, raw_text TEXT, uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS medications(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, doc_id INTEGER,
  name TEXT, strength TEXT, form TEXT, dose TEXT, frequency TEXT, times TEXT DEFAULT '', meal_relation TEXT,
  duration_days INTEGER, start_date TEXT, end_date TEXT, instructions TEXT, active INTEGER DEFAULT 1,
  verified INTEGER DEFAULT 0, flags TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS conditions(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, doc_id INTEGER, name TEXT);
CREATE TABLE IF NOT EXISTS labs(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, doc_id INTEGER, test TEXT,
  value REAL, value_text TEXT, unit TEXT, ref_low REAL, ref_high REAL, flag TEXT, date TEXT);
CREATE TABLE IF NOT EXISTS vitals(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, date TEXT, systolic REAL,
  diastolic REAL, glucose REAL, weight REAL, heart_rate REAL, spo2 REAL, temp REAL);
CREATE TABLE IF NOT EXISTS chat(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, role TEXT, content TEXT,
  sources TEXT, ts TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS reminders(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, time TEXT, category TEXT,
  label TEXT, detail TEXT, med_id INTEGER, active INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER, reminder_id INTEGER,
  label TEXT, category TEXT, due_at TEXT, day TEXT, status TEXT DEFAULT 'pending', acted_at TEXT, UNIQUE(reminder_id, day));
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE COLLATE NOCASE, salt TEXT,
  pw_hash TEXT, role TEXT DEFAULT 'patient', patient_id INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


@contextlib.contextmanager
def conn():
    c = sqlite3.connect(config.DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with conn() as c:
        c.executescript(SCHEMA)
        for table, col in (("vitals", "doc_id INTEGER"), ("documents", "content_hash TEXT"), ("documents", "stored_path TEXT"), ("reminders", "since TEXT")):   # migrate older databases
            if col.split()[0] not in {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col}")


def redate_document(doc_id, new_date: str):
    """Change a document's date and move everything extracted from it (labs, vitals, medicines) with it."""
    from datetime import date, timedelta
    nd = date.fromisoformat(new_date)
    x("UPDATE documents SET doc_date=? WHERE id=?", (new_date, doc_id))
    x("UPDATE labs SET date=? WHERE doc_id=?", (new_date, doc_id))
    x("UPDATE vitals SET date=? WHERE doc_id=?", (new_date, doc_id))
    for m in q("SELECT id, duration_days FROM medications WHERE doc_id=?", (doc_id,)):
        end = (nd + timedelta(days=int(m["duration_days"]))).isoformat() if m["duration_days"] else None
        x("UPDATE medications SET start_date=?, end_date=? WHERE id=?", (new_date, end, m["id"]))


def q(sql, args=()):
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def x(sql, args=()):
    with conn() as c:
        return c.execute(sql, args).lastrowid


def insert(table, **kw):
    return x(f"INSERT INTO {table}({','.join(kw)}) VALUES({','.join('?' * len(kw))})", tuple(kw.values()))


def update(table, id_, **kw):
    x(f"UPDATE {table} SET {','.join(k + '=?' for k in kw)} WHERE id=?", (*kw.values(), id_))


def rows(table, order="id", **where):
    sql = f"SELECT * FROM {table}"
    if where:
        sql += " WHERE " + " AND ".join(f"{k}=?" for k in where)
    return q(sql + f" ORDER BY {order}", tuple(where.values()))


def active_meds(pid):
    return q("SELECT * FROM medications WHERE patient_id=? AND active=1 AND "
             "(end_date IS NULL OR end_date='' OR end_date>=?) ORDER BY id", (pid, date.today().isoformat()))


def latest_labs(pid):
    seen, out = set(), []
    for r in q("SELECT * FROM labs WHERE patient_id=? ORDER BY date DESC, id DESC", (pid,)):
        if r["test"].lower() not in seen:
            seen.add(r["test"].lower())
            out.append(r)
    return out


def snapshot(pid) -> str:
    """Compact structured record, always supplied to the LLM as context [P] (guarantees recall of key facts)."""
    p = q("SELECT * FROM patients WHERE id=?", (pid,))[0]
    L = [f"Patient: {p['name']}, age {p['age'] or 'unknown'}, sex {p['sex'] or 'unknown'}. "
         f"Allergies: {p['allergies'] or 'none recorded'}."]
    conds = [c["name"] for c in rows("conditions", patient_id=pid)]
    L.append("Diagnoses: " + (", ".join(dict.fromkeys(conds)) or "none recorded"))
    L.append("Active medications:")
    for m in active_meds(pid):
        L.append(f"- {m['name']} {m['strength'] or ''} {m['form'] or ''}; dose {m['dose'] or '?'}; "
                 f"{m['frequency'] or '?'}; times {m['times'] or 'as needed/unspecified'}; "
                 f"{m['meal_relation'] or ''}; until {m['end_date'] or 'ongoing'}; "
                 f"{'verified' if m['verified'] else 'unverified'}")
    vit = []
    for v in q("SELECT * FROM vitals WHERE patient_id=? ORDER BY date DESC, id DESC LIMIT 12", (pid,)):
        vals = ", ".join(f"{k} {v[k]:g}" for k in ("systolic", "diastolic", "glucose", "weight", "heart_rate", "spo2", "temp") if v[k])
        if vals:
            vit.append(f"- {v['date']}: {vals}")
    L.append("Recent vitals:")
    L += list(dict.fromkeys(vit))[:5] or ["- none recorded"]          # dict.fromkeys drops duplicate readings
    L.append("Latest labs:")
    for l in latest_labs(pid)[:25]:
        L.append(f"- {l['test']}: {l['value'] if l['value'] is not None else l['value_text']} {l['unit'] or ''} "
                 f"(ref {l['ref_low']}-{l['ref_high']}) {l['flag'] or ''} [{l['date']}]")
    return "\n".join(L)

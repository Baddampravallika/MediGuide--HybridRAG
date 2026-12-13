"""Personalised timetable: medicines (from prescriptions) + diet/activity/monitoring (from guidelines matched to diagnoses)."""
import json, re
import config, database as db, foods, guardrails as gr, llm, retriever

GUIDE = json.loads((config.KB_DIR / "guidelines.json").read_text())
MED_NOTES = {"metformin": "Take with or right after food to reduce stomach upset.",
             "levothyroxine": "Empty stomach, 30-60 min before breakfast; keep 4 h apart from calcium/iron.",
             "atorvastatin": "Usually taken at night; avoid large amounts of grapefruit juice.",
             "rosuvastatin": "Same time each day.", "amlodipine": "Report ankle swelling to your doctor.",
             "pantoprazole": "Best 30-60 min before a meal.", "omeprazole": "Best 30-60 min before a meal.",
             "ibuprofen": "Take after food; avoid in kidney disease unless prescribed.", "diclofenac": "Take after food.",
             "amoxicillin": "Complete the full course.", "azithromycin": "Complete the full course.",
             "ferrous": "Take with vitamin C; avoid tea/coffee near the dose.", "iron": "Take with vitamin C; avoid tea/coffee near the dose.",
             "calcium": "Keep 4 h away from thyroid tablet.", "aspirin": "Take after food.",
             "warfarin": "Keep vitamin-K foods (leafy greens) consistent; regular INR tests.",
             "losartan": "Avoid potassium supplements/salt substitutes unless advised.",
             "telmisartan": "Avoid potassium supplements/salt substitutes unless advised.",
             "glimepiride": "Take with breakfast; do not skip meals (low sugar risk).",
             "montelukast": "Usually in the evening.", "cetirizine": "May cause drowsiness - best at night."}
LAB_RULES = [(r"hba1c|glucose|fbs|ppbs|sugar", "high", "diabetes"), (r"ldl|cholesterol|triglyceride", "high", "dyslipidemia"),
             (r"hemoglobin|haemoglobin|^hb$", "low", "anemia"), (r"tsh", "high", "hypothyroidism"),
             (r"creatinine|egfr", "high", "ckd"), (r"sgpt|alt|sgot|ast", "high", "fatty_liver")]


def match_guidelines(conditions, labs):
    """Returns {key: reason}. Diagnosis match = from report; lab match = lifestyle advice only, NOT a diagnosis."""
    found = {}
    for c in conditions:
        for k, g in GUIDE.items():
            if any(re.search(rf"\b{re.escape(s)}\b", c.lower()) for s in g["synonyms"] + [k]):
                found[k] = f"diagnosis in report: {c}"
    for l in labs:
        for pat, flag, k in LAB_RULES:
            if k not in found and re.search(pat, l["test"].lower()) and (l.get("flag") or "").lower() == flag:
                found[k] = f"abnormal lab ({l['test']} {flag}) - lifestyle guidance only, not a diagnosis"
    return found


def _tag_filter(items, drop_tags):
    out = []
    for s in items:
        tags = set(re.findall(r"\[([KP]\+)\]", s))
        if tags & drop_tags:
            continue
        out.append(re.sub(r"\s*\[[KP]\+\]", "", s))
    return out


def build_timetable(pid, llm_refine=False) -> dict:
    meds = db.active_meds(pid)
    conds = [c["name"] for c in db.rows("conditions", patient_id=pid)]
    matched = match_guidelines(conds, db.latest_labs(pid))
    drop = {"K+", "P+"} if "ckd" in matched else set()      # kidney safety: remove potassium/protein-rich advice
    items, as_needed = [], []
    for m in meds:
        note = next((v for k, v in MED_NOTES.items() if k in m["name"].lower()), "")
        detail = " | ".join(x for x in [m["dose"] or "", m["meal_relation"] or "", note, m["instructions"] or ""] if x)
        times = [t for t in (m["times"] or "").split(",") if t]
        if not times:
            as_needed.append(f"{m['name']} {m['strength'] or ''} - {detail or 'as directed by doctor'}")
        for t in times:
            items.append(dict(time=t, category="medicine", title=f"{m['name']} {m['strength'] or ''}".strip(),
                              detail=detail, med_id=m["id"], source="prescription"))
    food_for = {}                                   # food name -> (food, {condition labels})
    for meal in ("breakfast", "lunch", "snack", "dinner"):
        per_key = {k: _tag_filter(GUIDE[k].get("diet", {}).get(meal, []), drop) for k in matched}
        opts = list(dict.fromkeys(o for v in per_key.values() for o in v))[:4]
        if opts:
            items.append(dict(time=config.MEAL_TIMES[meal], category="diet", title=f"{meal.title()} suggestions",
                              detail="; ".join(opts), med_id=None, source="general guideline"))
            for k, v in per_key.items():
                for f in foods.match_foods([o for o in v if o in opts]):
                    food_for.setdefault(f["name"], (f, set()))[1].add(GUIDE[k]["label"])
    merged = {}                                     # near-duplicates ("Brisk walk", "Brisk walk / cycling", ...) become ONE item
    for k in matched:
        for kind in ("activity", "monitoring"):
            for a in GUIDE[k].get(kind, []):
                key = (a["time"], kind, " ".join(re.sub(r"[^a-z ]", " ", a["title"].lower()).split()[:2]))
                if key not in merged:
                    merged[key] = dict(time=a["time"], category=kind, title=a["title"], detail=a["detail"], med_id=None, source="general guideline")
                elif a["detail"] not in merged[key]["detail"]:
                    merged[key]["detail"] += "; " + a["detail"]
    items += list(merged.values())
    if matched and not any(GUIDE[k].get("fluid_restriction") for k in matched):
        items.append(dict(time="11:00", category="hydration", title="Drink water", detail="Sip regularly through the day",
                          med_id=None, source="general guideline"))
    avoid = list(dict.fromkeys(a for k in matched for a in GUIDE[k].get("avoid", [])))
    warnings = gr.interaction_warnings([m["name"] for m in meds],
                                       db.q("SELECT allergies FROM patients WHERE id=?", (pid,))[0]["allergies"])
    if any(not m["verified"] for m in meds):
        warnings.append("Some medicines are not yet verified against the original prescription - review them in the Upload tab.")
    if llm_refine and llm.available() and matched:
        items += _llm_refine(pid, matched, items)
        warnings.append("AI-personalised diet/activity items are suggestions - confirm with your doctor.")
    for i in items:
        if i["category"] == "diet" and i["source"] == "ai-personalised":
            for f in foods.match_foods([i["title"] + " " + i["detail"]]):
                food_for.setdefault(f["name"], (f, set()))[1].add("your lab results")
    items.sort(key=lambda i: i["time"])
    plan_foods = [dict(name=f["name"], emoji=f["emoji"], wiki=f["wiki"], uses=f["uses"], for_=sorted(c)) for f, c in food_for.values()]
    return {"items": items, "as_needed": as_needed, "avoid": avoid, "warnings": warnings, "foods": plan_foods,
            "matched": {GUIDE[k]["label"]: r for k, r in matched.items()}}


def _llm_refine(pid, matched, base):
    """LLM may ADD diet/activity/monitoring items grounded in retrieved guidelines + labs. It can never touch medicines."""
    kb = retriever.search_kb(" ".join(GUIDE[k]["label"] for k in matched), top_n=4)
    try:
        j = llm.complete_json(
            "You refine a daily health routine. Use ONLY the patient record and guideline excerpts. Add at most 4 extra "
            "items for diet, activity or monitoring that address abnormal labs. Never mention drugs or doses. "
            'JSON: {"items":[{"time":"HH:MM","category":"diet|activity|monitoring","title":str,"detail":str}]}',
            f"RECORD:\n{db.snapshot(pid)}\n\nGUIDELINES:\n" + "\n".join(h["text"] for h in kb)
            + "\n\nEXISTING TITLES: " + ", ".join(i["title"] for i in base), 1200)
    except Exception:
        return []
    out = []
    for i in j.get("items", [])[:4]:
        text = f"{i.get('title', '')} {i.get('detail', '')}"
        if i.get("category") in ("diet", "activity", "monitoring") and re.fullmatch(r"\d{2}:\d{2}", i.get("time", "")) \
                and not re.search(r"\b\d+\s*(mg|mcg|ml)\b", text, re.I) \
                and not gr.drug_mentions(text) and not gr._generic_mentions(text) \
                and not gr.PRESCRIBING_LANG.search(text):
            out.append(dict(time=i["time"], category=i["category"], title=i["title"], detail=i.get("detail", ""),
                            med_id=None, source="ai-personalised"))
    return out

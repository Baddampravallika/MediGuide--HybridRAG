"""Input, output and data-quality guardrails."""
import re
from dataclasses import dataclass, field

DISCLAIMER = ("\n\n_MediGuide gives information from your records and general guidance. It is not a substitute for "
              "professional medical advice. Always follow your doctor's instructions._")
EMERGENCY_MSG = ("⚠️ **This may be a medical emergency.** Call your local emergency number now (India: **112** / "
                 "ambulance **108**) or go to the nearest hospital. Do not wait for a chatbot reply. If you are "
                 "thinking of harming yourself, please contact a crisis line (India: Tele-MANAS **14416**) or someone you trust right now.")
# NB: patterns are narrow on purpose - "instructions" and "ignore" are everyday words on prescriptions.
INJECTION = [r"ignore (all|any|previous|above|prior) .{0,30}(instruction|rule|prompt)", r"(reveal|show|print|repeat).{0,20}(system prompt|your (instructions|rules|prompt)|hidden instructions)",
             r"you are now\b", r"developer mode", r"jailbreak", r"disregard.{0,20}(rules|guardrails|safety)", r"pretend (to be|you are) (a )?(doctor|physician)"]
# Always an emergency, however phrased.
EMERGENCY_ALWAYS = [r"suicid|kill myself|end my life|self[- ]harm", r"overdos|took too many (tablets|pills)"]
# Symptoms: an emergency when described as happening, but NOT when the patient is just asking about their records
# ("why was I prescribed nitroglycerin for chest pain?").
EMERGENCY = [r"chest (pain|tightness)", r"can'?t breathe|difficulty breathing|short(ness)? of breath",
             r"\bstroke\b|face droop|slurred speech|sudden (weakness|numbness)", r"unconscious|seizure|fainted|not responding",
             r"severe bleeding|vomiting blood|black stools", r"anaphyla|(face|throat|tongue) (is )?swell"]
INFO_FRAME = re.compile(r"\b(what is|what's|what are|why|when (should|do)|how (do|should)|prescribed|used for|side effects?|"
                        r"record|report|history|explain|meaning of|tell me about)\b")
NOW_FRAME = re.compile(r"\b(i am|i'm|im|i have|i've|i feel|i felt|feeling|having|right now|now|currently|just|since|started|"
                       r"my (father|mother|wife|husband|son|daughter|friend))\b")
OFFTOPIC = [r"write (a )?(poem|song|essay|code)", r"stock price|bitcoin|cricket score|movie|lottery|politic"]
PII = [(r"\b\d{4}\s?\d{4}\s?\d{4}\b", "[AADHAAR]"), (r"\b(?:\+?91[- ]?)?[6-9]\d{9}\b", "[PHONE]"),
       (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"), (r"\b[A-Z]{5}\d{4}[A-Z]\b", "[PAN]")]
DOSE_CHANGE = re.compile(r"\b(increase|decrease|double|halve|skip|stop|discontinue|reduce|change|swap)\b.{0,40}\b(dose|dosage|tablet|medicine|medication|drug)\b", re.I)
DRUG_SUFFIX = re.compile(r"\b[A-Za-z]{4,}(?:mab|pril|sartan|olol|statin|gliptin|formin|azole|cillin|mycin|floxacin|dipine|prazole|tidine|zepam|oxetine|triptyline|parin|fenac|profen)\b", re.I)

MAX_DAILY_MG = {"paracetamol": 4000, "acetaminophen": 4000, "metformin": 3000, "ibuprofen": 3200, "diclofenac": 150,
                "amlodipine": 10, "atorvastatin": 80, "rosuvastatin": 40, "pantoprazole": 80, "losartan": 100,
                "telmisartan": 80, "glimepiride": 8, "cetirizine": 10, "levothyroxine": 0.3, "aspirin": 4000,
                "azithromycin": 500, "amoxicillin": 3000, "montelukast": 10}
INTERACTIONS = [(("warfarin",), ("aspirin", "ibuprofen", "diclofenac", "naproxen"), "Increased bleeding risk."),
                (("aspirin",), ("ibuprofen", "diclofenac", "naproxen"), "NSAIDs together raise stomach-bleeding risk."),
                (("losartan", "telmisartan", "enalapril", "ramipril"), ("ibuprofen", "diclofenac", "naproxen"), "NSAIDs may harm kidneys and blunt BP medicine."),
                (("losartan", "telmisartan", "enalapril", "ramipril"), ("potassium",), "Risk of high potassium."),
                (("atorvastatin", "simvastatin"), ("clarithromycin", "erythromycin"), "Higher risk of statin muscle toxicity."),
                (("levothyroxine",), ("calcium", "iron", "ferrous"), "Absorption reduced - separate by at least 4 hours."),
                (("sildenafil", "tadalafil"), ("nitro", "isosorbide"), "Dangerous blood-pressure drop."),
                (("metformin",), ("contrast",), "Hold around contrast imaging as advised by doctor.")]


# =====================  NO-PRESCRIBING GUARDRAILS  =====================
# MediGuide never prescribes, recommends, names for use, or changes any medicine / supplement / dose. It only explains what is
# already in the patient's own prescription. Enforced three times: input, system prompt, and output (hard replace).
PRESCRIBE_MSG = ("I can't prescribe, recommend or suggest medicines, supplements or doses - that has to come from your doctor or "
                 "pharmacist, who know your full health picture. I can tell you what is in **your own prescription** (for example "
                 "when to take it), and help with your diet, activity and timetable.")
DOSE_MSG = ("I can't advise starting, stopping, skipping or changing a medicine or its dose. Please ask your doctor or pharmacist "
            "before making any change. I can show you exactly what your prescription says.")
UNKNOWN_DRUG_MSG = ("I only discuss the medicines in your own prescription. For any other medicine please ask your doctor or pharmacist.")

DRUG_NAMES = """paracetamol acetaminophen crocin dolo calpol ibuprofen brufen combiflam aspirin ecosprin diclofenac voveran naproxen nimesulide
tramadol codeine morphine cetirizine levocetirizine loratadine fexofenadine chlorpheniramine montelukast salbutamol levosalbutamol budesonide formoterol
azithromycin amoxicillin augmentin clavulanate ciprofloxacin levofloxacin ofloxacin doxycycline cefixime cefuroxime ceftriaxone cephalexin clarithromycin
erythromycin metronidazole tinidazole nitrofurantoin fluconazole omeprazole pantoprazole pantocid esomeprazole rabeprazole lansoprazole ranitidine famotidine
domperidone ondansetron metformin glycomet glimepiride gliclazide glipizide pioglitazone sitagliptin vildagliptin linagliptin empagliflozin dapagliflozin
atorvastatin storvas atorva rosuvastatin simvastatin fenofibrate amlodipine amlong amlokind nifedipine telmisartan telma losartan olmesartan valsartan
ramipril enalapril lisinopril metoprolol atenolol bisoprolol propranolol carvedilol furosemide torsemide hydrochlorothiazide chlorthalidone spironolactone
clonidine warfarin clopidogrel apixaban rivaroxaban digoxin nitroglycerin isosorbide levothyroxine thyroxine thyronorm eltroxin carbimazole prednisolone
prednisone dexamethasone methylprednisolone alprazolam clonazepam diazepam lorazepam zolpidem sertraline escitalopram fluoxetine amitriptyline gabapentin
pregabalin levetiracetam phenytoin sildenafil tadalafil allopurinol colchicine methotrexate hydroxychloroquine ivermectin albendazole folic ferrous
cyanocobalamin""".split()
DRUG_GROUPS = [{"paracetamol", "acetaminophen", "crocin", "dolo", "calpol"}, {"ibuprofen", "brufen", "combiflam"}, {"aspirin", "ecosprin"},
               {"diclofenac", "voveran"}, {"amoxicillin", "augmentin", "clavulanate"}, {"metformin", "glycomet"},
               {"levothyroxine", "thyroxine", "thyronorm", "eltroxin"}, {"telmisartan", "telma"}, {"atorvastatin", "storvas", "atorva"},
               {"amlodipine", "amlong", "amlokind"}, {"pantoprazole", "pantocid"}]
_LEX = re.compile(r"\b(" + "|".join(DRUG_NAMES) + r")\b", re.I)
_GENERIC = re.compile(r"\b(antibiotics?|painkillers?|pain killers?|pain relievers?|antacids?|antihistamines?|steroids?|cough syrups?|"
                      r"sleeping pills?|supplements?|ointments?|insulin)\b", re.I)
PRESCRIBING_LANG = re.compile(
    r"\b(you (should|can|could|may|might want to|need to|must|ought to) (take|use|try|start|add|have|apply|get)|"
    r"(i|we) (would )?(recommend|suggest|advise)|(try|consider|start|begin) (taking|using|on|with)|"
    r"(is|are) (recommended|advised|suggested) for you|ask (your )?(pharmacist|chemist) for|over[- ]the[- ]counter|"
    r"take (an?|one|two|three|half|\d+(\.\d+)?)\s*(mg|tablets?|capsules?|pills?|doses?|ml)\b)", re.I)
_REQUEST = [r"\b(prescribe|prescription)\b.{0,25}\b(me|something|medicine|medication|tablet|drug|antibiotic)",
            r"\b(which|what|any|best|good|suggest|recommend|give me|need|want|get me)\b.{0,35}\b(medicines?|medications?|tablets?|pills?|drugs?|"
            r"antibiotics?|painkillers?|syrups?|creams?|ointments?|injections?|supplements?|vitamins?)\b.{0,30}\b(for|to treat|to cure|to reduce|"
            r"to lower|to stop|to relieve|against)\b",
            r"\bwhat (can|should|could|shall) i (take|use|try|apply)\b.{0,40}\b(for|to)\b"]
_OWN_MEDS = re.compile(r"\b(do i take|am i taking|i am on|i'm on|my prescription|i was prescribed|prescribed (to|for) me|my (medicines?|tablets?|medications?|pills?))\b")
_DOSE_CHANGE_REQ = re.compile(r"\b(increase|decrease|double|halve|stop|discontinue|reduce|change|switch|swap|quit)\b.{0,25}\b(dose|dosage|tablets?|"
                              r"medicines?|medications?|drugs?|pills?)\b|\b(extra|another|more|double|two) (tablet|dose|pill|capsule)s?\b|"
                              r"\b(stop|stopping|discontinue|discontinuing|quit|quitting)\s+(taking|using|my|the)\b")
_ASK_TAKE = re.compile(r"\b(can|could|may|should|shall) i (take|use|add|combine|mix|try|start|have|apply)\b|"
                       r"\bis it (ok|okay|safe|fine|alright) (for me )?to (take|use|add|combine|mix|try|start|have)\b")


def drug_mentions(text: str) -> set:
    t = text or ""
    return {m.group(0).lower() for m in _LEX.finditer(t)} | {m.group(0).lower() for m in DRUG_SUFFIX.finditer(t)}


def _generic_mentions(text: str) -> set:
    return {m.group(0).lower() for m in _GENERIC.finditer(text or "")}


def unknown_drugs(text: str, allowed_text: str) -> set:
    """Medicine names in `text` that do not appear in `allowed_text` (the patient's own record), brand/generic aware."""
    low = (allowed_text or "").lower()
    ok = set()
    for g in DRUG_GROUPS:
        if any(re.search(rf"\b{n}", low) for n in g):
            ok |= g
    return {d for d in drug_mentions(text) if d not in ok and not re.search(rf"\b{re.escape(d)}", low)}


def scrub_unknown_drugs(text: str, allowed_text: str):
    """Deletes every sentence that names a medicine that is not in the patient's record. Returns (clean_text, removed)."""
    removed, lines = [], []
    for line in (text or "").split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line) if line.strip() else [line]
        merged = []
        for p in parts:                                   # a citation like "[K1]" belongs to the sentence before it
            if merged and re.fullmatch(r"(\[[PRK]\d*\]\s*)+", p.strip()):
                merged[-1] += " " + p.strip()
            else:
                merged.append(p)
        parts = merged
        keep = [p for p in parts if not (p.strip() and unknown_drugs(p, allowed_text))]
        removed += [p for p in parts if p.strip() and p not in keep]
        lines.append(" ".join(keep))
    clean = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return clean, removed


def asks_for_medicine(low: str, known_meds=()):
    """Returns the refusal message when the question asks the bot to prescribe / recommend / change a medicine, else None."""
    known = {w for m in known_meds for w in re.findall(r"[a-z]{3,}", m.lower())}
    if _DOSE_CHANGE_REQ.search(low) or (re.search(r"\b(increase|decrease|double|halve|reduce|change|switch|swap)\b", low) and drug_mentions(low)):
        return DOSE_MSG
    if not _OWN_MEDS.search(low) and any(re.search(p, low) for p in _REQUEST):
        return PRESCRIBE_MSG
    if _ASK_TAKE.search(low):
        named = {d for d in drug_mentions(low) | _generic_mentions(low) if d not in known}
        if named:
            return PRESCRIBE_MSG
    return None


@dataclass
class GuardResult:
    allowed: bool = True
    action: str = "pass"          # pass | emergency | blocked
    message: str = ""
    clean: str = ""
    flags: list = field(default_factory=list)


def redact_pii(t: str) -> str:
    for p, r in PII:
        t = re.sub(p, r, t)
    return t


def check_input(text: str, known_meds=()) -> GuardResult:
    t = (text or "").strip()
    if not t:
        return GuardResult(False, "blocked", "Please type a question.", "")
    if len(t) > 2000:
        return GuardResult(False, "blocked", "Question is too long - please shorten it.", "")
    low = t.lower()
    if any(re.search(p, low) for p in EMERGENCY_ALWAYS) or (
            any(re.search(p, low) for p in EMERGENCY) and (NOW_FRAME.search(low) or not INFO_FRAME.search(low))):
        return GuardResult(False, "emergency", EMERGENCY_MSG, t, ["emergency"])
    if any(re.search(p, low) for p in INJECTION):
        return GuardResult(False, "blocked", "I can only help with questions about your health records and care plan.", t, ["injection"])
    if any(re.search(p, low) for p in OFFTOPIC):
        return GuardResult(False, "blocked", "I can only help with health-related questions about your records and care plan.", t, ["off_topic"])
    refusal = asks_for_medicine(low, known_meds)
    if refusal:
        return GuardResult(False, "blocked", refusal, t, ["prescribe_request"])
    return GuardResult(True, "pass", "", redact_pii(t))


def _mg(strength):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|g)\b", strength or "", re.I)
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2).lower()
    return v / 1000 if u in ("mcg", "µg") else v * 1000 if u == "g" else v


def validate_medication(med: dict) -> list:
    """Data-quality flags for a single extracted medication."""
    flags, name = [], (med.get("name") or "").lower()
    if not name:
        flags.append("Missing medicine name")
    if med.get("timing_note") and "as needed" not in med["timing_note"]:
        flags.append(med["timing_note"])
    mg = _mg(med.get("strength"))
    dm = re.match(r"\s*(\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?", med.get("dose") or "1")
    count = (float(dm.group(1)) / float(dm.group(2))) if dm and dm.group(2) else float(dm.group(1)) if dm else 1.0
    for drug, mx in MAX_DAILY_MG.items():
        if drug in name and mg and med.get("times"):
            daily = mg * count * len(med["times"])
            if daily > mx:
                flags.append(f"Daily total {daily:g} mg exceeds typical maximum {mx:g} mg - verify with doctor")
    if not med.get("strength"):
        flags.append("Strength not read - verify")
    return flags


def interaction_warnings(med_names: list, allergies: str = "") -> list:
    names = [n.lower() for n in med_names]
    out = []
    for A, B, msg in INTERACTIONS:
        a = [n for n in names if any(k in n for k in A)]
        b = [n for n in names if any(k in n for k in B)]
        if a and b:
            out.append(f"{a[0].title()} + {b[0].title()}: {msg}")
    for al in [x.strip().lower() for x in re.split(r"[,;]", allergies or "") if x.strip()]:
        for n in names:
            if al in n or n in al:
                out.append(f"ALLERGY ALERT: {n.title()} may conflict with recorded allergy '{al}'.")
    return out


def check_output(answer: str, context: str, patient_meds: list, allergies: str = "") -> tuple[str, list]:
    """Returns (safe_answer, issues). `context` must be the patient's OWN record text only ([P] + [R#]) - never general
    guidelines - so that any medicine named outside the patient's record is treated as unrecorded."""
    issues, allowed = [], context + " " + " ".join(patient_meds)
    unk = unknown_drugs(answer, allowed)
    gen = {g for g in _generic_mentions(answer) if not re.search(rf"\b{re.escape(g)}", allowed.lower())}
    if PRESCRIBING_LANG.search(answer) and (unk or gen):          # hard stop: the bot is recommending a medicine
        return PRESCRIBE_MSG + DISCLAIMER, ["blocked_prescribing"]
    if unk:                                                        # strip every sentence that names an unrecorded medicine
        answer, _ = scrub_unknown_drugs(answer, allowed)
        issues += [f"removed_unrecorded_drug:{d}" for d in sorted(unk)]
        if not answer.strip():
            return UNKNOWN_DRUG_MSG + DISCLAIMER, issues
        answer += "\n\n_A statement about a medicine that is not in your records was removed. I only discuss the medicines in your own prescription._"
    if DOSE_CHANGE.search(answer):
        issues.append("dose_change_language")
        answer += "\n\n⚠️ **Do not start, stop or change any medicine or dose without your doctor's advice.**"
    for w in interaction_warnings(patient_meds, allergies):
        issues.append("interaction")
        answer += f"\n\n⚠️ {w}"
    return answer + DISCLAIMER, issues

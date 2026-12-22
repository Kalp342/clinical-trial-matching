"""Rule-level and trial-level judges: Jev (decision-only) and GPT-5.6 Luna (LLM).

Every call is cached in a JSONL file keyed by a string, so reruns are free and resumable.
Keys are read from final-project/.env: TYPESAFE_API_KEY, OPENAI_API_KEY.
"""
import json
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

JEV_MODEL = "jev-1.14.0"
LUNA_MODEL = "gpt-6-luna"
PRICE = {  # USD per million tokens
    "jev": {"in": 0.042, "out": 0.0},
    "luna": {"in": 0.10, "out": 0.50},
}

LABELS = {
    "inclusion": ["included", "not included", "not enough information", "not applicable"],
    "exclusion": ["excluded", "not excluded", "not enough information", "not applicable"],
}

# Option descriptions sent to Jev. v1 = bare option names. v2 = definitions following the
# TrialGPT annotation guideline (an unmentioned condition is assumed absent).
JEV_OPTIONS = {
    "v1": {
        "inclusion": {"included": None, "not_included": None, "not_enough_information": None, "not_applicable": None},
        "exclusion": {"excluded": None, "not_excluded": None, "not_enough_information": None, "not_applicable": None},
    },
    "v2": {
        "inclusion": {
            "included": "The note shows, directly or by clear clinical inference, that the patient meets this inclusion criterion.",
            "not_included": "The note shows the patient does not meet this inclusion criterion.",
            "not_enough_information": "The note does not contain the facts needed to decide, and they cannot be reasonably inferred.",
            "not_applicable": "The criterion does not apply to this patient, for example it is conditional on a sex, age group or situation the patient is not in.",
        },
        "exclusion": {
            "excluded": "The note shows the patient has the condition or circumstance named in this exclusion criterion, so the patient must be excluded.",
            "not_excluded": "The patient does not have the named condition or circumstance. A medically important condition the note never mentions is assumed absent.",
            "not_enough_information": "The criterion depends on a test result, measurement or fact the note does not report, and absence cannot be assumed.",
            "not_applicable": "The criterion does not apply to this patient, for example it is conditional on a sex, age group or situation the patient is not in.",
        },
    },
}


JEV_OPTIONS["v3"] = {
    "inclusion": {
        "included": "The note shows, directly or by clear clinical inference, that the patient meets this inclusion criterion.",
        "not_included": "The note gives positive evidence that the patient fails this criterion, such as a stated age, sex, diagnosis or value outside what the criterion requires. Missing information is not failure.",
        "not_enough_information": "The criterion needs a specific fact, test result or measurement that the note does not report and that cannot be inferred. Choose this, not not_included, when the evidence is simply missing.",
        "not_applicable": JEV_OPTIONS["v2"]["inclusion"]["not_applicable"],
    },
    "exclusion": {
        "excluded": "The note gives positive evidence that the patient has the condition or circumstance named in this exclusion criterion, so the patient must be excluded.",
        "not_excluded": JEV_OPTIONS["v2"]["exclusion"]["not_excluded"],
        "not_enough_information": "The criterion depends on a specific test result, measurement or fact the note does not report, and absence cannot be assumed. Choose this, not excluded, when the evidence is simply missing.",
        "not_applicable": JEV_OPTIONS["v2"]["exclusion"]["not_applicable"],
    },
}


class Cache:
    """Append-only JSONL cache: {"key": str, ...payload}."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = {}
        if self.path.exists():
            for line in open(self.path):
                if line.strip():
                    d = json.loads(line)
                    self.data[d["key"]] = d

    def get(self, key):
        return self.data.get(key)

    def put(self, key, payload):
        d = {"key": key, **payload}
        with self.lock:
            self.data[key] = d
            with open(self.path, "a") as f:
                f.write(json.dumps(d) + "\n")
        return d


def _retry(fn, tries=6):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network and rate-limit errors of either SDK
            if i == tries - 1 or type(e).__name__ in ("TypeSafeAuthenticationError", "AuthenticationError",
                                                       "TypeSafeBadRequestError", "BadRequestError"):
                raise
            time.sleep(min(2 ** i, 30))


# ---------------------------------------------------------------- Jev
_jev = None


def jev_client():
    global _jev
    if _jev is None:
        import os

        from typesafe_sdk import TypeSafeClient
        if os.getenv("TYPESAFE_API_KEY"):
            _jev = TypeSafeClient(model=JEV_MODEL)
        else:  # Vercel AI Gateway's TypeSafe-compatible endpoint
            _jev = TypeSafeClient(api_key=os.environ["AI_GATEWAY_API_KEY"],
                                  base_url="https://ai-gateway.vercel.sh/typesafe",
                                  model=os.getenv("JEV_GATEWAY_MODEL", "jev-latest"))
    return _jev


def jev_rules(note, title, ctype, rules, prompt="v2"):
    """Judge every rule of one type for one patient-trial pair in a single Jev request.

    rules: {rule_id: text}. Returns ({rule_id: {"label", "confidence", "probs"}}, usage dict).
    """
    from typesafe_sdk import Choice
    noun = "inclusion" if ctype == "inclusion" else "exclusion"
    questions = {}
    for rid, text in rules.items():
        questions[f"r{rid}"] = Choice(
            instructions=(f"A clinical trial titled `trial_title` has this {noun} criterion: \"{text}\". "
                          f"Judging only from `patient_note`, which label fits the patient for this criterion?"),
            criteria=JEV_OPTIONS[prompt][ctype],
        )
    t0 = time.time()
    resp = _retry(lambda: jev_client().system_one(
        state={"patient_note": note, "trial_title": title}, questions=questions))
    dt = time.time() - t0
    out = {}
    for rid in rules:
        a = resp.answers[f"r{rid}"]
        out[rid] = {
            "label": a.choice.replace("_", " "),
            "confidence": a.confidence,
            "probs": {k.replace("_", " "): v for k, v in a.probabilities.items()},
        }
    usage = {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens, "sec": dt, "model": resp.model}
    return out, usage


# ---------------------------------------------------------------- Luna
_oai = None


def oai_client():
    global _oai
    if _oai is None:
        from openai import OpenAI
        _oai = OpenAI()
    return _oai


RULES_SYSTEM = """You help with clinical trial recruitment. You get a patient note and the {ctype} criteria of one trial. Judge every criterion separately.

Labels for each criterion: {labels}.
{guide}
- "not applicable": the criterion does not apply to this patient (for example it is conditional on a sex, age group or situation the patient is not in).
- "not enough information": the note lacks the facts needed and they cannot be reasonably inferred.
If the note never mentions a medically important condition, assume the patient does not have it.
Give one short sentence of reasoning per criterion, then the label."""

RULES_SYSTEM_V2 = """You help with clinical trial recruitment. You get a patient note and the {ctype} criteria of one trial. Judge every criterion separately, in this order:
1. Is the criterion not applicable? This is uncommon: the patient does not meet the premise of the criterion (for example it is conditional on a sex, age group or situation the patient is not in). If so, label "not applicable".
2. Does the note contain direct evidence? If so, decide whether the patient meets the criterion.
3. If there is no direct evidence, ask: if the criterion were true for this patient, could a good patient note plausibly leave it out? If a good note could not leave it out, assume the criterion is not true for the patient. Otherwise label "not enough information".

Labels for each criterion: {labels}.
{guide}
Missing evidence alone never makes a patient "not included" or "excluded": those labels need positive evidence or the step-3 assumption.
Give one short sentence of reasoning per criterion, then the label."""

GUIDE = {
    "inclusion": '- "included": the patient meets the criterion.\n- "not included": the patient does not meet it.',
    "exclusion": '- "excluded": the patient has what the criterion names and must be excluded.\n'
                 '- "not excluded": the patient does not have what the criterion names.',
}


def _luna_json(system, user, schema, name):
    t0 = time.time()
    resp = _retry(lambda: oai_client().responses.create(
        model=LUNA_MODEL, instructions=system, input=user,
        text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
    ))
    dt = time.time() - t0
    usage = {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens, "sec": dt, "model": resp.model}
    return json.loads(resp.output_text), usage


def luna_rules(note, title, ctype, rules, prompt="v1"):
    """One Luna call for all rules of one type. Returns ({rule_id: {"label", "reason"}}, usage)."""
    ids = list(rules)
    schema = {
        "type": "object", "additionalProperties": False, "required": ["verdicts"],
        "properties": {"verdicts": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["n", "reason", "label"],
            "properties": {"n": {"type": "integer"}, "reason": {"type": "string"},
                           "label": {"type": "string", "enum": LABELS[ctype]}}}}},
    }
    listing = "\n".join(f"{i}. {rules[rid]}" for i, rid in enumerate(ids))
    system = (RULES_SYSTEM if prompt == "v1" else RULES_SYSTEM_V2).format(ctype=ctype, labels=", ".join(f'"{l}"' for l in LABELS[ctype]), guide=GUIDE[ctype])
    user = f"Patient note:\n{note}\n\nTrial: {title}\n\n{ctype.capitalize()} criteria:\n{listing}\n\nReturn one verdict per criterion, using its number as n."
    data, usage = _luna_json(system, user, schema, "rule_verdicts")
    out = {}
    for v in data["verdicts"]:
        if 0 <= v["n"] < len(ids):
            out[ids[v["n"]]] = {"label": v["label"], "reason": v["reason"]}
    return out, usage


TRIAL_SYSTEM = """You help with clinical trial recruitment. You get a patient note and one clinical trial. Decide in a single verdict whether the patient can enrol.

- "eligible": the patient has the condition the trial targets and meets the inclusion criteria, and no exclusion criterion applies.
- "excluded": the patient has the condition the trial targets, but fails an inclusion criterion or meets an exclusion criterion.
- "not relevant": the trial targets a condition the patient does not have, or the note gives no basis to consider the trial.
If the note never mentions a medically important condition, assume the patient does not have it.
Also give a score from 0 to 100 for how strong a candidate the patient is for this trial."""


def luna_trial(note, trial_text):
    """One Luna verdict for a whole patient-trial pair. Returns ({"label", "score", "reason"}, usage)."""
    schema = {
        "type": "object", "additionalProperties": False, "required": ["reason", "label", "score"],
        "properties": {"reason": {"type": "string"},
                       "label": {"type": "string", "enum": ["eligible", "excluded", "not relevant"]},
                       "score": {"type": "integer"}},
    }
    user = f"Patient note:\n{note}\n\nClinical trial:\n{trial_text}"
    return _luna_json(TRIAL_SYSTEM, user, schema, "trial_verdict")


def cost(usage, who):
    return (usage["in"] * PRICE[who]["in"] + usage["out"] * PRICE[who]["out"]) / 1e6

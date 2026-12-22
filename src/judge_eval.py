"""Score rule-level verdicts against the 1,015 expert labels (TrialGPT criterion annotations).

Usage: uv run python src/judge_eval.py                 # scores the published GPT-4 column
       uv run python src/judge_eval.py results/judge_jev.jsonl [...]   # scores our own judges
Each JSONL row: {"annotation_id": int, "label": str, "probs": {label: p} (optional)}.
"""
import json
import re
import sys

import pandas as pd

from common import DATA, RESULTS

DISQUALIFYING = {"not included", "excluded"}  # a verdict that removes the patient from the trial

# First-pass keyword tags for the failure taxonomy. A rule can carry several tags.
TAG_PATTERNS = {
    "negation": r"\b(no|not|without|absence|absent|never|non-|free of|lack|unable|unwilling|neither|nor)\b",
    "time_window": r"\b(within|prior|previous|past|last|recent|since|before|after|during|history of|"
                   r"\d+\s*(day|week|month|year|hour)s?)\b",
    "number_threshold": r"(≥|≤|>|<|=|\bat least\b|\bgreater than\b|\bless than\b|\bmore than\b|\bbetween\b|"
                        r"\d+(\.\d+)?\s*(mg|ml|mmhg|%|kg|g/dl|mmol|bpm|cm|mm|u/l|iu))",
    "age_sex": r"\b(age|aged|years old|years of age|male|female|men|women|pregnan|lactat|breast.?feed|child)",
    "consent_logistics": r"\b(consent|comply|compliance|willing|follow-up|participat|enrolled|investigator)",
}


def tag_rule(text):
    t = str(text or "").lower()
    tags = [name for name, pat in TAG_PATTERNS.items() if re.search(pat, t)]
    return tags or ["other"]


def load_gold():
    df = pd.read_parquet(DATA / "criteria" / "annotations.parquet")
    df["criterion_text"] = df.criterion_text.fillna("")
    df["tags"] = df.criterion_text.map(tag_rule)
    return df


def score(df, pred, name):
    """pred: Series of predicted labels aligned to df. Returns a dict of metrics."""
    gold = df.expert_eligibility
    ok = pred == gold
    gold_dq, pred_dq = gold.isin(DISQUALIFYING), pred.isin(DISQUALIFYING)
    out = {
        "judge": name,
        "n": int(len(df)),
        "acc": ok.mean(),
        "acc_inclusion": ok[df.criterion_type == "inclusion"].mean(),
        "acc_exclusion": ok[df.criterion_type == "exclusion"].mean(),
        # wrongly rejects: expert says the rule does not remove the patient, judge says it does
        "false_reject_n": int((pred_dq & ~gold_dq).sum()),
        "false_reject_rate": (pred_dq & ~gold_dq).sum() / (~gold_dq).sum(),
        # misses a real disqualifier: expert says the rule removes the patient, judge does not
        "missed_reject_n": int((~pred_dq & gold_dq).sum()),
        "missed_reject_rate": (~pred_dq & gold_dq).sum() / gold_dq.sum(),
        "n_gold_disqualifying": int(gold_dq.sum()),
    }
    by_tag = {}
    for tag in list(TAG_PATTERNS) + ["other"]:
        m = df.tags.map(lambda ts: tag in ts)
        by_tag[tag] = {"n": int(m.sum()), "acc": float(ok[m].mean()) if m.any() else None}
    by_gold = {g: {"n": int((gold == g).sum()), "acc": float(ok[gold == g].mean())} for g in gold.unique()}
    return out, by_tag, by_gold


def main(paths):
    df = load_gold()
    judges = {"gpt4_published": df.gpt4_eligibility}
    for p in paths:
        rows = [json.loads(l) for l in open(p)]
        s = pd.Series({r["annotation_id"]: r["label"] for r in rows})
        judges[p.split("/")[-1].replace(".jsonl", "")] = df.annotation_id.map(s)
    report = {}
    for name, pred in judges.items():
        keep = pred.notna()
        summary, by_tag, by_gold = score(df[keep], pred[keep], name)
        report[name] = {"summary": summary, "by_tag": by_tag, "by_gold": by_gold}
        print(f"\n== {name} (n={summary['n']}) ==")
        print(f"accuracy {summary['acc']:.3f}  inclusion {summary['acc_inclusion']:.3f}  "
              f"exclusion {summary['acc_exclusion']:.3f}")
        print(f"wrongly rejects {summary['false_reject_n']} ({summary['false_reject_rate']:.3%} of non-disqualifying rules); "
              f"misses {summary['missed_reject_n']} of {summary['n_gold_disqualifying']} real disqualifiers")
        print("by expert label:", {k: (v["n"], round(v["acc"], 3)) for k, v in by_gold.items()})
        print("by rule tag:    ", {k: (v["n"], round(v["acc"], 3)) for k, v in by_tag.items() if v["n"]})
        print(pd.crosstab(df[keep].expert_eligibility, pred[keep], rownames=["expert"], colnames=[name]))
    json.dump(report, open(RESULTS / "judge_eval.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1:])

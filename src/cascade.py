"""Jev-first cascade on the expert-labelled rules: accept Jev when confident, else ask Luna.

Usage: uv run python src/cascade.py [jev_prompt=v2]
Needs results/judge_jev_<prompt>.jsonl and results/judge_luna.jsonl. Writes results/cascade_<prompt>.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import judges
from common import RESULTS
from judge_eval import DISQUALIFYING, load_gold

TAUS = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]


def load(prompt, luna_file="judge_luna"):
    df = load_gold()
    jev = pd.DataFrame([json.loads(l) for l in open(RESULTS / f"judge_jev_{prompt}.jsonl")]).set_index("annotation_id")
    luna = pd.DataFrame([json.loads(l) for l in open(RESULTS / f"{luna_file}.jsonl")]).set_index("annotation_id")
    df = df[df.annotation_id.isin(jev.index) & df.annotation_id.isin(luna.index)].copy()
    for col in ["label", "confidence", "tok_in", "tok_out"]:
        df[f"jev_{col}"] = df.annotation_id.map(jev[col])
    for col in ["label", "tok_in", "tok_out"]:
        df[f"luna_{col}"] = df.annotation_id.map(luna[col])
    df["jev_usd"] = df.jev_tok_in * judges.PRICE["jev"]["in"] / 1e6
    df["luna_usd"] = (df.luna_tok_in * judges.PRICE["luna"]["in"] + df.luna_tok_out * judges.PRICE["luna"]["out"]) / 1e6
    return df


def apply(df, tau, guard):
    """guard=True also escalates every Jev verdict that would remove the patient from the trial."""
    esc = df.jev_confidence < tau
    if guard:
        esc = esc | df.jev_label.isin(DISQUALIFYING)
    pred = df.jev_label.where(~esc, df.luna_label)
    return pred, esc


def metrics(df, pred, esc):
    gold = df.expert_eligibility
    gdq, pdq = gold.isin(DISQUALIFYING), pred.isin(DISQUALIFYING)
    usd = df.jev_usd.sum() + df.luna_usd[esc].sum()
    return {
        "acc": float((pred == gold).mean()),
        "false_reject_n": int((pdq & ~gdq).sum()),
        "false_reject_rate": float((pdq & ~gdq).sum() / max((~gdq).sum(), 1)),
        "missed_reject_n": int((~pdq & gdq).sum()),
        "escalated": float(esc.mean()),
        "usd_per_1k_rules": float(usd / len(df) * 1000),
    }


def main(prompt="v2", luna_file="judge_luna"):
    df = load(prompt, luna_file)
    never = pd.Series(False, index=df.index)
    always = pd.Series(True, index=df.index)
    out = {"n": len(df), "jev_only": metrics(df, df.jev_label, never)}
    luna_m = metrics(df, df.luna_label, always)
    luna_m["usd_per_1k_rules"] = float(df.luna_usd.sum() / len(df) * 1000)  # no Jev call when Luna runs alone
    out["luna_only"] = luna_m
    out["agree_jev_luna"] = float((df.jev_label == df.luna_label).mean())
    both_wrong = (df.jev_label != df.expert_eligibility) & (df.luna_label != df.expert_eligibility)
    out["jev_errors_luna_also_wrong"] = float(both_wrong.sum() / max((df.jev_label != df.expert_eligibility).sum(), 1))

    for guard in (False, True):
        name = "guarded" if guard else "plain"
        out[f"sweep_{name}"] = {str(t): metrics(df, *apply(df, t, guard)) for t in TAUS}

        # Patient-grouped 5-fold CV: pick the lowest threshold whose training accuracy is within
        # half a point of Luna's and whose training wrong-reject count is no higher than Luna's.
        preds, escs, chosen = pd.Series(index=df.index, dtype=object), pd.Series(False, index=df.index), []
        for tr, te in GroupKFold(5).split(df, groups=df.patient_id):
            dtr, dte = df.iloc[tr], df.iloc[te]
            target = metrics(dtr, dtr.luna_label, pd.Series(True, index=dtr.index))
            tau = 1.0
            for t in TAUS:
                m = metrics(dtr, *apply(dtr, t, guard))
                if m["acc"] >= target["acc"] - 0.005 and m["false_reject_n"] <= target["false_reject_n"]:
                    tau = t
                    break
            chosen.append(tau)
            p, e = apply(dte, tau, guard)
            preds.loc[dte.index], escs.loc[dte.index] = p, e
        m = metrics(df, preds, escs)
        m["thresholds_per_fold"] = chosen
        out[f"cv_{name}"] = m

    json.dump(out, open(RESULTS / f"cascade_{prompt}_{luna_file}.json", "w"), indent=1, default=float)
    show = ["acc", "false_reject_n", "missed_reject_n", "escalated", "usd_per_1k_rules"]
    print(f"n={out['n']}  Jev/Luna agree {out['agree_jev_luna']:.3f}  "
          f"Luna also wrong on {out['jev_errors_luna_also_wrong']:.1%} of Jev's errors")
    print(f"{'system':22s}" + "".join(f"{c:>18s}" for c in show))
    rows = [("jev_only", out["jev_only"]), ("luna_only", out["luna_only"]),
            ("cascade_cv_plain", out["cv_plain"]), ("cascade_cv_guarded", out["cv_guarded"])]
    for t in ("0.5", "0.7", "0.9"):
        rows.append((f"plain tau={t}", out["sweep_plain"][t]))
        rows.append((f"guarded tau={t}", out["sweep_guarded"][t]))
    for name, m in rows:
        print(f"{name:22s}" + "".join(f"{m[c]:18.4f}" for c in show))
    print("CV thresholds:", out["cv_plain"]["thresholds_per_fold"], out["cv_guarded"]["thresholds_per_fold"])


if __name__ == "__main__":
    main(*sys.argv[1:3])

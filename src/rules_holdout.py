"""Rule-level results on a patient-level split (answers the overfitting concern from Milestone 3).

The 53 patients of the physician-labelled rules are split once (seed 0) into a tuning half and a
test half. Prompt versions and the selective-Luna thresholds are chosen on the tuning half only.
Usage: uv run python src/rules_holdout.py     (no API use)   -> results/rules_holdout.json
"""
import json
import random

import pandas as pd

from common import RESULTS
from judge_eval import DISQUALIFYING, load_gold


def col(df, name, field="label"):
    rows = [json.loads(l) for l in open(RESULTS / f"{name}.jsonl")]
    return df.annotation_id.map(pd.Series({r["annotation_id"]: r[field] for r in rows}))


def coarse(l):
    return {"included": "met", "not included": "fails", "excluded": "fails"}.get(l, "neutral")


def stats(df, pred):
    k = pred.notna()
    g, p = df.expert_eligibility[k], pred[k]
    gd, pd_ = g.isin(DISQUALIFYING), p.isin(DISQUALIFYING)
    return {"n": int(k.sum()), "exact": float((p == g).mean()), "decision": float((p.map(coarse) == g.map(coarse)).mean()),
            "wrong_rejections": int((pd_ & ~gd).sum()), "missed_rejections": int((~pd_ & gd).sum())}


def main():
    df = load_gold()
    patients = sorted(df.patient_id.unique())
    rng = random.Random(0)
    rng.shuffle(patients)
    tune_p = set(patients[: len(patients) // 2])
    df["half"] = df.patient_id.map(lambda p: "tune" if p in tune_p else "test")
    preds = {"GPT-4 (TrialGPT paper)": df.gpt4_eligibility, "Jev v1 option names only": col(df, "judge_jev_v1"),
             "Jev v2 options with definitions": col(df, "judge_jev_v2"), "Jev v3 stricter wording": col(df, "judge_jev_v3"),
             "Luna v1": col(df, "judge_luna"), "Luna v2 strict": col(df, "judge_luna_v2")}
    conf = col(df, "judge_jev_v2", "confidence")
    out = {"patients": {"tune": len(tune_p), "test": len(patients) - len(tune_p)}, "judges": {}, "selective": {}, "where_luna_helps": {}}
    for name, p in preds.items():
        out["judges"][name] = {h: stats(df[df.half == h], p[df.half == h]) for h in ("tune", "test")}
    jev, luna = preds["Jev v2 options with definitions"], preds["Luna v1"]

    def selective(mask_fn, h):
        d = df[df.half == h]
        esc = mask_fn(d)
        pred = jev[d.index].where(~esc, luna[d.index])
        s = stats(d, pred)
        s["escalated"] = float(esc.mean())
        return s

    # thresholds chosen on the tuning half: best exact agreement
    best_tau, best = 0.0, -1
    for tau in [x / 20 for x in range(0, 21)]:
        s = selective(lambda d: conf[d.index] < tau, "tune")
        if s["exact"] > best:
            best_tau, best = tau, s["exact"]
    out["selective"]["confidence below threshold"] = {"tau_chosen_on_tune": best_tau,
                                                      **{h: selective(lambda d: conf[d.index] < best_tau, h) for h in ("tune", "test")}}
    out["selective"]["every Jev rejection"] = {h: selective(lambda d: jev[d.index].isin(DISQUALIFYING), h) for h in ("tune", "test")}
    out["selective"]["Jev only"] = {h: {**stats(df[df.half == h], jev[df.half == h]), "escalated": 0.0} for h in ("tune", "test")}
    out["selective"]["Luna only"] = {h: {**stats(df[df.half == h], luna[df.half == h]), "escalated": 1.0} for h in ("tune", "test")}
    # where is Luna better than Jev? (all rules, by slice)
    ok_j, ok_l = jev == df.expert_eligibility, luna == df.expert_eligibility
    slices = {"confidence < 0.5": conf < 0.5, "confidence 0.5 to 0.9": (conf >= 0.5) & (conf < 0.9), "confidence >= 0.9": conf >= 0.9,
              "inclusion rules": df.criterion_type == "inclusion", "exclusion rules": df.criterion_type == "exclusion",
              "Jev says reject": jev.isin(DISQUALIFYING), "negation rules": df.tags.map(lambda t: "negation" in t)}
    for name, m in slices.items():
        out["where_luna_helps"][name] = {h: {"n": int((m & (df.half == h)).sum()), "jev": float(ok_j[m & (df.half == h)].mean()),
                                             "luna": float(ok_l[m & (df.half == h)].mean())} for h in ("tune", "test")}
    json.dump(out, open(RESULTS / "rules_holdout.json", "w"), indent=1)
    print("patients", out["patients"])
    for name, v in out["judges"].items():
        print(f"{name:34s} tune exact {v['tune']['exact']:.3f} wrong-rej {v['tune']['wrong_rejections']:3d} | "
              f"test exact {v['test']['exact']:.3f} decision {v['test']['decision']:.3f} wrong-rej {v['test']['wrong_rejections']:3d} "
              f"missed {v['test']['missed_rejections']} (n={v['test']['n']})")
    for name, v in out["selective"].items():
        t = v["test"]
        print(f"selective: {name:28s} test exact {t['exact']:.3f} wrong-rej {t['wrong_rejections']} missed {t['missed_rejections']} "
              f"escalated {t['escalated']:.1%}" + (f"  (tau {v['tau_chosen_on_tune']})" if "tau_chosen_on_tune" in v else ""))
    for name, v in out["where_luna_helps"].items():
        print(f"slice {name:24s} tune n={v['tune']['n']:3d} jev {v['tune']['jev']:.3f} luna {v['tune']['luna']:.3f} | "
              f"test n={v['test']['n']:3d} jev {v['test']['jev']:.3f} luna {v['test']['luna']:.3f}")


if __name__ == "__main__":
    main()

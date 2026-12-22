"""Run-to-run variation of the two trial judges on TREC 2021 (three runs of every call).

Usage: uv run python src/repeats.py   (no API use)  -> results/repeats_trec_2021.json
"""
import json

from common import RESULTS
from final_eval import Run


def main():
    out = {"ndcg": {}, "label_agreement": {}}
    evals = [json.load(open(RESULTS / ("final_eval_trec_2021.json" if r == 1 else f"final_eval_trec_2021_r{r}.json"))) for r in (1, 2, 3)]
    for pool in ("search", "oracle"):
        for name in ("Jev trial judge", "Luna trial judge"):
            vals = [e["all75"][pool][name]["ndcg@10"][0] for e in evals]
            diffs = [e["all75"][pool]["Jev trial judge"]["diff_vs_luna_trial"][0] for e in evals]
            out["ndcg"][f"{pool} | {name}"] = {"runs": vals, "min": min(vals), "max": max(vals), "mean": sum(vals) / 3}
            out["ndcg"][f"{pool} | Jev minus Luna"] = {"runs": diffs, "min": min(diffs), "max": max(diffs)}
    runs = [Run("trec_2021", r) for r in (1, 2, 3)]
    pairs = sorted({(p, t) for name in ("search", "oracle") for p, ts in runs[0].pools[name].items() for t in ts})
    for name, attr in (("Jev trial judge", "jt"), ("Luna trial judge", "lt")):
        labs = [[getattr(r, attr).get(f"{p}|{t}")["verdict"]["label"] for p, t in pairs] for r in runs]
        same = sum(len({a, b, c}) == 1 for a, b, c in zip(*labs))
        out["label_agreement"][name] = [same, len(pairs)]
    json.dump(out, open(RESULTS / "repeats_trec_2021.json", "w"), indent=1)
    for k, v in out["ndcg"].items():
        print(f"{k:34s} runs {[round(x, 3) for x in v['runs']]}")
    for k, v in out["label_agreement"].items():
        print(f"{k}: same verdict in all three runs for {v[0]} of {v[1]} pairs ({v[0] / v[1]:.1%})")


if __name__ == "__main__":
    main()

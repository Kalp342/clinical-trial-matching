"""Turn each patient note into a ranked list of search conditions with Luna (our own version of
TrialGPT's keyword step). Usage: uv run python src/keyword_gen.py trec_2021
Writes data/<cohort>/id2queries_luna.json as {patient_id: {"summary": str, "conditions": [str]}}.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import judges
from common import DATA, RESULTS, load_queries

SYSTEM = ("You help search for clinical trials. Given a patient description, first summarise the patient's "
          "main medical problems in one or two sentences. Then list up to 32 key conditions to search trials "
          "for, ranked from most to least important for finding a relevant trial. Use standard medical terms, "
          "one condition per item, a few words each.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["summary", "conditions"],
          "properties": {"summary": {"type": "string"}, "conditions": {"type": "array", "items": {"type": "string"}}}}


def main(cohort):
    queries = load_queries(cohort)
    cache = judges.Cache(RESULTS / f"keywords_{cohort}_calls.jsonl")

    def work(item):
        pid, note = item
        hit = cache.get(pid)
        if hit:
            return hit
        out, usage = judges._luna_json(SYSTEM, f"Patient description:\n{note}", SCHEMA, "search_keywords")
        return cache.put(pid, {"out": out, "usage": usage})

    with ThreadPoolExecutor(8) as ex:
        calls = list(tqdm(ex.map(work, queries.items()), total=len(queries), desc=f"keywords {cohort}"))
    json.dump({c["key"]: c["out"] for c in calls}, open(DATA / cohort / "id2queries_luna.json", "w"), indent=1)
    tin, tout = sum(c["usage"]["in"] for c in calls), sum(c["usage"]["out"] for c in calls)
    n = [len(c["out"]["conditions"]) for c in calls]
    print(f"{cohort}: {len(calls)} patients, {sum(n) / len(n):.1f} conditions each, ${judges.cost({'in': tin, 'out': tout}, 'luna'):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])

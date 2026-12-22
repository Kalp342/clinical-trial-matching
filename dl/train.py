"""Train and evaluate a cross-encoder trial judge (deep learning project 3).

The judge reads (patient note, trial text) and predicts one of three TREC grades:
0 not relevant, 1 excluded, 2 eligible. Trials are ranked by the expected gain
2 P(eligible) + P(excluded), the same score that the Jev trial judge used, so the numbers compare
directly with the hosted Jev and Luna judges.

Modes
  full      fine-tune every weight of the encoder and a new 3-way head
  lora      freeze the encoder, train LoRA adapters (query and value projections) and the head
  zeroshot  no training: rank by the relevance logit of the original MedCPT cross-encoder

Examples
  python dl/train.py --mode full --lr 2e-5 --seed 0 --tag sweep_full_lr2e-5
  python dl/train.py --mode lora --lr auto --seed 1 --tag lora_s1
  python dl/train.py --mode full --lr auto --n_train 10 --seed 0 --tag n10_s0
  python dl/train.py --mode full --lr auto --subset jev --labels jev --seed 0 --tag distill_jev_s0
  python dl/train.py --mode zeroshot --tag zeroshot

Writes results/dl/<tag>.json (config, learning curve, val and test metrics) and
results/dl/preds/<tag>.jsonl (test predictions for each pair).
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import evaluate, load_qrels  # noqa: E402

DATA = ROOT / "data" / "dl"
OUT = ROOT / "results" / "dl"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "lora", "zeroshot"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="ncbi/MedCPT-Cross-Encoder")
    ap.add_argument("--lr", default="2e-5", help="a number, or 'auto' = best val result of sweep_<mode>_lr*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=60, help="number of training patients (nested subsets)")
    ap.add_argument("--subset", choices=["all", "jev"], default="all",
                    help="jev = only training pairs that have a saved Jev verdict")
    ap.add_argument("--labels", choices=["trec", "jev"], default="trec", help="jev = Jev probabilities as soft targets")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--min_steps", type=int, default=300, help="small subsets train at least this many steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_targets", choices=["qv", "all"], default="qv",
                    help="qv = query and value projections; all = every linear layer of the encoder")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--no_class_weights", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many training pairs")
    ap.add_argument("--trial_format", choices=["original", "criteria_first"], default="original",
                    help="criteria_first: title, conditions, then the first --crit_words words of the inclusion "
                         "and of the exclusion criteria, summary last, so both criteria fit in --max_len")
    ap.add_argument("--crit_words", type=int, default=80)
    return ap.parse_args()


def section(text, start, ends):
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = min([k for k in (text.find(e, i) for e in ends) if k >= 0] or [len(text)])
    return text[i:j].strip()


def criteria_first(trial, n_words):
    """Reorder the trial text (see dl/build_data.py) so that both criteria lists come before the summary."""
    first = lambda s: " ".join(s.split()[:n_words])  # noqa: E731
    title = section(trial, "Title:", ["\nTarget conditions:"])
    cond = section(trial, "Target conditions:", ["\nSummary:"])
    summ = section(trial, "Summary:", ["\nInclusion criteria:"])
    inc = section(trial, "Inclusion criteria:", ["\nExclusion criteria:"])
    exc = section(trial, "Exclusion criteria:", [])
    return (f"Title: {title}\nTarget conditions: {cond}\nInclusion criteria: {first(inc)}\n"
            f"Exclusion criteria: {first(exc)}\nSummary: {summ}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


FORMAT = {"trial_format": "original", "crit_words": 80}


def read(name):
    rows = [json.loads(line) for line in open(DATA / f"{name}.jsonl")]
    if FORMAT["trial_format"] == "criteria_first":
        for r in rows:
            r["trial"] = criteria_first(r["trial"], FORMAT["crit_words"])
    return rows


def pick_lr(a):
    if a.lr != "auto":
        return float(a.lr)
    best = None
    for f in OUT.glob(f"sweep_{a.mode}_lr*.json"):
        r = json.load(open(f))
        score = r["val"]["search"]["ndcg@10"]
        if best is None or score > best[0]:
            best = (score, r["config"]["lr"])
    if best is None:
        sys.exit(f"--lr auto: no sweep_{a.mode}_lr*.json in {OUT}. Run the sweep first.")
    print(f"lr auto: {best[1]} (val nDCG@10 {best[0]:.3f})")
    return best[1]


def training_rows(a):
    rows = read("train")
    order = json.load(open(DATA / "splits.json"))["train_order"]
    keep = set(order[:a.n_train])
    rows = [r for r in rows if r["pid"] in keep and r["grade"] >= 0]
    if a.subset == "jev" or a.labels == "jev":
        rows = [r for r in rows if r["jev"] is not None]
    if a.limit:
        rows = random.Random(0).sample(rows, min(a.limit, len(rows)))
    return rows


def targets(rows, labels):
    if labels == "jev":
        return torch.tensor([r["jev"] for r in rows], dtype=torch.float)
    return F.one_hot(torch.tensor([r["grade"] for r in rows]), 3).float()


def class_weights(t):
    counts = torch.bincount(t.argmax(1), minlength=3).float().clamp(min=1)
    w = counts.sum() / (3 * counts)
    return w / w.mean()


def batches(rows, tok, a, order):
    for i in range(0, len(order), a.batch):
        idx = order[i:i + a.batch]
        enc = tok([rows[j]["note"] for j in idx], [rows[j]["trial"] for j in idx], truncation="longest_first",
                  max_length=a.max_len, padding=True, return_tensors="pt")
        yield idx, enc


@torch.no_grad()
def predict(model, tok, rows, a, device, amp):
    """Return per pair: 3 class probabilities (trained modes) or one relevance logit (zeroshot)."""
    model.eval()
    out = [None] * len(rows)
    bs = a.batch * 4
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        enc = tok([r["note"] for r in chunk], [r["trial"] for r in chunk], truncation="longest_first",
                  max_length=a.max_len, padding=True, return_tensors="pt").to(device)
        with amp():
            logits = model(**enc).logits.float()
        vals = logits[:, 0] if logits.shape[1] == 1 else logits.softmax(-1)
        for j, v in enumerate(vals.cpu().tolist()):
            out[i + j] = v
    model.train()
    return out


def score_of(p):
    return p if isinstance(p, float) else 2 * p[2] + p[1]


def rank_metrics(rows, preds, qrels):
    """nDCG@10 and P@10 for the search pool and the labelled pool, ranking each pool by the judge
    score (ties keep the pool order, as in src/final_eval.py)."""
    pools = defaultdict(lambda: defaultdict(list))
    for r, p in zip(rows, preds):
        for name in r["pools"]:
            pools[name][r["pid"]].append((r["tid"], score_of(p)))
    res = {}
    for name, per in pools.items():
        run = {}
        for pid, items in per.items():
            order = sorted(range(len(items)), key=lambda i: (-items[i][1], i))
            run[pid] = [items[i][0] for i in order]
        agg, per_q = evaluate(run, {q: qrels[q] for q in run}, ks=())
        res[name] = {"ndcg@10": agg["ndcg@10"], "p@10": agg["p@10"],
                     "per_patient_ndcg@10": {q: m["ndcg@10"] for q, m in per_q.items()}}
    return res


def label_metrics(rows, preds):
    """Accuracy, macro-F1 and, on the labelled pool, the share of trials judged eligible for each
    true grade (accept rates by label)."""
    if not preds or isinstance(preds[0], float):
        return {}
    lab = [(r, p) for r, p in zip(rows, preds) if r["grade"] >= 0]
    y = np.array([r["grade"] for r, _ in lab])
    yhat = np.array([int(np.argmax(p)) for _, p in lab])
    f1s = []
    for c in range(3):
        tp = ((yhat == c) & (y == c)).sum()
        prec = tp / max((yhat == c).sum(), 1)
        rec = tp / max((y == c).sum(), 1)
        f1s.append(0 if tp == 0 else 2 * prec * rec / (prec + rec))
    conf = [[int(((y == t) & (yhat == g)).sum()) for g in range(3)] for t in range(3)]
    acc_rates = {}
    for g, name in [(2, "eligible"), (1, "excluded"), (0, "not relevant")]:
        sel = [int(np.argmax(p)) == 2 for r, p in lab if r["grade"] == g and "oracle" in r["pools"]]
        acc_rates[name] = sum(sel) / len(sel) if sel else float("nan")
    return {"accuracy": float((y == yhat).mean()), "macro_f1": float(np.mean(f1s)),
            "confusion_true_by_pred": conf, "oracle_accept_rate_by_true_label": acc_rates}


def evaluate_split(model, tok, rows, qrels, a, device, amp):
    t0 = time.time()
    preds = predict(model, tok, rows, a, device, amp)
    sec = time.time() - t0
    n_search = sum("search" in r["pools"] for r in rows)
    n_pat = len({r["pid"] for r in rows})
    m = rank_metrics(rows, preds, qrels)
    m.update(label_metrics(rows, preds))
    m["inference_sec_per_patient_20_trials"] = sec * (n_search / len(rows)) / n_pat
    return m, preds


def main():
    a = parse()
    FORMAT.update(trial_format=a.trial_format, crit_words=a.crit_words)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(exist_ok=True)
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    def amp():
        return torch.autocast(device_type="cuda", dtype=amp_dtype) if device == "cuda" else torch.autocast(
            device_type="cpu", enabled=False)

    qrels = {**load_qrels("trec_2021"), **load_qrels("trec_2022")}
    val_rows, test_rows = read("val"), read("test")
    tok = AutoTokenizer.from_pretrained(a.model)
    cfg = vars(a).copy()
    log = {"config": cfg, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "curve": []}

    if a.mode == "zeroshot":
        model = AutoModelForSequenceClassification.from_pretrained(a.model).to(device)
        log["trainable_params"] = 0
        log["val"], _ = evaluate_split(model, tok, val_rows, qrels, a, device, amp)
        log["test"], preds = evaluate_split(model, tok, test_rows, qrels, a, device, amp)
        return save(a, log, test_rows, preds)

    lr = pick_lr(a)
    cfg["lr"] = lr
    rows = training_rows(a)
    tgt = targets(rows, a.labels)
    w = (torch.ones(3) if a.no_class_weights else class_weights(tgt)).to(device)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3, ignore_mismatched_sizes=True)
    if a.mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=a.lora_r, lora_alpha=2 * a.lora_r,
                                                 lora_dropout=0.1,
                                                 target_modules=["query", "value"] if a.lora_targets == "qv"
                                                 else ["query", "key", "value", "dense"]))
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    log["trainable_params"] = sum(p.numel() for p in params)
    log["total_params"] = sum(p.numel() for p in model.parameters())
    log["n_train_pairs"] = len(rows)
    log["n_train_patients"] = len({r["pid"] for r in rows})
    log["class_weights"] = w.tolist()
    steps_per_epoch = math.ceil(len(rows) / a.batch)
    total = max(int(a.epochs * steps_per_epoch), a.min_steps)
    log["total_steps"] = total
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and amp_dtype == torch.float16)
    print(f"{a.tag}: {len(rows)} pairs from {log['n_train_patients']} patients, {total} steps, lr {lr}, "
          f"{log['trainable_params']:,} trainable params, {log['device']}", flush=True)

    g = torch.Generator().manual_seed(a.seed)
    step, run_loss, best, t0 = 0, [], None, time.time()
    while step < total:
        order = torch.randperm(len(rows), generator=g).tolist()
        for idx, enc in batches(rows, tok, a, order):
            enc = enc.to(device)
            y = tgt[idx].to(device)
            with amp():
                logits = model(**enc).logits.float()
            per = -(y * logits.log_softmax(-1)).sum(-1)
            loss = (per * (y @ w)).sum() / (y @ w).sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss.append(loss.item())
            if step % a.eval_every == 0 or step == total:
                vm, _ = evaluate_split(model, tok, val_rows, qrels, a, device, amp)
                point = {"step": step, "epoch": step / steps_per_epoch, "train_loss": float(np.mean(run_loss)),
                         "val_ndcg_search": vm["search"]["ndcg@10"], "val_ndcg_oracle": vm["oracle"]["ndcg@10"],
                         "val_macro_f1": vm.get("macro_f1"), "elapsed_sec": time.time() - t0}
                log["curve"].append(point)
                run_loss = []
                print(json.dumps(point), flush=True)
                if best is None or vm["search"]["ndcg@10"] > best[0]:
                    state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                    best = (vm["search"]["ndcg@10"], step, state, vm)
            if step >= total:
                break
    log["train_sec"] = time.time() - t0
    log["best_step"] = best[1]
    model.load_state_dict(best[2])
    log["val"] = best[3]
    log["test"], preds = evaluate_split(model, tok, test_rows, qrels, a, device, amp)
    save(a, log, test_rows, preds)


def save(a, log, rows, preds):
    json.dump(log, open(OUT / f"{a.tag}.json", "w"), indent=1)
    with open(OUT / "preds" / f"{a.tag}.jsonl", "w") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({"pid": r["pid"], "tid": r["tid"], "grade": r["grade"], "pools": r["pools"],
                                "pred": p, "score": score_of(p)}) + "\n")
    t = log["test"]
    print(f"{a.tag} done. test50 nDCG@10 search {t['search']['ndcg@10']:.3f}, "
          f"labelled pool {t['oracle']['ndcg@10']:.3f}", flush=True)


if __name__ == "__main__":
    main()

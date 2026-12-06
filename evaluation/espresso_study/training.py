"""Compare contrastive and groupwise losses on frozen passage/query embeddings."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluation.espresso_study.language import read_lines, save_lines
from evaluation.espresso_study.retrieval import aggregate, by, evaluate, json_file, load_dataset, rank

EPOCHS = 8
ADAPTER_RANK = 24
BATCH_SIZE = 24
TEMPERATURE = 0.07
PRIMARY_SEED = 13


class Adapter(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.down = nn.Linear(dimension, ADAPTER_RANK, bias=False)
        self.up = nn.Linear(ADAPTER_RANK, dimension, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, vectors):
        return F.normalize(vectors + self.up(self.down(vectors)), dim=-1)


def grouped_loss(pos, mask, neg, strategy):
    if strategy == "cl":
        groups, valid = pos, mask
    else:
        weighted = pos.masked_fill(~mask, 0)
        count = mask.cumsum(1).clamp_min(1)
        if strategy == "group":
            groups, valid = weighted.sum(1, keepdim=True) / count[:, -1:], mask[:, :1]
        elif strategy == "rgl":
            groups, valid = weighted.cumsum(1) / count, mask
        else:
            raise ValueError(strategy)
    negative_mass = torch.logsumexp(neg, dim=1, keepdim=True)
    return (torch.logaddexp(groups, negative_mass) - groups)[valid].mean()


def make_examples(dataset, annotations, label, m, *, noise=None, seed=PRIMARY_SEED):
    by_id = {x["id"]: x for x in annotations}
    pool = []
    for row in dataset["train"]:
        marker = by_id[row["id"]]
        gold = row["gold_passages"]
        if noise is not None and len(gold) < m:
            continue
        pool.append({"id": row["id"], "positives": (gold if label == "clean" else marker["BM25+Qwen"])[:m],
                     "gold": gold, "hard": marker["BM25"]})
    rng = np.random.default_rng(seed + 1012)
    if noise:
        slots = [(i, j) for i, row in enumerate(pool) for j in range(len(row["positives"]))]
        for selected in rng.choice(len(slots), round(len(slots) * noise), replace=False):
            i, j = slots[selected]
            row = pool[i]
            bad = [p for p in row["hard"] if p not in row["gold"] and p not in row["positives"]]
            if not bad:
                raise ValueError("Missing a distinct negative for the controlled noise experiment.")
            row["positives"][j] = bad[0]
    for row in pool:
        row["positive_errors"] = len(set(row["positives"]) - set(row["gold"]))
        row["excluded_negative"] = set(row["positives"])
        if label == "clean":
            row["excluded_negative"].update(row["gold"])
    return pool


def fit(examples, strategy, data, *, seed, train_records):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p, q = data["p"], data["q"]
    qp, pp = data["qp"], data["pp"]
    q_model, p_model = Adapter(q.shape[1]), Adapter(p.shape[1])
    optimizer = torch.optim.AdamW([*q_model.parameters(), *p_model.parameters()], lr=0.0018)
    width = max(len(row["positives"]) for row in examples)
    available = [j for key, j in pp.items() if int(key.split(":", 1)[0]) in train_records]

    for _ in range(EPOCHS):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), BATCH_SIZE):
            batch = [examples[i] for i in order[start:start + BATCH_SIZE]]
            qi, pi, pm, ni = [], [], [], []
            for row in batch:
                qi.append(qp[row["id"]])
                positives = [pp[key] for key in row["positives"]]
                pad = width - len(positives)
                pi.append(positives + [positives[0]] * pad)
                pm.append([True] * len(positives) + [False] * pad)
                excluded = {pp[key] for key in row["excluded_negative"]}
                hard = [pp[key] for key in row["hard"] if pp[key] not in excluded][:4]
                other = [item for item in available if item not in excluded and item not in hard]
                ni.append(hard + rng.choice(other, 8 - len(hard), replace=False).tolist())
            qi, pi, ni = torch.tensor(qi), torch.tensor(pi), torch.tensor(ni)
            mask = torch.tensor(pm)
            qv = q_model(q[qi])
            pv, nv = p_model(p[pi]), p_model(p[ni])
            pos = (qv[:, None] * pv).sum(-1) / TEMPERATURE
            neg = (qv[:, None] * nv).sum(-1) / TEMPERATURE
            in_batch = pi[:, 0]
            excluded = torch.tensor([[data["ids"][j] in row["excluded_negative"] for j in in_batch.tolist()]
                                     for row in batch])
            shared = (qv @ pv[:, 0].T / TEMPERATURE).masked_fill(excluded, -torch.inf)
            loss = grouped_loss(pos, mask, torch.cat((neg, shared), dim=1), strategy)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return q_model, p_model


def score_models(models, cases, data):
    q_model, p_model = models
    offsets = [data["qp"][c["id"]] for c in cases]
    with torch.inference_mode():
        scores = q_model(data["q"][offsets]) @ p_model(data["p"]).T
    orders = rank(scores.numpy())
    metrics = evaluate(cases, orders, data["pp"])
    return orders, {"overall": aggregate(metrics), "type": by(cases, metrics, "type"),
                    "form": by(cases, metrics, "form")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--embeddings", required=True, type=Path)
    p.add_argument("--checkpoints", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    dataset = load_dataset(args.run / "benchmark.json")
    notes = read_lines(args.run / "pseudo-labels.jsonl")
    enc = np.load(args.embeddings)
    ids = enc["ids"].tolist()
    data = {"p": torch.from_numpy(enc["p"]), "q": torch.from_numpy(enc["q_adaptive"]), "ids": ids,
            "qp": {key: i for i, key in enumerate(enc["case_ids"])},
            "pp": {key: i for i, key in enumerate(ids)}}
    criterion = {"F1": ("clean", "cl", 2), "F2": ("pseudo", "cl", 3),
                 "F3": ("pseudo", "group", 3), "F4": ("pseudo", "rgl", 3)}
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    measures, rankings = {}, {}
    for name, (label, loss, size) in criterion.items():
        t = time.perf_counter()
        examples = make_examples(dataset, notes, label, size)
        models = fit(examples, loss, data, seed=PRIMARY_SEED, train_records=set(dataset["train_records"]))
        order, metric = score_models(models, dataset["test"], data)
        torch.save({"query": models[0].state_dict(), "passage": models[1].state_dict(), "rank": ADAPTER_RANK,
                    "strategy": loss, "label": label}, args.checkpoints / f"{name}.pt")
        measures[name] = {**metric, "seconds_train_and_score": round(time.perf_counter() - t, 3),
                          "training_samples": len(examples), "training_positives_wrong": sum(
                              x["positive_errors"] for x in examples)}
        rankings[name] = order
        print(name, metric["overall"]["R@10"], flush=True)

    traces = [{"id": case["id"], **{key: [ids[j] for j in order[i, :15]]
                                   for key, order in rankings.items()}}
              for i, case in enumerate(dataset["test"])]
    save_lines(args.run / "trained-rankings.jsonl", traces)
    json_file(args.run / "training-metrics.json", {"models": measures, "epochs": EPOCHS,
                                                    "adapter_rank": ADAPTER_RANK, "seed": PRIMARY_SEED,
                                                    "parameterization": "Separate residual adapters on frozen vectors"})

    grouping = {}
    for size in (1, 2, 3):
        grouping[size] = {}
        for name in ("cl", "group", "rgl"):
            if size == 3:
                key = {"cl": "F2", "group": "F3", "rgl": "F4"}[name]
                grouping[size][name] = measures[key]["overall"]
                continue
            examples = make_examples(dataset, notes, "pseudo", size)
            model = fit(examples, name, data, seed=PRIMARY_SEED, train_records=set(dataset["train_records"]))
            grouping[size][name] = score_models(model, dataset["test"], data)[1]["overall"]
        print("M", size, {k: v["H@3"] for k, v in grouping[size].items()}, flush=True)

    seeds = (13, 23, 31)
    noise_results = {}
    for noise in (0.0, 0.1, 0.2, 0.3):
        noise_results[noise] = {}
        for strategy in ("cl", "group", "rgl"):
            observed, replaced = [], []
            for seed in seeds:
                sample = make_examples(dataset, notes, "clean", 2, noise=noise, seed=seed)
                model = fit(sample, strategy, data, seed=seed, train_records=set(dataset["train_records"]))
                observed.append(score_models(model, dataset["test"], data)[1]["overall"]["R@5"])
                replaced.append(sum(x["positive_errors"] for x in sample))
            noise_results[noise][strategy] = {
                "R@5_mean": round(float(np.mean(observed)), 6), "R@5_each_seed": observed,
                "R@5_sd": round(float(np.std(observed, ddof=1)), 6),
                "training_cases": len(sample), "positive_slots": sum(len(x["positives"]) for x in sample),
                "replaced": replaced,
            }
        print("noise", noise, {k: v["R@5_mean"] for k, v in noise_results[noise].items()}, flush=True)
    json_file(args.run / "grouping-and-noise.json", {"pseudo_positives_M": grouping,
                                                     "controlled_clean_M2_noise": noise_results, "seeds": seeds})


if __name__ == "__main__":
    main()

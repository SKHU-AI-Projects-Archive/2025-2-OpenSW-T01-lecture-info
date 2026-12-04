"""Train and compare redesigned course evidence retrieval on the frozen questions."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evaluation.espresso_study.generation import contained_titles, grade_facts, resume_prompts
from evaluation.espresso_study.language import load_llm, parse_analysis, read_lines
from evaluation.espresso_study.retrieval import json_file, load_dataset, rank
from utils.catalog_retrieval import compact
from utils.course_catalog import COURSE_DATA, load_course_rows
from utils.evidence_rag import EvidenceSearch, QueryPlan, answer_prompt, parse_plan, plan_prompt, project
from utils.prompt import analyze_query


METHODS = ('Dense', 'Clean', 'Redesign')
KINDS = {'T1': '단일 사실', 'T2': '복수 사실', 'T3': '조건 목록', 'T4': '강의 비교'}


def train(run, prior, history, target):
    import torch
    from evaluation.espresso_study.training import PRIMARY_SEED, fit, make_examples

    dataset = load_dataset(prior / 'benchmark.json')
    annotations = read_lines(prior / 'pseudo-labels.jsonl')
    torch.set_num_threads(4)
    with np.load(history / 'embeddings.npz') as enc:
        passages = enc['p']
        ids = enc['ids'].tolist()
        data = {'p': torch.from_numpy(passages), 'q': torch.from_numpy(enc['q0']), 'ids': ids,
                'qp': {name: i for i, name in enumerate(enc['case_ids'])}, 'pp': {name: i for i, name in enumerate(ids)}}
    examples = make_examples(dataset, annotations, 'clean', 2)
    target.parent.mkdir(parents=True, exist_ok=True)
    for name, path in (('cl', target), ('rgl', target.with_name(f'{target.stem}-rgl.npz'))):
        query, passage = fit(examples, name, data, seed=PRIMARY_SEED, train_records=set(dataset['train_records']))
        np.savez_compressed(path, source_sha256=np.array(dataset['source_sha256']), ids=np.array(ids), passages=passages,
                            query_down=query.down.weight.detach().numpy(), query_up=query.up.weight.detach().numpy(),
                            passage_down=passage.down.weight.detach().numpy(), passage_up=passage.up.weight.detach().numpy())
        print(f'{name} trained on {len(examples)} queries and {sum(len(row["positives"]) for row in examples)} gold passages', flush=True)
    benchmark = load_dataset(run / 'benchmark.json')
    prior_questions = {row['question'] for split in ('test', 'dev', 'train') for row in dataset[split]}
    assert not any(row['question'] in prior_questions for row in benchmark['test'])
    unique_targets = defaultdict(set)
    for row in benchmark['test']:
        unique_targets[row['type']].update(row['entities'])
    json_file(run / 'training.json', {'seed': PRIMARY_SEED, 'training_queries': len(examples),
                                    'gold_labels': sum(len(row['positives']) for row in examples),
                                    'training_records': dataset['train_records'],
                                    'train_record_overlap_by_type': {kind: sorted(ids.intersection(dataset['train_records']))
                                                                     for kind, ids in unique_targets.items()}})


def plan_queries(run, cache, batch):
    cases = load_dataset(run / 'benchmark.json')['test']
    rows = load_course_rows()
    vocab = {field: sorted({row[field] for _, row in rows}) for field in ('학과명', '이수구분')}
    before = [analyze_query(case['question']) for case in cases]
    after = [plan_prompt(case['question'], vocab) for case in cases]
    llm = load_llm()
    raw = resume_prompts(cache / 'query-plans.jsonl', 'query plans', before + after, llm, batch, 192)
    plans = []
    for case, old, new in zip(cases, before, after, strict=True):
        k, _, fields, parsed = parse_analysis(raw[old][0], case)
        plan = parse_plan(raw[new][0], case['question'], vocab)
        plans.append({'id': case['id'], 'baseline': {'fields': fields, 'k': k, 'parsed': parsed},
                      'redesign': asdict(plan), 'baseline_raw': raw[old][0], 'redesign_raw': raw[new][0]})
    json_file(run / 'plans.json', plans)


def encode(run, cache, device):
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_CACHE', str(COURSE_DATA.parents[1] / 'models'))
    from utils.embedding import get_embedding_model

    cases = load_dataset(run / 'benchmark.json')['test']
    plans = json.loads((run / 'plans.json').read_text(encoding='utf-8'))
    original = [case['question'] for case in cases]
    targets = [target for row in plans if row['redesign']['mode'] == 'compare' for target in row['redesign']['targets']]
    texts = list(dict.fromkeys(original + targets))
    model = get_embedding_model(cache_folder=os.environ['HF_HUB_CACHE'], device=device)
    vectors = np.asarray(model.embed_documents(texts), dtype=np.float32)
    np.savez_compressed(cache / 'new-queries.npz', texts=np.array(texts), vectors=vectors)


def prepare(run, cache, model_file, *, archived_plans=False):
    benchmark = load_dataset(run / 'benchmark.json')
    plans = {row['id']: row for row in json.loads((run / 'plans.json').read_text(encoding='utf-8'))}
    rows = load_course_rows()
    with np.load(model_file) as artifact:
        engine = EvidenceSearch(rows, artifact)
    with np.load(model_file.with_name(f'{model_file.stem}-rgl.npz')) as artifact:
        rgl = EvidenceSearch(rows, artifact)
    with np.load(cache / 'new-queries.npz') as encoded:
        vectors = dict(zip(encoded['texts'].tolist(), encoded['vectors'], strict=True))
    clean_order = {}
    result = []
    for case in benchmark['test']:
        q, key = case['question'], case['id']
        plan = (QueryPlan(**plans[key]['redesign']) if archived_plans
                else parse_plan(plans[key]['redesign_raw'], q, engine.vocabulary))
        vec = vectors[q][None, :]
        scores = {'Dense': vec @ engine.passages.T,
                  'Clean': project(vec, engine.query_down, engine.query_up) @ engine.learned.T,
                  'CleanRGL': project(vec, rgl.query_down, rgl.query_up) @ rgl.learned.T}
        for method, values in scores.items():
            top = rank(values)[0, :10].tolist()
            if method == 'CleanRGL':
                clean_order[key] = [engine.doc_ids[i] for i in top]
                continue
            fields = plans[key]['baseline']['fields']
            selected = [i for i in top if engine.fields[i] in fields] if fields else top
            evidence = engine.result(selected or top, 'rag')
            result.append({'id': key, 'method': method, 'question': q, 'ranking': [engine.doc_ids[i] for i in top], **evidence})
        proposed = engine.exact_scope(plan)
        if proposed is None:
            targets = plan.targets if plan.mode == 'compare' else ()
            proposed = engine.rank([vectors[text] for text in (q, *targets)], q, plan)
        result.append({'id': key, 'method': 'Redesign', 'question': q, 'plan': asdict(plan),
                       'ranking': proposed['evidence'], **proposed})
    return benchmark, result, clean_order, dict(rows)


def score_answer(case, answer, catalog):
    if not case['facts']:
        zero = re.search(r'(?<![\d.])0\s*(?:개|건|과목)|(?:강의|과목|수업)(?:은|는|이|가|도)?\s*'
                         r'(?:하나도\s*)?(?:없습니다|없어요|없다|없음)', answer)
        scope_names = {compact(row[field]) for row in catalog.values() for field in ('학과명', '학부명') if row[field]}
        without_scope = compact(answer)
        for name in sorted(scope_names, key=len, reverse=True):
            without_scope = without_scope.replace(name, ' ')
        mentions = contained_titles(without_scope, {row['강의명'] for row in catalog.values()})
        return {'complete': bool(zero) and not mentions, 'required_facts': 0, 'matched_facts': 0, 'extra_list_titles': sorted(mentions)}
    return grade_facts(case, answer, catalog)


def paired(test, rows, key):
    groups = defaultdict(list)
    by_id = {(row['id'], row['method']): row for row in rows}
    for case in test:
        base = by_id[case['id'], 'Dense'][key]
        current = by_id[case['id'], 'Redesign'][key]
        if base is not None:
            groups[case['group']].append(float(current) - float(base))
    values = np.array([np.mean(x) for x in groups.values()])
    sampled = np.random.default_rng(991).integers(0, len(values), (4000, len(values)))
    return {'intents': len(values), 'delta': float(values.mean()),
            'cluster_ci95': np.quantile(values[sampled].mean(axis=1), [0.025, 0.975]).tolist()}


def run_answers(run, cache, artifact, batch, *, archived_plans=False):
    benchmark, inputs, rgl_order, catalog = prepare(run, cache, artifact, archived_plans=archived_plans)
    test = benchmark['test']
    index = {case['id']: case for case in test}
    prompts = {row['id'] + row['method']: answer_prompt(row['question'], row['context'])
               for row in inputs if row['answer'] is None}
    unique = list(dict.fromkeys(prompts.values()))
    answers_path = cache / 'answers.jsonl'
    existing = ({r['prompt']: (r['text'], r['seconds']) for r in read_lines(answers_path)}
                if answers_path.exists() else {})
    if set(unique).issubset(existing):
        from transformers import AutoTokenizer

        model_cache = COURSE_DATA.parents[1] / 'models' / 'models--Qwen--Qwen3-4B'
        revision = (model_cache / 'refs' / 'main').read_text(encoding='utf-8').strip()
        tokenizer = AutoTokenizer.from_pretrained(model_cache / 'snapshots' / revision, local_files_only=True)
        answers = existing
    else:
        llm = load_llm()
        tokenizer = llm[1]
        answers = resume_prompts(answers_path, 'redesign answers', unique, llm, batch, 160)
    for item in inputs:
        if item['answer'] is None:
            item['answer'] = answers[prompts[item['id'] + item['method']]][0]
        case = index[item['id']]
        gold = set(case['gold_passages'])
        item.update(score_answer(case, item['answer'], catalog))
        item['recall'] = len(gold.intersection(item['ranking'][:10])) / len(gold) if gold else None
        item['context_recall'] = len(gold.intersection(item['evidence'])) / len(gold) if gold else None
        item['context_tokens'] = len(tokenizer.encode(item['context'], add_special_tokens=False))

    def summarize(group):
        grounded = [x for x in group if x['recall'] is not None]
        return {'n': len(group), 'correct': sum(x['complete'] for x in group),
                'R@10': round(float(np.mean([x['recall'] for x in grounded])), 6) if grounded else None,
                'context_recall': round(float(np.mean([x['context_recall'] for x in grounded])), 6) if grounded else None,
                'avg_context_tokens': round(float(np.mean([x['context_tokens'] for x in group])), 2),
                'routes': dict(Counter(x['route'] for x in group))}

    cohorts = {'all': test, 'no_exact_title': [c for c in test if not c['exact_title_present']],
               **{name: [c for c in test if c['type'] == name] for name in KINDS},
               **{form: [c for c in test if c['form'] == form] for form in ('official', 'description')}}
    cohorts['numeric_list'] = [c for c in cohorts['T3'] if c['gold_fields'] in ([], ['별점'])]
    cohorts['text_list'] = [c for c in cohorts['T3'] if c['gold_fields'] not in ([], ['별점'])]
    numeric_ids = {c['id'] for c in cohorts['numeric_list']}
    cohorts['semantic_questions'] = [c for c in test if c['id'] not in numeric_ids]
    summary = {}
    for name, group in cohorts.items():
        if not group:
            continue
        ids = {case['id'] for case in group}
        summary[name] = {method: summarize([x for x in inputs if x['id'] in ids and x['method'] == method]) for method in METHODS}
    rgl = [len(set(case['gold_passages']).intersection(rgl_order[case['id']])) / len(case['gold_passages'])
           for case in test if case['gold_passages']]
    json_file(run / 'metrics.json', {'benchmark_sha256': hashlib.sha256((run / 'benchmark.json').read_bytes()).hexdigest(),
                                    'groups': summary, 'unique_generated_prompts': len(unique),
                                    'clean_rgl_query_only_R@10': round(float(np.mean(rgl)), 6),
                                    'paired_deltas': {key: paired(test, inputs, key) for key in ('recall', 'complete')}})
    with (run / 'traces.jsonl').open('w', encoding='utf-8') as out:
        for item in inputs:
            out.write(json.dumps({key: val for key, val in item.items() if key != 'context'}, ensure_ascii=False) + '\n')
    print(summary['all'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'plan', 'encode', 'answer'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--prior', type=Path, default=Path('evaluation/runs/espresso-remeasurement-v1'))
    parser.add_argument('--history', type=Path, default=Path('models/espresso-remeasurement-v1'))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--archived-plans', action='store_true', help='Replay saved plans before scope validation was added.')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.stage == 'train':
        train(args.run, args.prior, args.history, args.model)
    elif args.stage == 'plan':
        plan_queries(args.run, args.cache, args.batch_size)
    elif args.stage == 'encode':
        encode(args.run, args.cache, args.device)
    else:
        run_answers(args.run, args.cache, args.model, args.batch_size, archived_plans=args.archived_plans)


if __name__ == '__main__':
    main()

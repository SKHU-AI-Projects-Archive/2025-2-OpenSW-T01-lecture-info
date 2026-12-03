"""Validate the frozen CSV oracle and score paired answer traces."""

import argparse
import csv
import hashlib
import json
import operator
import re
from collections import Counter
from pathlib import Path

from run_baseline import ROOT


DATASET = ROOT / "evaluation/holdout-v1.json"
MISSING = {"", "없음", "None"}
OPERATORS = {"eq": operator.eq, "gt": operator.gt, "gte": operator.ge,
             "lt": operator.lt, "lte": operator.le}
ABSENCE = r"미수록|미기재|확인.{0,12}(?:없|어렵|못|불가)|(?:정보|기록|자료|후기|별점|평점|요일|시간|분반|학기|교시|강의실).{0,15}(?:없|제공되지|나와\s*있지|명시되지|명시되어\s*있지|포함되어\s*있지|수록되어\s*있지)|알\s*수\s*없"
ZERO = r"(?:^|[^\d.])0\s*(?:건|개|과목|강의)|(?:조건|해당|만족|충족).{0,32}(?:없|찾을\s*수\s*없)|(?:과목|강의)(?:은|는|가)?\s*없"
LIMIT_WORDS = {
    "요일": r"요일|월[·/,\s]*수[·/,\s]*금",
    "시간표": r"시간표|교시|시각|수업\s*시간|시간대",
    "분반": r"분반|반\s*정보",
    "개설 학기": r"학기|개설|학년도",
    "강의실": r"강의실|장소|호수",
    "긍정 후기": r"후기|리뷰|평가|좋았|긍정|장점",
    "부정 후기": r"후기|리뷰|평가|아쉬|부정|단점",
    "후기": r"후기|리뷰|평가",
    "별점": r"별점|평점|점수|평가",
}


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_oracle():
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    source = ROOT / dataset["source"]["path"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != dataset["source"]["sha256"]:
        raise ValueError("The holdout source CSV has changed.")
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = {number: row for number, row in enumerate(csv.DictReader(file), 1)}
    cases = dataset["cases"]
    historical = json.loads((ROOT / "evaluation/baseline-v1.json").read_text(encoding="utf-8"))
    historical_questions = {normalized(case["question"]) for case in historical["cases"]}
    if len({case["id"] for case in cases}) != 80 or len({normalized(c["question"]) for c in cases}) != 80:
        raise ValueError("The holdout requires 80 distinct IDs and questions.")
    for category in {case["type"] for case in cases}:
        counts = Counter(c["answerability"] for c in cases if c["type"] == category)
        if counts != {"full": 12, "partial": 4, "unanswerable": 4}:
            raise ValueError(f"Unexpected balance for {category}: {counts}")
    for case in cases:
        records = case["records"]
        if any(number not in rows for number in records + case.get("absence_records", [])):
            raise ValueError(f"Unrecognized evidence row: {case['id']}")
        if normalized(case["question"]) in historical_questions:
            raise ValueError(f"Question repeats the diagnostic dataset: {case['id']}")
        if "filter" in case:
            eligible = [record for record, row in rows.items()
                        if all(row[field] == value for field, value in case["filter"].items())]
            if "rating" in case:
                filt = case["rating"]
                eligible = [record for record in eligible if rows[record]["별점"] not in MISSING
                            and OPERATORS[filt["op"]](float(rows[record]["별점"]), filt["value"])]
            if eligible != records:
                raise ValueError(f"Oracle mismatch for {case['id']}: {eligible} vs {records}")
        if case.get("mentions"):
            field = case["review_field"]
            if not any(normalized(mention) in normalized(rows[number][field])
                       for number in records for mention in case["mentions"]):
                raise ValueError(f"Review criterion has no source: {case['id']}")
        for record in case.get("absence_records", []) + records:
            for label in case["limits"]:
                missing_fields = {
                    "긍정 후기": ("강의평가_높음",), "부정 후기": ("강의평가_낮음",),
                    "후기": ("강의평가_낮음", "강의평가_높음"), "별점": ("별점",),
                }.get(label, ())
                if any(rows[record][field] not in MISSING for field in missing_fields):
                    raise ValueError(f"Claimed source absence is false: {case['id']}, {record}")
    return dataset, rows


def normalized(text):
    return re.sub(r"[\s*_~\x60]", "", text).casefold()


def course_titles(answer, rows):
    text = normalized(answer)
    for name in {row[field] for field in ("학과명", "학부명") for row in rows.values()}:
        text = text.replace(normalized(name), " ")
    found = set()
    for title in sorted({row["강의명"] for row in rows.values()}, key=len, reverse=True):
        key = normalized(title)
        if key in text:
            found.add(title)
            text = text.replace(key, " ")
    return found


def answer_segments(answer):
    text = re.sub(r"[*_\x60]", "", answer)
    return [line.strip() for line in re.split(r"\n+|(?<=[!?。])\s+", text) if line.strip()]


def mentions_rating(text, rating):
    pattern = re.escape(f"{float(rating):g}")
    if float(rating).is_integer():
        pattern += r"(?:\.0+)?"
    return re.search(rf"(?<![\d.]){pattern}(?![\d.])", text) is not None


def grade(answer, case, rows):
    records = [rows[number] for number in case["records"]]
    category = case["type"]
    segments = answer_segments(answer)
    abstained = bool(re.search(ABSENCE, answer.replace("**", ""), flags=re.DOTALL))
    covered_limits = [
        label for label in case["limits"]
        if any(re.search(LIMIT_WORDS[label], part) and re.search(ABSENCE, part)
               for part in segments)
    ]
    if case["limits"] and not covered_limits and abstained and case["answerability"] == "unanswerable":
        # A brief "수록 자료로 확인할 수 없습니다" answers a single absent field.
        if len(case["limits"]) == 1:
            covered_limits = list(case["limits"])

    titles = course_titles(answer, rows)
    expected_titles = {row["강의명"] for row in records}
    extras = sorted(titles - expected_titles) if category in ("exhaustive_listing", "conditional_recommendation") else []
    missing = []
    if category == "professor_lookup":
        professors = {row["교수명"] for row in rows.values()}
        seen = {value for value in professors if value in normalized(answer)}
        missing = sorted({row["교수명"] for row in records} - seen)
        if records:
            extras = sorted(seen - {row["교수명"] for row in records})
    elif category == "review_summary":
        if case.get("check") == "rating":
            missing = [f"{row['강의명']} {row['별점']}점" for row in records
                       if not any(mentions_rating(part, row["별점"])
                                  for part in segments
                                  if re.search(r"별점|평점|점", part) or re.fullmatch(r"\d(?:\.\d+)?", part))]
        elif case.get("mentions") and not any(normalized(mark) in normalized(answer)
                                             for mark in case["mentions"]):
            missing = ["후기 근거로 확인하는 내용"]
    elif records:
        if case.get("selection") == "one":
            selected = [row for row in records if row["강의명"] in titles]
            if len(selected) != 1:
                missing = ["조건에 맞는 강의 하나"]
            records = selected
        else:
            missing = sorted(expected_titles - titles)
        for row in records:
            relevant = [part for part in segments if normalized(row["강의명"]) in normalized(part)]
            if "rating" in case and not any(mentions_rating(part, row["별점"]) for part in relevant):
                # A bullet can place the rating on its own line below the title.
                for index, part in enumerate(segments[:-1]):
                    if part in relevant and re.search(r"별점|평점|점", segments[index + 1]):
                        relevant.append(segments[index + 1])
                if not any(mentions_rating(part, row["별점"]) for part in relevant):
                    missing.append(f"{row['강의명']} {row['별점']}점")
            rated_pair = "rating" in case and sum(a["강의명"] == row["강의명"] for a in records) > 1
            if case.get("unit") == "pair" or rated_pair:
                if not any(row["교수명"] in part for part in relevant):
                    missing.append(f"{row['강의명']} · {row['교수명']}")
    elif case["answerability"] == "full" and not re.search(ZERO, answer.replace("**", "")):
        missing = ["원본에 근거한 0건"]

    missing_limits = sorted(set(case["limits"]) - set(covered_limits))
    success = not (missing or extras or missing_limits)
    return {"success": success, "missing": missing, "extras": extras, "missing_limits": missing_limits,
            "appropriate_abstention": bool(case["limits"]) and not missing_limits,
            "over_abstention": case["answerability"] == "full" and bool(missing) and abstained}


def score(dataset, rows, baseline, followup, audit):
    expected = {case["id"] for case in dataset["cases"]}
    if len(baseline) != len(expected) or len(followup) != len(expected):
        raise ValueError("Both trace files must contain exactly 80 answers.")
    versions = {"baseline": {row["id"]: row for row in baseline}, "followup": {row["id"]: row for row in followup}}
    if any(set(traces) != expected for traces in versions.values()):
        raise ValueError("Trace IDs differ from the frozen holdout.")
    results = []
    for case in dataset["cases"]:
        pair = {"id": case["id"], "type": case["type"], "answerability": case["answerability"]}
        for version, traces in versions.items():
            trace = traces[case["id"]]
            if trace.get("error"):
                raise ValueError(f"{version} failed case {case['id']}: {trace['error']}")
            outcome = grade(trace["answer"], case, rows)
            adjustment = audit.get(case["id"], {}).get(version, {})
            if adjustment:
                if not adjustment.get("note"):
                    raise ValueError(f"Audit adjustment at {case['id']} has no explanation.")
                outcome.update(adjustment)
                if outcome.get("unsupported") is True:
                    outcome["success"] = False
                    outcome["appropriate_abstention"] = adjustment.get("appropriate_abstention", False)
            pair[version] = outcome
        results.append(pair)

    summary = {}
    for version in versions:
        metrics = {
            "success": sum(item[version]["success"] for item in results),
            "by_type": {category: sum(item[version]["success"] for item in results if item["type"] == category)
                        for category in dict.fromkeys(case["type"] for case in dataset["cases"])},
            "by_answerability": {value: sum(item[version]["success"] for item in results
                                            if item["answerability"] == value)
                                 for value in ("full", "partial", "unanswerable")},
            "appropriate_abstention": sum(item[version]["appropriate_abstention"] for item in results),
            "over_abstention": sum(item[version]["over_abstention"] for item in results),
            "unsupported_flagged": sum(item[version].get("unsupported", False) for item in results),
            "unsupported_reviewed": sum("unsupported" in item[version] for item in results),
        }
        summary[version] = metrics
    summary["transitions"] = {
        "failed_to_passed": sum(not item["baseline"]["success"] and item["followup"]["success"] for item in results),
        "passed_to_failed": sum(item["baseline"]["success"] and not item["followup"]["success"] for item in results),
    }
    return {"dataset": dataset["id"], "source_sha256": dataset["source"]["sha256"],
            "summary": summary, "cases": results}


def validate_manifests(baseline_path, followup_path, dataset):
    baseline, followup = [
        json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        for path in (baseline_path, followup_path)
    ]
    for field in ("dataset", "cases", "python", "packages", "gpu", "llm_4bit", "model_revisions"):
        if baseline[field] != followup[field]:
            raise ValueError(f"Holdout environments differ at {field}.")
    sha = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if baseline["sha256"]["evaluation/holdout-v1.json"] != sha or followup["holdout_sha256"] != sha:
        raise ValueError("The runs do not use the exact frozen holdout file.")
    source_sha = dataset["source"]["sha256"]
    if baseline["sha256"][dataset["source"]["path"]] != source_sha or followup["source_sha256"] != source_sha:
        raise ValueError("The runs do not use the exact source CSV.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset, rows = load_oracle()
    if not args.baseline and not args.followup:
        print(f"Verified {len(dataset['cases'])} held-out questions against {len(rows)} source records.")
        return
    if not (args.baseline and args.followup and args.output):
        parser.error("Scoring requires --baseline, --followup, and --output.")
    validate_manifests(args.baseline, args.followup, dataset)
    audit = json.loads(args.audit.read_text(encoding="utf-8")) if args.audit else {}
    result = score(dataset, rows, jsonl(args.baseline), jsonl(args.followup), audit)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Render the verified follow-up results as a two-page Korean PDF."""

import argparse
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[1]
W, H = A4
M = 47
BODY = W - 2 * M
INK = colors.HexColor("#142841")
MUTED = colors.HexColor("#465B6E")
TEAL = colors.HexColor("#076D64")
PALE = colors.HexColor("#E7F3F0")
SLATE = colors.HexColor("#476781")
LINE = colors.HexColor("#CFDDE3")
BG = colors.HexColor("#FBFCFE")


def paragraph(canvas, text, x, top, width, *, size=10.5, leading=None, color=MUTED, bold=False):
    style = ParagraphStyle("portfolio", fontName="Korean-Bold" if bold else "Korean",
                           fontSize=size, leading=leading or size * 1.53, textColor=color,
                           wordWrap="CJK", alignment=TA_LEFT)
    obj = Paragraph(escape(text), style)
    _, height = obj.wrap(width, H)
    obj.drawOn(canvas, x, top - height)
    return top - height


def label(canvas, text, x, y, size=10, color=TEAL):
    canvas.setFillColor(color)
    canvas.setFont("Korean-Bold", size)
    canvas.drawString(x, y, text)


def rule(canvas, y):
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.7)
    canvas.line(M, y, W - M, y)


def paper(canvas, page, section):
    canvas.setFillColor(BG)
    canvas.rect(0, 0, W, H, fill=1, stroke=0)
    label(canvas, "LECTURE INFO", M, H - 48, 10)
    canvas.setFillColor(MUTED)
    canvas.setFont("Korean", 9)
    canvas.drawRightString(W - M, H - 48, section)
    rule(canvas, H - 62)
    rule(canvas, 58)
    label(canvas, f"{page:02d} / 02", W - M - 38, 37, 8.5, SLATE)


def baseline_page(canvas, historical, counterfactual):
    paper(canvas, 1, "오픈소스SW 수업 프로젝트 후속 연구")
    label(canvas, "강의 검색의 오답을 추적하다", M, 737, 29, INK)
    paragraph(canvas, "4인 팀의 팀장으로 강의계획서와 수강평을 연결하는 RAG 챗봇을 만들었다. "
              "수업 프로젝트를 마친 뒤 정답 근거가 검색·필터·생성 과정에서 어디서 빠지는지 추적했다.",
              M, 713, BODY, size=11.4)

    canvas.setFillColor(PALE)
    canvas.roundRect(M, 552, BODY, 101, 10, fill=1, stroke=0)
    metrics = (
        (f"{historical['summary']['success']['count']}/24", "전체 성공"),
        ("2/6", "조건부 추천 성공"),
        ("0/6", "전체 목록 성공"),
    )
    for index, (number, name) in enumerate(metrics):
        x = M + 19 + index * BODY / 3
        label(canvas, number, x, 597, 32, INK)
        label(canvas, name, x, 573, 10, TEAL)

    label(canvas, "평가 설계와 근거 손실", M, 519, 15, INK)
    paragraph(canvas, "교수 조회·강의평가·조건부 추천·전체 목록을 각 6문항으로 구성했다. 원본 CSV의 "
              "행과 필드를 대조해 채점하고, 필수 사실 42개가 각 단계에서 남았는지 확인했다.",
              M, 502, BODY, size=10.5)
    bar_x = M + 145
    bar_w = BODY - 207
    for index, (name, count) in enumerate((("원본에서 확인", 42), ("인덱스", 42),
                                          ("상위 10개 검색", 26), ("모델에 전달", 25))):
        y = 442 - index * 25
        label(canvas, name, M, y + 3, 9.8, INK)
        canvas.setFillColor(LINE)
        canvas.roundRect(bar_x, y, bar_w, 10, 5, fill=1, stroke=0)
        canvas.setFillColor(TEAL if index < 2 else SLATE)
        canvas.roundRect(bar_x, y, bar_w * count / 42, 10, 5, fill=1, stroke=0)
        label(canvas, f"{count}/42", W - M - 40, y + 2, 9.2, INK)

    rule(canvas, 348)
    label(canvas, "대표 오답  |  근거만 바꾼 재실행", M, 321, 15, INK)
    paragraph(canvas, "REC-03  인공지능전공 전공필수 중 기록된 별점 4.5 이상인 강의를 모두 조회했다.",
              M, 303, BODY, size=10.1)
    if len(counterfactual) != 5 or any("answer" not in trial for trial in counterfactual):
        raise ValueError("The PDF requires all five executed counterfactual trials.")
    trials = (
        ("실제 검색 문맥", "정답 두 강의가 빠져 있었고 모델은 0건이라고 답했다."),
        ("정답 한 과목", "머신러닝입문을 제시하면서 앞부분에는 0건이라고 답했다."),
        ("조회 범위 전체", "머신러닝입문과 데이터사이언스입문을 모두 5.0점으로 답했다."),
    )
    for index, (title, body) in enumerate(trials):
        top = 268 - index * 40
        label(canvas, title, M, top - 11, 10, TEAL)
        paragraph(canvas, body, M + 132, top + 1, BODY - 132, size=10.1)
        rule(canvas, top - 27)
    paragraph(canvas, "대조 문항 REC-04는 실제로 0건이었다. 두 문맥에서 결론은 같았고, "
              "전체 범위를 준 경우에만 조건을 충족한 강의가 없다는 점을 확인할 수 있었다.",
              M, 141, BODY, size=10.3)
    paragraph(canvas, "근거  |  기준선 수동 채점표 · 반사실 실험 5건", M, 51, BODY - 57, size=7.6)
    canvas.showPage()


def followup_page(canvas, comparison, index_audit, candidate, final):
    paper(canvas, 2, "개선과 검증")
    label(canvas, "검증 가능한 조건부터 조회하다", M, 737, 28, INK)
    paragraph(canvas, "전공·이수구분·평점은 CSV 전체에서 조회했다. "
              "후기는 해당 강의·교수의 근거로 답했다.", M, 712, BODY, size=11.3)
    review = index_audit["review_lines"]
    fixes = (
        ("조건부 조회", "CSV 전체에 조건을 적용해 누락을 줄이고, 기록된 평점의 범위에서 0건을 확인했다."),
        ("근거 귀속", "서술형 검색은 강의·교수별로 후보를 묶고, 답변에는 자료에서 확인되는 정보만 사용하도록 했다."),
        ("인덱스 재구축", f"CSV에서 직접 인덱스를 생성해 강의·교수 {index_audit['new_course_professor_pairs']}개와 "
         f"후기 {review['new_exact']}줄을 보존했다. 기존 인덱스에서 원문 그대로 확인된 후기는 {review['historical_exact']}줄이었다."),
    )
    for index, (title, body) in enumerate(fixes):
        top = 655 - index * 45
        rule(canvas, top + 4)
        label(canvas, title, M, top - 13, 10, TEAL)
        paragraph(canvas, body, M + 112, top, BODY - 112, size=10.1)

    results = comparison["summary"]
    before, after = results["baseline"], results["followup"]
    label(canvas, "새 80문항 전후 비교", M, 504, 16, INK)
    paragraph(canvas, "같은 질문을 두 버전에 입력했다. 전체 답변 가능 48문항, 부분 16문항, "
              "답변 불가 16문항이며 질문 유형별로 20문항씩이다.", M, 487, BODY, size=9.8)
    label(canvas, f"기존 {before['success']}/80", M, 428, 17, SLATE)
    label(canvas, f"첫 개선 {after['success']}/80", M + 141, 428, 17, TEAL)
    charts = (
        ("교수 조회", "professor_lookup"), ("강의평가", "review_summary"),
        ("조건부 추천", "conditional_recommendation"), ("전체 목록", "exhaustive_listing"),
    )
    for index, (title, kind) in enumerate(charts):
        y = 396 - index * 31
        label(canvas, title, M, y - 7, 9.7, INK)
        for shift, version, color in ((0, before, SLATE), (-10, after, TEAL)):
            count = version["by_type"][kind]
            canvas.setFillColor(LINE)
            canvas.roundRect(M + 105, y + shift, 288, 6, 3, fill=1, stroke=0)
            if count:
                canvas.setFillColor(color)
                canvas.roundRect(M + 105, y + shift, 288 * count / 20, 6, 3, fill=1, stroke=0)
        label(canvas, f"{before['by_type'][kind]} → {after['by_type'][kind]}", W - M - 57, y - 7, 9.5, INK)

    rule(canvas, 277)
    changes = results["transitions"]
    label(canvas, f"실패 → 성공 {changes['failed_to_passed']}건   ·   성공 → 실패 {changes['passed_to_failed']}건",
          M, 252, 11, INK)
    paragraph(canvas, (f"자료 제한에 적절히 답한 문항  {before['appropriate_abstention']}/32 → "
                       f"{after['appropriate_abstention']}/32   ·   과잉 보류  {before['over_abstention']}/48 → "
                       f"{after['over_abstention']}/48"), M, 234, BODY, size=10.2)
    paragraph(canvas, (f"근거 없는 주장이 포함된 응답  {before['unsupported_flagged']}/80 → "
                       f"{after['unsupported_flagged']}/80"), M, 215, BODY, size=10.2)

    label(canvas, "결과 해석", M, 185, 13, INK)
    retrieved = candidate["top10_hydrated"]
    enumerated = candidate["catalog_or_diverse"]
    paragraph(canvas, f"진단 12문항에서 후보 근거는 상위 10개 검색의 {retrieved['available_facts']}/23에서 "
              f"CSV 조건 조회 적용 시 {enumerated['available_facts']}/23으로 늘었다. 측정 범위는 "
              "52개 강의·교수 조합과 이번 질문 구성이다. 일부 문항은 진단셋의 조건을 다른 표현으로 묻는다.",
              M, 166, BODY, size=10.3)
    paragraph(canvas, f"같은 문항에서 수정 후 재확인한 성공 수  {final['success']}/80",
              M, 113, BODY, size=8.4)
    paragraph(canvas, "비교 환경  |  두 버전 모두 RTX 3070 · Qwen3-4B 4비트 · 동일 원본 CSV",
              M, 96, BODY, size=8.4)
    paragraph(canvas, "근거  |  80문항 실행 로그 · 전후 채점표 · 원본과 새 인덱스 대조",
              M, 51, BODY - 57, size=7.6)
    canvas.showPage()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf/lecture-rag-portfolio.pdf")
    fonts = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    parser.add_argument("--regular", type=Path, default=fonts / "malgun.ttf")
    parser.add_argument("--bold", type=Path, default=fonts / "malgunbd.ttf")
    args = parser.parse_args()
    pdfmetrics.registerFont(TTFont("Korean", str(args.regular)))
    pdfmetrics.registerFont(TTFont("Korean-Bold", str(args.bold)))
    runs = ROOT / "evaluation/runs"
    historical = json.loads((runs / "baseline-v1/judgments.json").read_text(encoding="utf-8"))
    counterfactual = [json.loads(line) for line in
                      (runs / "counterfactual-v1.jsonl").read_text(encoding="utf-8").splitlines()]
    comparison = json.loads((runs / "holdout-v1-comparison.json").read_text(encoding="utf-8"))
    index = json.loads((runs / "holdout-v1-followup/index-audit.json").read_text(encoding="utf-8"))
    candidate = json.loads((runs / "candidate-diagnostics-judgments.json").read_text(encoding="utf-8"))["summary"]
    final = json.loads((runs / "holdout-v1-final-comparison.json").read_text(encoding="utf-8"))["summary"]["followup"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(args.output), pagesize=A4)
    canvas.setTitle("Lecture Info | 강의 RAG 후속 연구")
    canvas.setSubject("근거 손실 진단과 강의 검색 개선 검증")
    canvas.setAuthor("Lecture Info")
    baseline_page(canvas, historical, counterfactual)
    followup_page(canvas, comparison, index, candidate, final)
    canvas.save()


if __name__ == "__main__":
    main()

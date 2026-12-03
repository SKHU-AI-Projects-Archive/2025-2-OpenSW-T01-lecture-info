import csv
from pathlib import Path

from pydantic import BaseModel


COURSE_DATA = Path(__file__).resolve().parents[1] / "data" / "cleaned_data.csv"
MISSING_VALUES = {"", "없음", "None"}


class Course(BaseModel):
    id: str
    name: str
    professor: str
    department: str
    category: str
    rating: float | None


def load_course_rows(path: Path = COURSE_DATA) -> list[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as data:
        return [
            (record, {key: (value or "").strip() for key, value in row.items() if key is not None})
            for record, row in enumerate(csv.DictReader(data), 1)
            if (row["강의명"] or "").strip() not in MISSING_VALUES
            and (row["교수명"] or "").strip() not in MISSING_VALUES
        ]


def load_courses() -> list[Course]:
    courses = []
    for _, row in load_course_rows():
        name, professor, rating = row["강의명"], row["교수명"], row["별점"]
        courses.append(Course(
            id=f"{name}::{professor}",
            name=name,
            professor=professor,
            department=row["학과명"],
            category=row["이수구분"],
            rating=None if rating in MISSING_VALUES else float(rating),
        ))
    return courses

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


def load_courses() -> list[Course]:
    courses = []
    with COURSE_DATA.open(encoding="utf-8-sig", newline="") as data:
        for row in csv.DictReader(data):
            name = row["강의명"].strip()
            professor = row["교수명"].strip()
            if name in MISSING_VALUES or professor in MISSING_VALUES:
                continue

            rating = row["별점"].strip()
            courses.append(Course(
                id=f"{name}::{professor}",
                name=name,
                professor=professor,
                department=row["학과명"].strip(),
                category=row["이수구분"].strip(),
                rating=None if rating in MISSING_VALUES else float(rating),
            ))

    return courses

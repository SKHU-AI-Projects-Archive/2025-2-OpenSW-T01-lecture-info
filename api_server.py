import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from utils.chatbot import init_chatbot, chatbot
from utils.course_catalog import Course, load_courses

WEB_DIR = Path(__file__).resolve().parent / "web"

# ------------------ ⭐ Lifespan 정의 ⭐ ------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 FastAPI 시작 → LLM + VectorDB 로딩 시작...")
    init_chatbot()        # ← 여기서 LLM, tokenizer, vectordb 로딩됨
    print("✅ FastAPI 준비 완료!")
    yield
    print("🛑 FastAPI 종료 → 리소스 정리 중...")
# ---------------------------------------------------------

# lifespan 적용된 FastAPI 인스턴스 생성
app = FastAPI(lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def show_frontend():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/courses", response_model=list[Course])
def list_courses():
    return load_courses()

# ------------------ API ------------------
class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str

@app.post("/chat", response_model=ChatResponse)
def handle_chat(request: ChatRequest):
    answer = chatbot(request.query)
    return ChatResponse(answer=answer)
# -------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

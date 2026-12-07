import os
import shutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app.config import settings
from app.ingest import ingest_pdf
from app.rag_chain import query_documents

app = FastAPI(
    title="RAG Document Q&A Assistant",
    description="Grounded PDF question answering with LangChain, ChromaDB, and FastAPI.",
    version="1.0.0",
)

UPLOAD_DIR = "./data"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, example="What are the key findings in the report?")
    top_k: int = Field(default=settings.top_k, ge=1, le=15)


class Citation(BaseModel):
    source_id: int
    source: str
    page: int | str
    relevance_score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


@app.get("/", include_in_schema=False)
def serve_chat_ui():
    return FileResponse("static/index.html")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ingest")
async def upload_and_ingest(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=settings.chunk_size),
    chunk_overlap: int = Form(default=settings.chunk_overlap),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    saved_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        stats = ingest_pdf(
            file_path=saved_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return {"status": "indexed", **stats}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {str(exc)}")


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    try:
        result = query_documents(question=payload.question, top_k=payload.top_k)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(exc)}")
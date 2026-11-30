"""FastAPI-слой: тонкий, вся логика в RagService."""
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .errors import RagError
from .rag import RagService

state: dict[str, RagService] = {}


def get_service() -> RagService:
    if "svc" not in state:
        state["svc"] = RagService()
    return state["svc"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()
    yield


app = FastAPI(title="RAG Document Assistant", lifespan=lifespan)


@app.exception_handler(RagError)
async def rag_error_handler(_, exc: RagError):
    return JSONResponse(status_code=exc.status_code, content={"error": type(exc).__name__, "detail": str(exc)})


class AskBody(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "provider": get_service().s.provider}


@app.post("/documents")
async def upload(file: UploadFile = File(...)):
    svc = get_service()
    # читаем с запасом +1 байт: так лимит проверяется, не загружая гигабайты в память
    limit = svc.s.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    return svc.ingest(file.filename or "unnamed", data)


@app.get("/documents")
def documents():
    return get_service().list_documents()


@app.delete("/documents/{doc_id}")
def delete(doc_id: str):
    get_service().delete_document(doc_id)
    return {"deleted": doc_id}


@app.post("/chat")
def chat(body: AskBody):
    ans = get_service().ask(body.question)
    return asdict(ans)

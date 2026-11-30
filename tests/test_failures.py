"""Сценарии «ломаем проект»: каждый тест — это конкретный сбой и ожидаемое поведение."""
import io

import pytest
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app import api
from app.config import Settings
from app.errors import (
    EmptyDocumentError,
    FileTooLarge,
    InvalidQuestion,
    LLMUnavailable,
    TooManyChunks,
    UnsupportedFileType,
)
from app.providers import RetryingEmbeddings
from app.rag import FALLBACK_TEXT, RagService

TEXT = "Отпуск составляет 28 календарных дней в год. Заявление подаётся за 14 дней.".encode()


def make(tmp_path, **kw) -> RagService:
    return RagService(Settings(provider="fake", chroma_dir=str(tmp_path), llm_retries=1, **kw))


def make_blank_pdf() -> bytes:
    """Минимальный валидный PDF без текстового слоя (имитация скана без OCR)."""
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def make_text_pdf(pages: list[str]) -> bytes:
    """Минимальный валидный PDF с текстом (ASCII) на нескольких страницах для проверки page-метаданных."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    pages_root_placeholder = add_obj(b"")  # заполним позже

    for text in pages:
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 50 700 Td ({esc}) Tj ET".encode("ascii")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_root_placeholder} 0 R "
            f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_root_placeholder - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_root_placeholder} 0 R >>".encode("ascii"))

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return out.getvalue()


def test_happy_path_with_citation(tmp_path):
    svc = make(tmp_path)
    svc.ingest("hr.txt", TEXT)
    a = svc.ask("Сколько дней отпуска в год?")
    assert not a.fallback and "28" in a.answer and "[1]" in a.answer
    assert a.sources and a.sources[0].source == "hr.txt"


def test_pdf_ingest_preserves_page_numbers(tmp_path):
    pdf = make_text_pdf(["Vacation policy allows 28 days.", "Remote work budget is 50000."])
    svc = make(tmp_path)
    res = svc.ingest("policy.pdf", pdf)
    assert res["chunks"] == 2
    a = svc.ask("What is remote work budget?")
    assert not a.fallback and "50000" in a.answer
    assert a.sources[0].source == "policy.pdf" and a.sources[0].page == 2


def test_docx_ingest(tmp_path):
    d = Document()
    d.add_paragraph("Бюджет на обучение 50000 рублей.")
    buf = io.BytesIO()
    d.save(buf)
    svc = make(tmp_path)
    assert svc.ingest("a.docx", buf.getvalue())["chunks"] == 1


def test_empty_document(tmp_path):
    with pytest.raises(EmptyDocumentError):
        make(tmp_path).ingest("e.txt", b"   \n  ")


def test_corrupt_pdf(tmp_path):
    with pytest.raises(EmptyDocumentError):
        make(tmp_path).ingest("x.pdf", b"not a pdf")


def test_scan_pdf_without_text(tmp_path):
    with pytest.raises(EmptyDocumentError):
        make(tmp_path).ingest("scan.pdf", make_blank_pdf())


def test_unsupported_type(tmp_path):
    with pytest.raises(UnsupportedFileType):
        make(tmp_path).ingest("x.exe", b"MZ")


def test_file_too_large(tmp_path):
    with pytest.raises(FileTooLarge):
        make(tmp_path, max_upload_mb=0).ingest("a.txt", b"x")


def test_too_many_chunks(tmp_path):
    with pytest.raises(TooManyChunks):
        make(tmp_path, max_chunks_per_doc=1, chunk_size=50, chunk_overlap=0).ingest("a.txt", TEXT * 5)


def test_question_limits(tmp_path):
    svc = make(tmp_path, max_question_chars=10)
    with pytest.raises(InvalidQuestion):
        svc.ask("  ")
    with pytest.raises(InvalidQuestion):
        svc.ask("очень длинный вопрос" * 5)


def test_fallback_on_empty_index(tmp_path):
    a = make(tmp_path).ask("Что угодно?")
    assert a.fallback and a.answer == FALLBACK_TEXT and a.reason == "empty_index"


def test_fallback_on_irrelevant_question(tmp_path):
    svc = make(tmp_path)
    svc.ingest("hr.txt", TEXT)
    a = svc.ask("Как приготовить борщ?")
    assert a.fallback and a.reason.startswith("low_relevance")


def test_llm_says_no_answer(tmp_path):
    svc = make(tmp_path, min_relevance=0.0)
    svc.llm = lambda p: "NO_ANSWER"
    svc.ingest("hr.txt", TEXT)
    assert svc.ask("отпуск").reason == "llm_no_answer"


def test_llm_api_down_retries_then_503(tmp_path, monkeypatch):
    import app.providers as p

    calls = {"n": 0}

    def boom(prompt):
        calls["n"] += 1
        raise ConnectionError("rate limit 429")

    monkeypatch.setattr(p, "_fake_llm", boom)
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    svc = make(tmp_path)
    svc.ingest("hr.txt", TEXT)
    with pytest.raises(LLMUnavailable):
        svc.ask("Сколько дней отпуска?")
    assert calls["n"] == 2  # 1 попытка + 1 ретрай


def test_embeddings_down_retries_then_503(tmp_path, monkeypatch):
    import app.providers as p

    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    svc = make(tmp_path)
    svc.ingest("hr.txt", TEXT)  # сначала кладём документ, чтобы ask реально пошёл в embeddings

    calls = {"docs": 0, "query": 0}

    class Dead:
        def embed_documents(self, texts):
            calls["docs"] += 1
            raise ConnectionError("429 Too Many Requests")

        def embed_query(self, text):
            calls["query"] += 1
            raise ConnectionError("ollama down")

    svc.store._embedding_function = RetryingEmbeddings(Dead(), provider="fake", retries=1)
    with pytest.raises(LLMUnavailable):
        svc.ingest("hr2.txt", TEXT + b" extra")
    with pytest.raises(LLMUnavailable):
        svc.ask("Сколько дней отпуска?")
    assert calls["docs"] == 2 and calls["query"] == 2


def test_reupload_is_idempotent(tmp_path):
    svc = make(tmp_path)
    r1 = svc.ingest("hr.txt", TEXT)
    r2 = svc.ingest("hr.txt", TEXT)
    assert r1["doc_id"] == r2["doc_id"]
    assert sum(d["chunks"] for d in svc.list_documents()) == 1


def test_http_endpoints_and_error_mapping(tmp_path, monkeypatch):
    import app.providers as p

    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    c = TestClient(api.app)

    # 413: размер файла
    api.state["svc"] = make(tmp_path / "size", max_upload_mb=0)
    r = c.post("/documents", files={"file": ("a.txt", b"hello")})
    assert r.status_code == 413 and r.json()["error"] == "FileTooLarge"

    # 413: лимит чанков
    api.state["svc"] = make(tmp_path / "chunks", max_chunks_per_doc=1, chunk_size=50, chunk_overlap=0)
    r = c.post("/documents", files={"file": ("big.txt", TEXT * 5)})
    assert r.status_code == 413 and r.json()["error"] == "TooManyChunks"

    # Основной сервис: health, 422, 415, 400, CRUD + chat, 503
    svc = make(tmp_path / "main", max_question_chars=100)
    api.state["svc"] = svc

    assert c.get("/health").status_code == 200
    assert c.post("/documents", files={"file": ("e.txt", b"")}).status_code == 422
    assert c.post("/documents", files={"file": ("scan.pdf", make_blank_pdf())}).status_code == 422
    assert c.post("/documents", files={"file": ("x.exe", b"MZ")}).status_code == 415
    assert c.post("/chat", json={"question": ""}).status_code == 400
    assert c.post("/chat", json={"question": "x" * 101}).status_code == 400

    up = c.post("/documents", files={"file": ("hr.txt", TEXT)})
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]
    assert len(c.get("/documents").json()) == 1

    chat = c.post("/chat", json={"question": "Сколько дней отпуска?"})
    assert chat.status_code == 200 and "[1]" in chat.json()["answer"]

    # 503 при падении LLM
    svc.llm = lambda prompt: (_ for _ in ()).throw(LLMUnavailable("rate limit 429"))
    err503 = c.post("/chat", json={"question": "Сколько дней отпуска?"})
    assert err503.status_code == 503 and err503.json()["error"] == "LLMUnavailable"

    assert c.delete(f"/documents/{doc_id}").status_code == 200
    assert c.get("/documents").json() == []

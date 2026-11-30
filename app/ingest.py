"""Загрузка документов (PDF/DOCX/TXT/MD) и чанкинг."""
import hashlib
import io
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import Settings
from .errors import EmptyDocumentError, FileTooLarge, TooManyChunks, UnsupportedFileType

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Возвращает [(номер_страницы|None, текст)]. Для DOCX страниц нет — одна «секция»."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise UnsupportedFileType(f"Формат {ext or '?'} не поддерживается. Допустимо: {sorted(SUPPORTED)}")
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for t in doc.tables:
            parts += [" | ".join(c.text for c in row.cells) for row in t.rows]
        return [(None, "\n".join(parts))]
    return [(None, data.decode("utf-8", errors="replace"))]


def build_chunks(filename: str, data: bytes, s: Settings) -> tuple[str, list[Document]]:
    """Валидация -> парсинг -> чанкинг. Возвращает (doc_id, chunks)."""
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise FileTooLarge(f"Файл больше лимита {s.max_upload_mb} МБ")
    try:
        pages = extract_pages(filename, data)
    except (UnsupportedFileType, FileTooLarge):
        raise
    except Exception as e:  # битый/зашифрованный файл
        raise EmptyDocumentError(f"Не удалось прочитать {filename}: {type(e).__name__}: {e}") from e

    if not any(text.strip() for _, text in pages):
        raise EmptyDocumentError(
            f"В {filename} нет извлекаемого текста (пустой файл или скан без OCR)."
        )

    doc_id = hashlib.sha256(data).hexdigest()[:16]  # одинаковый файл -> одинаковый id (идемпотентность)
    splitter = RecursiveCharacterTextSplitter(chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
    chunks: list[Document] = []
    for page, text in pages:
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            meta = {"doc_id": doc_id, "source": filename, "chunk": len(chunks)}
            if page is not None:
                meta["page"] = page
            chunks.append(Document(page_content=piece, metadata=meta))
    if len(chunks) > s.max_chunks_per_doc:
        raise TooManyChunks(f"{len(chunks)} чанков превышает лимит {s.max_chunks_per_doc}")
    return doc_id, chunks

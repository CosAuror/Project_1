"""RAG-ядро: индексация, поиск, ответ с цитатами, fallback."""
from dataclasses import dataclass, field

from langchain_chroma import Chroma

from .config import Settings, get_settings
from .errors import InvalidQuestion, LLMUnavailable
from .ingest import build_chunks
from .providers import LLMFn, get_embeddings, get_llm

FALLBACK_TEXT = "Не нашёл ответа в загруженных документах."

PROMPT = """Ты — ассистент по документам. Отвечай ТОЛЬКО на основе контекста ниже.
Дай краткий полный ответ (1–2 предложения) с фактами из контекста и ссылайся на источники в формате [1], [2] по номерам фрагментов.
Ответь ровно NO_ANSWER только в том случае, если в контексте совсем нет информации по теме вопроса.

КОНТЕКСТ:
{context}

ВОПРОС: {question}
ОТВЕТ:"""


@dataclass
class Source:
    n: int
    source: str
    page: int | None
    score: float
    text: str


@dataclass
class Answer:
    answer: str
    fallback: bool
    sources: list[Source] = field(default_factory=list)
    reason: str = ""  # почему сработал fallback (для отладки/метрик)


class RagService:
    def __init__(self, settings: Settings | None = None, llm: LLMFn | None = None):
        self.s = settings or get_settings()
        self.llm = llm or get_llm(self.s)
        self.store = Chroma(
            collection_name=self.s.collection,
            embedding_function=get_embeddings(self.s),
            persist_directory=self.s.chroma_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )

    # ---- индексация ----
    def ingest(self, filename: str, data: bytes) -> dict:
        doc_id, chunks = build_chunks(filename, data, self.s)
        try:
            self.store.delete(where={"doc_id": doc_id})  # переиндексация без дублей
            self.store.add_documents(chunks, ids=[f"{doc_id}-{c.metadata['chunk']}" for c in chunks])
        except LLMUnavailable:
            raise
        except Exception as e:  # noqa: BLE001 — недоступные embeddings или БД
            raise LLMUnavailable(f"Embeddings недоступны: {type(e).__name__}: {e}") from e
        return {"doc_id": doc_id, "filename": filename, "chunks": len(chunks)}

    def list_documents(self) -> list[dict]:
        got = self.store.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for m in got["metadatas"]:
            d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "filename": m["source"], "chunks": 0})
            d["chunks"] += 1
        return list(docs.values())

    def delete_document(self, doc_id: str) -> None:
        self.store.delete(where={"doc_id": doc_id})

    # ---- поиск ----
    def retrieve(self, question: str) -> list[Source]:
        # Пустая коллекция -> не тратим вызов embeddings и не ловим предупреждения Chroma.
        if self.store._collection.count() == 0:
            return []
        try:
            hits = self.store.similarity_search_with_score(question, k=self.s.top_k)
        except LLMUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            raise LLMUnavailable(f"Поиск недоступен (embeddings): {type(e).__name__}: {e}") from e
        return [
            Source(n=i + 1, source=d.metadata["source"], page=d.metadata.get("page"),
                   score=round(1 - dist, 4), text=d.page_content)
            for i, (d, dist) in enumerate(hits)
        ]

    # ---- ответ ----
    def ask(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            raise InvalidQuestion("Пустой вопрос")
        if len(question) > self.s.max_question_chars:
            raise InvalidQuestion(f"Вопрос длиннее {self.s.max_question_chars} символов")

        sources = self.retrieve(question)
        if not sources:
            return Answer(FALLBACK_TEXT, True, [], reason="empty_index")
        # Fallback №1: ретривер не нашёл ничего достаточно близкого — LLM даже не зовём (экономия и нет галлюцинаций).
        if sources[0].score < self.s.min_relevance:
            return Answer(FALLBACK_TEXT, True, [], reason=f"low_relevance({sources[0].score})")

        context = "\n\n".join(f"[{x.n}] ({x.source}) {x.text}" for x in sources)
        text = self.llm(PROMPT.format(context=context, question=question)).strip()
        # Fallback №2: модель сама сказала, что ответа в контексте нет.
        if not text or "NO_ANSWER" in text:
            return Answer(FALLBACK_TEXT, True, [], reason="llm_no_answer")
        return Answer(text, False, sources)

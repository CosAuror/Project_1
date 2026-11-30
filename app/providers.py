"""Фабрика LLM и embeddings. Единственное место, знающее про конкретных провайдеров."""
import hashlib
import math
import re
import time
from typing import Callable

from langchain_core.embeddings import Embeddings

from .config import Settings
from .errors import LLMUnavailable

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class HashEmbeddings(Embeddings):
    """Офлайн-эмбеддинги: hashing bag-of-words, L2-нормированные.

    Не семантические (нет синонимов), но детерминированные и бесплатные —
    нужны, чтобы тесты, CI и демо работали без Ollama/OpenAI.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            tok = tok[:6]  # грубый "стемминг" для русского/английского
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class RetryingEmbeddings(Embeddings):
    """Обёртка над любым провайдером embeddings: ретраи с backoff и маппинг сбоев в LLMUnavailable."""

    def __init__(self, inner: Embeddings, provider: str, retries: int):
        self.inner = inner
        self.provider = provider
        self.retries = retries

    def _run(self, fn: Callable[[], object]):
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 — SDK-ошибки у провайдеров разные (429, timeout, connection)
                last = e
                if attempt < self.retries:
                    time.sleep(0.5 * 2**attempt)  # экспоненциальный backoff
        raise LLMUnavailable(
            f"Embeddings ({self.provider}) недоступны: {type(last).__name__}: {last}"
        ) from last

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._run(lambda: self.inner.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._run(lambda: self.inner.embed_query(text))


class OllamaClientEmbeddings(Embeddings):
    """LangChain-совместимый адаптер поверх официального SDK ollama.Client."""

    def __init__(self, model: str, base_url: str, timeout: float):
        import ollama

        self.model = model
        self.client = ollama.Client(host=base_url, timeout=timeout)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        res = self.client.embed(model=self.model, input=texts)
        return [list(v) for v in res["embeddings"]]

    def embed_query(self, text: str) -> list[float]:
        res = self.client.embed(model=self.model, input=text)
        return list(res["embeddings"][0])


def get_embeddings(s: Settings) -> Embeddings:
    if s.provider == "fake":
        inner: Embeddings = HashEmbeddings()
    elif s.provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        inner = OpenAIEmbeddings(
            model=s.openai_embed_model,
            api_key=s.openai_api_key or None,
            timeout=s.llm_timeout_s,
            max_retries=0,  # ретраями управляет RetryingEmbeddings для предсказуемого backoff
        )
    else:
        inner = OllamaClientEmbeddings(
            model=s.ollama_embed_model,
            base_url=s.ollama_base_url,
            timeout=s.llm_timeout_s,
        )
    return RetryingEmbeddings(inner, provider=s.provider, retries=s.llm_retries)


# LLM представлен простой функцией prompt -> str: так легко подменять и тестировать.
LLMFn = Callable[[str], str]

_CHUNK_HDR = re.compile(r"^\[(\d+)\]\s+\([^)]*\)\s*", re.MULTILINE)


def _fake_llm(prompt: str) -> str:
    """Экстрактивная «модель»: возвращает самое релевантное вопросу предложение с цитатой [n]."""
    ctx = prompt.split("КОНТЕКСТ:", 1)[-1].split("ВОПРОС:", 1)[0].strip()
    question = prompt.rsplit("ВОПРОС:", 1)[-1].split("ОТВЕТ:", 1)[0]
    q = {t[:6] for t in tokenize(question)}

    matches = list(_CHUNK_HDR.finditer(ctx))
    blocks: list[tuple[str, str]] = []
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(ctx)
        blocks.append((m.group(1), ctx[start:end].strip()))
    if not blocks:
        blocks = [("1", ctx)]

    best, best_n, best_score = "", "1", 0
    for n, body in blocks:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", body):
            sc = len(q & {t[:6] for t in tokenize(sent)})
            if sc > best_score:
                best, best_n, best_score = sent.strip(), n, sc
    return f"{best} [{best_n}]" if best else "NO_ANSWER"


def get_llm(s: Settings) -> LLMFn:
    """Возвращает вызываемый LLM с ретраями. Любая сбойная причина -> LLMUnavailable."""
    if s.provider == "fake":
        raw = _fake_llm
    elif s.provider == "openai":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=s.openai_llm_model, api_key=s.openai_api_key or None,
                           temperature=0, timeout=s.llm_timeout_s, max_retries=0)
        raw = lambda p: model.invoke(p).content  # noqa: E731
    else:
        import ollama

        client = ollama.Client(host=s.ollama_base_url, timeout=s.llm_timeout_s)
        raw = lambda p: client.chat(  # noqa: E731
            model=s.ollama_llm_model,
            messages=[{"role": "user", "content": p}],
            options={"temperature": 0},
        )["message"]["content"]

    def call(prompt: str) -> str:
        last: Exception | None = None
        for attempt in range(s.llm_retries + 1):
            try:
                return raw(prompt)
            except Exception as e:  # noqa: BLE001 — SDK-ошибки у провайдеров разные
                last = e
                if attempt < s.llm_retries:
                    time.sleep(0.5 * 2**attempt)  # экспоненциальный backoff
        raise LLMUnavailable(f"LLM ({s.provider}) недоступен: {type(last).__name__}: {last}") from last

    return call

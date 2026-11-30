"""Доменные ошибки. API мапит их в понятные HTTP-коды."""


class RagError(Exception):
    status_code = 500


class UnsupportedFileType(RagError):
    status_code = 415


class EmptyDocumentError(RagError):
    status_code = 422


class FileTooLarge(RagError):
    status_code = 413


class TooManyChunks(RagError):
    status_code = 413


class InvalidQuestion(RagError):
    status_code = 400


class LLMUnavailable(RagError):
    """LLM/embeddings API недоступен, ключ неверный или превышен rate limit."""

    status_code = 503

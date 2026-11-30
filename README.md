# RAG-ассистент по документам

Портфолио-проект на Python: Question-Answering по загруженным документам (PDF, DOCX, TXT, MD) с цитатами `[1], [2]`, защитой от галлюцинаций (fallback «не знаю»), идемпотентной индексацией, REST API на FastAPI, демо-интерфейсом на Streamlit и автоматической оценкой качества.

---

## Problem

Языковые модели общего назначения не знают внутренних регламентов, инструкций и локальных файлов, а при прямом вопросе склонны галлюцинировать. Нужен воспроизводимый RAG-сервис, который:
- индексирует документы разных форматов с сохранением метаданных (файл, номер страницы для PDF) и без дублей при повторной загрузке;
- отвечает строго по найденным фрагментам и возвращает проверяемые источники `[1], [2]`;
- честно отказывается отвечать («не знаю» + поле `reason`), если индекс пуст, релевантность ниже порога или факта нет в контексте;
- предсказуемо обрабатывает сбои (недоступный LLM/embeddings API, rate limit 429, битые/скан-PDF, превышение лимитов) через понятные HTTP-коды.

---

## Architecture

### Ingest (загрузка и индексация)
```text
POST /documents (file)
  -> проверка размера (413) и расширения (415)
  -> парсинг: PDF (постранично) / DOCX / TXT / MD (битый или скан-PDF -> 422)
  -> doc_id = SHA-256(bytes)[:16] (идемпотентность)
  -> RecursiveCharacterTextSplitter (chunk_size=800, overlap=120)
  -> проверка max_chunks_per_doc (413)
  -> Embeddings с retry/backoff (503 при сбое)
  -> ChromaDB (cosine): delete(doc_id) + add_documents
```

### Query (поиск и ответ)
```text
POST /chat (question)
  -> валидация пустого/длинного вопроса (400)
  -> индекс пуст? -> fallback(reason="empty_index"), LLM не вызывается
  -> similarity_search_with_score (top_k=4, score = 1 - cosine_distance)
  -> top-1 score < min_relevance (0.25)? -> fallback(reason="low_relevance(...)"), LLM не вызывается
  -> LLM с промптом и нумерованными фрагментами [1]..[k] (+ retry/backoff -> 503)
  -> ответ == NO_ANSWER? -> fallback(reason="llm_no_answer")
  -> ответ с [1],[2] + sources (файл, страница, score, текст чанка)
```

### Структура проекта
- `app/config.py` — конфигурация через `pydantic-settings` и `.env`.
- `app/errors.py` — доменные исключения и их HTTP-статусы.
- `app/ingest.py` — валидация, парсинг PDF/DOCX/TXT/MD, чанкинг.
- `app/providers.py` — единая фабрика провайдеров (`ollama`, `openai`, `fake`) + `RetryingEmbeddings` и ретраи LLM с экспоненциальным backoff.
- `app/rag.py` — ядро `RagService` (индексация, поиск, fallback, промпт).
- `app/api.py` — тонкий FastAPI-слой (`POST/GET/DELETE /documents`, `POST /chat`, `GET /health`).
- `ui/streamlit_app.py` — демо-чат с загрузкой/удалением файлов и раскрывающимися источниками.
- `eval/questions.json`, `eval/run_eval.py` — оценка качества и сохранение `eval/results.json`.
- `tests/test_failures.py` — 17 автотестов на сбои и граничные случаи.
- `NOTES.md` — краткая шпаргалка по архитектурным решениям (формат «Решение / Почему / Альтернатива / Цена»).

---

## Stack

- **Backend / API:** Python 3.11, FastAPI, Uvicorn, Pydantic v2 (`pydantic-settings`)
- **RAG & Vector Store:** `langchain-core`, `langchain-text-splitters`, `langchain-chroma`, ChromaDB (`cosine`)
- **LLM / Embeddings провайдеры:** Ollama (`langchain-ollama`, по умолчанию), OpenAI (`langchain-openai`), встроенный офлайн-режим `fake` (hashing bag-of-words + экстрактивная модель)
- **Парсинг документов:** `pypdf`, `python-docx`
- **UI:** Streamlit
- **Тесты и оценка:** `pytest`, `httpx` (`TestClient`), `eval/run_eval.py`

---

## Results

Реальные прогоны `python -m eval.run_eval` на наборе `eval/questions.json` (10 вопросов: 8 по документам из `sample_docs/`, 2 вне базы). Итоговый результат `PROVIDER=ollama` (`nomic-embed-text` + `llama3.2`) записан в [`eval/results.json`](eval/results.json):

| Метрика | `provider=ollama` (`llama3.2` + `nomic-embed-text`) | `provider=fake` (офлайн baseline) | Что измеряет |
|---|---:|---:|---|
| `hit_rate@k` (k=4) | **1.000** (8/8) | **1.000** (8/8) | Ожидаемый документ попал в top-4 ретривера |
| `answer_acc` | **1.000** (8/8) | **0.750** (6/8) | В ответе присутствуют ожидаемые ключевые слова |
| `faithfulness` | **0.875** (LLM-судья) | **1.000** (лексич.) | Доля утверждений ответа, подтверждённых контекстом |
| `fallback_ok` | **1.000** (2/2) | **1.000** (2/2) | Корректный отказ отвечать на вопросы вне документов |
| `pytest tests/test_failures.py` | **17 / 17 passed** | **17 / 17 passed** | Все сценарии сбоев и HTTP-маппинг |

### Что дал эксперимент с промптом на `llama3.2` (3B)
- **До калибровки промпта:** `answer_acc = 0.750` (6/8), `faithfulness = 0.167`. Маленькая 3B-модель перестраховывалась на жёсткой инструкции `«Если в контексте нет ответа — ответь ровно: NO_ANSWER»` и уходила в ложный `NO_ANSWER` на 2 вопросах, а LLM-судья получал короткий ответ (`"28 дней."`) без текста вопроса и считал его неподтверждённым (`NO`).
- **После калибровки промпта RAG и судьи:** `answer_acc = 1.000` (8/8), `faithfulness = 0.875` (передача `(КОНТЕКСТ, ВОПРОС, ОТВЕТ)` в судью и требование отвечать полным предложением с цитатой `[1]`).

### Честные ограничения метрик
- **Маленький датасет:** `eval/questions.json` содержит 10 вопросов по 2 коротким файлам — этого достаточно для регрессионного теста и сравнения промптов, но недостаточно для статистически значимой оценки в продакшене.
- **Самооценка 3B-моделью:** в режиме `PROVIDER=ollama` роль LLM-судьи для `faithfulness` выполняет та же локальная `llama3.2` (3B). Для более строгого аудита галлюцинаций судьёй лучше ставить более сильную внешнюю модель.
- **Офлайн-провайдер `fake`:** `HashEmbeddings` использует hashing bag-of-words и не понимает синонимы (`answer_acc = 0.75`), а `faithfulness` в `fake` считает только лексическое перекрытие ≥80%.

---

## Challenges

1. **Кириллица в пути к моделям Ollama на Windows:** C++-движок `llama_model_loader` внутри Ollama падал с HTTP `500` (`failed to load model from C:\Users\...\.ollama\models\blobs\...`), когда имя папки пользователя содержало кириллицу (`C:\Users\<Имя>`). При этом наш `RetryingEmbeddings` штатно перехватил ошибку, выполнил ретраи с backoff и вернул `503 LLMUnavailable`. Проблема решена переносом хранилища блобов в ASCII-путь `C:\Users\Public\ollama_models` через переменную окружения `OLLAMA_MODELS`.
2. **Калибровка `NO_ANSWER` и LLM-as-a-Judge на компактной 3B-модели:** устранение ложных отказов `llama3.2` и исправление промпта судьи подняли `answer_acc` с `0.75` до `1.00`, а `faithfulness` — с `0.167` до `0.875`.
3. **Совместимость `chromadb` на Windows:** в `chromadb 1.x` встроенный Rust-бэкенд (`chromadb_rust_bindings`) падал с `Windows fatal exception: access violation` при `_upsert`/`_add`, а `onnxruntime 1.32` конфликтовал с `numpy 1.26`. Решено фиксацией рабочей связки `chromadb==0.6.3`, `langchain-chroma==0.2.2`, `onnxruntime==1.19.2` в `requirements.txt` на Python 3.11.
4. **Ретраи и для LLM, и для Embeddings:** отключение внутренних ретраев SDK (`max_retries=0`) и единая обёртка `RetryingEmbeddings` + retry-цикл в `get_llm` дали предсказуемый экспоненциальный backoff и единый контракт `503 LLMUnavailable`.
5. **Защита от галлюцинаций без лишних вызовов LLM:** проверка пустого индекса выполняется до обращения к embeddings, а отсечка по `min_relevance` — до вызова LLM; дополнительно промпт требует `NO_ANSWER`, если тема похожа, но точного ответа в тексте нет.

---

## Failure modes

| Сбой | Что происходит | HTTP-код | Как обработано |
|---|---|---:|---|
| LLM / embeddings недоступны или `429` | Ретраи с экспоненциальным backoff (`0.5s, 1s, ...`), затем `LLMUnavailable` | `503` | Понятный JSON `{"error": "LLMUnavailable", "detail": ...}` |
| Пустой файл / битый PDF / скан-PDF без текста | Парсер не находит извлекаемый текст → `EmptyDocumentError` | `422` | Защита от пустых чанков и битых архивов/PDF |
| Неподдерживаемый формат (`.exe`, `.jpg`, ...) | Проверка расширения до парсинга → `UnsupportedFileType` | `415` | Список поддерживаемых расширений в ответе |
| Превышен размер файла / число чанков | Чтение `limit + 1` байт в API (`FileTooLarge`) или лимит чанков (`TooManyChunks`) | `413` | Fail-fast до загрузки в память и до вызова embeddings |
| Пустой или слишком длинный вопрос | Валидация в `RagService.ask` → `InvalidQuestion` | `400` | Отсекается до поиска и LLM |
| Пустой индекс / вопрос не по теме | `empty_index` или `low_relevance(score)` | `200` | `fallback: true`, `reason`, LLM **не вызывается** |
| Повторная загрузка того же файла | `doc_id = SHA-256(bytes)[:16]` | `200` | Старые чанки этого `doc_id` перезаписываются без дублей |

---

## Quickstart

```bash
# 1. Виртуальное окружение (рекомендуется Python 3.11 / 3.12)
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Конфигурация (секреты только в .env, файл в .gitignore)
cp .env.example .env
# Для быстрого офлайн-запуска без Ollama/OpenAI укажите PROVIDER=fake в .env

# 3. Запуск API
uvicorn app.api:app --reload

# 4. Запуск Streamlit UI (в другом терминале)
streamlit run ui/streamlit_app.py

# 5. Тесты и оценка качества
pytest -v
PROVIDER=fake python -m eval.run_eval
```

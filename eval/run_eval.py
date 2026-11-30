"""Оценка качества RAG.

Метрики:
  hit_rate@k   — доля вопросов, где ожидаемый документ попал в top-k результатов ретривера.
  answer_acc   — доля ответов, содержащих ожидаемые ключевые слова.
  faithfulness — доля предложений ответа, подкреплённых контекстом.
                 provider=fake/ollama/openai: если не fake — LLM-судья; иначе лексическое перекрытие.
  fallback_ok  — для вопросов вне документов: доля корректных отказов отвечать.

Запуск:  python -m eval.run_eval
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from app.config import get_settings
from app.providers import get_llm, tokenize
from app.rag import RagService

ROOT = Path(__file__).resolve().parent.parent

JUDGE = """Проверь, подтверждается ли ОТВЕТ на ВОПРОС фактами из приведённого КОНТЕКСТА.
Ответь одним словом: YES (если факты из ответа есть в контексте) или NO (если ответ выдуман и его нет в контексте).

КОНТЕКСТ:
{ctx}

ВОПРОС: {question}
ОТВЕТ: {claim}"""


def lexical_supported(claim: str, ctx: str) -> bool:
    c = {t[:6] for t in tokenize(claim)}
    return bool(c) and len(c & {t[:6] for t in tokenize(ctx)}) / len(c) >= 0.8


def faithfulness(question: str, answer: str, ctx: str, judge) -> float:
    claims = [c for c in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"\[\d+\]", "", answer)) if c.strip()]
    if not claims:
        return 0.0
    ok = 0
    for c in claims:
        if judge:
            verdict = judge(JUDGE.format(ctx=ctx, question=question, claim=c)).strip().upper()
            ok += verdict.startswith(("YES", "ДА"))
        else:
            ok += lexical_supported(c, ctx)
    return ok / len(claims)


def main() -> int:
    s = get_settings()
    tmp = tempfile.mkdtemp()  # изолированная БД: оценка не трогает рабочую
    s.chroma_dir = tmp
    svc = RagService(s)
    for f in sorted((ROOT / "sample_docs").iterdir()):
        svc.ingest(f.name, f.read_bytes())

    judge = get_llm(s) if s.provider != "fake" else None
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    hits = acc = fb_ok = n_in = n_out = 0
    faith: list[float] = []
    rows = []
    for item in questions:
        srcs = svc.retrieve(item["q"])
        ans = svc.ask(item["q"])
        if item["expect_source"]:
            n_in += 1
            hit = any(item["expect_source"] in x.source for x in srcs)
            correct = (not ans.fallback) and all(k.lower() in ans.answer.lower() for k in item["expect_keywords"])
            hits += hit
            acc += correct
            if not ans.fallback:
                faith.append(faithfulness(item["q"], ans.answer, "\n".join(x.text for x in ans.sources), judge))
            rows.append((item["q"], "hit" if hit else "MISS", "ok" if correct else "WRONG"))
        else:
            n_out += 1
            fb_ok += ans.fallback
            rows.append((item["q"], "n/a", "fallback ok" if ans.fallback else "HALLUCINATION"))

    for q, h, a in rows:
        print(f"{h:5} | {a:13} | {q}")
    result = {
        "provider": s.provider,
        "hit_rate@k": round(hits / n_in, 3),
        "answer_acc": round(acc / n_in, 3),
        "faithfulness": round(sum(faith) / len(faith), 3) if faith else None,
        "fallback_ok": round(fb_ok / n_out, 3) if n_out else None,
        "n": len(questions),
    }
    print("\n" + json.dumps(result, ensure_ascii=False, indent=2))
    (ROOT / "eval" / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

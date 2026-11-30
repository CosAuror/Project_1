"""Streamlit-демо. Говорит с FastAPI по HTTP (UI не знает про RAG-внутренности)."""
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="RAG Assistant", page_icon="📄")
st.title("📄 RAG-ассистент по документам")


def show_error(r: requests.Response):
    try:
        d = r.json()
        st.error(f"{r.status_code} {d.get('error')}: {d.get('detail')}")
    except Exception:
        st.error(f"{r.status_code}: {r.text[:300]}")


with st.sidebar:
    st.header("Документы")
    up = st.file_uploader("PDF / DOCX / TXT / MD", type=["pdf", "docx", "txt", "md"])
    if up and st.button("Индексировать"):
        try:
            r = requests.post(f"{API}/documents", files={"file": (up.name, up.getvalue())}, timeout=300)
            st.success(f"Готово: {r.json()['chunks']} чанков") if r.ok else show_error(r)
        except requests.RequestException as e:
            st.error(f"API недоступен: {e}")
    try:
        for d in requests.get(f"{API}/documents", timeout=5).json():
            col1, col2 = st.columns([4, 1])
            col1.caption(f"• {d['filename']} — {d['chunks']} чанков")
            if col2.button("✕", key=f"del_{d['doc_id']}", help="Удалить документ"):
                dr = requests.delete(f"{API}/documents/{d['doc_id']}", timeout=10)
                st.rerun() if dr.ok else show_error(dr)
    except Exception:
        st.warning("API не отвечает. Запусти: uvicorn app.api:app")

if "history" not in st.session_state:
    st.session_state.history = []
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("fallback") and m.get("reason"):
            st.caption(f"fallback: {m['reason']}")
        for s in m.get("sources", []):
            with st.expander(f"[{s['n']}] {s['source']}" + (f", стр. {s['page']}" if s["page"] else "") + f" · {s['score']}"):
                st.write(s["text"])

if q := st.chat_input("Задай вопрос по документам"):
    st.session_state.history.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            r = requests.post(f"{API}/chat", json={"question": q}, timeout=120)
            if r.ok:
                d = r.json()
                st.markdown(d["answer"])
                if d["fallback"]:
                    st.caption(f"fallback: {d['reason']}")
                for s in d["sources"]:
                    with st.expander(f"[{s['n']}] {s['source']}" + (f", стр. {s['page']}" if s["page"] else "") + f" · {s['score']}"):
                        st.write(s["text"])
                st.session_state.history.append({
                    "role": "assistant",
                    "content": d["answer"],
                    "sources": d["sources"],
                    "fallback": d["fallback"],
                    "reason": d["reason"],
                })
            else:
                show_error(r)
        except requests.RequestException as e:
            st.error(f"API недоступен: {e}")

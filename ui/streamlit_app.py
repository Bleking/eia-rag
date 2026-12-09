"""Streamlit UI: FastAPI 서버(/ask, /retrieve)를 호출한다.

    python main.py serve                       # 터미널 1
    streamlit run ui/streamlit_app.py          # 터미널 2

API 주소는 환경 변수 RAG_API_URL (기본 http://127.0.0.1:8000).
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="고용보험법 RAG", page_icon="⚖️", layout="wide")
st.title("고용보험법 질의응답")

with st.sidebar:
    st.caption(f"API: {API_URL}")
    try:
        health = requests.get(f"{API_URL}/health", timeout=30).json()
        st.success(f"청크 {health['chunks']}개 · {health['retrieval_mode']} · {health['llm']}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"API 연결 실패: {exc}")
    mode = st.radio("동작", ["질의응답 (ask)", "검색만 (retrieve)"])
    chapter = st.text_input("장 필터 (선택)", placeholder="예: 제4장 실업급여")

query = st.text_area("질문", placeholder="예: 구직급여를 받으려면 어떤 요건을 갖춰야 하나요?")
if st.button("실행", type="primary") and query.strip():
    payload = {"query": query.strip(), "filter": {"chapter": chapter.strip()} if chapter.strip() else None}
    endpoint = "/ask" if mode.startswith("질의") else "/retrieve"
    with st.spinner("처리 중..."):
        try:
            resp = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=180)
        except requests.RequestException as exc:
            st.error(f"요청 실패: {exc}")
            st.stop()
    if resp.status_code != 200:
        st.error(resp.json().get("detail", resp.text))
        st.stop()
    data = resp.json()
    if endpoint == "/ask":
        (st.warning if data["insufficient"] else st.markdown)(data["answer"])
        items = data["sources"]
    else:
        if data["insufficient"]:
            st.warning(f"근거 부족 판정: {data['reason']}")
        items = data["results"]
    st.subheader("출처")
    for s in items:
        scores = ", ".join(f"{k} {v:.3f}" for k, v in s["scores"].items())
        flag = "" if s.get("cited", True) else " (답변에 인용되지 않음)"
        with st.expander(f"[{s['index']}] {s['label']}{flag}"):
            st.caption(f"{s['chunk_id']} · {scores}")
            st.text(s.get("text", ""))

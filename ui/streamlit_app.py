"""Streamlit UI: FastAPI 서버(/ask)를 호출한다.

    python main.py serve                       # 터미널 1
    streamlit run ui/streamlit_app.py          # 터미널 2

API 주소는 환경 변수 RAG_API_URL (기본 http://127.0.0.1:8000).

화면 구성
- 상단: 제목과 서비스 안내
- 왼쪽: 질문 입력칸, 질문 예시 3개(누르면 입력칸에 채워짐), 질문하기 버튼 (버튼을 눌러야만 질문이 전송됨)
- 오른쪽: 답변, 답변에 참조한 조항 (리랭커 관련도 순)
"""
import os
from uuid import UUID

import requests
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

EXAMPLES = [
    "구직급여를 받으려면 어떤 요건이 필요한가요?",
    "전 직장에서 4개월, 마지막 직장에서 5개월 일했는데, 두 직장의 근무기간을 합쳐서 구직급여 요건을 판단하나요?",
    "구직급여는 퇴사 후 언제까지 받을 수 있나요?",
]

st.set_page_config(page_title="고용보험법 질의응답", page_icon="⚖️", layout="wide")

st.title("고용보험법 질의응답")
st.markdown(
    "**고용보험법**(법률 제21699호) 조문을 근거로 질문에 답합니다. "
    "현재는 **제4장 실업급여**(구직급여 수급 요건, 실업 인정, 급여일액·수급기간, 부정수급 제한, 상병급여, 취업촉진 수당 등)를 "
    "중심으로 검증했습니다.  \n"
    "답변의 [1], [2] 번호는 오른쪽 '참조한 조항'의 번호와 같습니다. "
    "문서에서 근거를 찾지 못하면 근거가 부족하다고 답합니다. 답변은 법령 원문에 근거한 참고 정보이며 법률 자문이 아닙니다."
)
st.divider()

if "question" not in st.session_state:
    st.session_state.question = ""
if "result" not in st.session_state:
    st.session_state.result = None


def fill_example(text: str) -> None:
    st.session_state.question = text


def start_new_conversation() -> None:
    """URL의 conversation_id를 지워 다음 질문부터 새 대화로 시작한다. 입력칸과 이전 답변도 비운다."""
    if "conversation_id" in st.query_params:
        del st.query_params["conversation_id"]
    st.session_state.question = ""
    st.session_state.result = None

def ask(question: str) -> dict:
    payload = {"query": question}
    conversation_id = st.query_params.get("conversation_id")
    if conversation_id:
        try:
            payload["conversation_id"] = str(UUID(conversation_id))
        except ValueError:
            pass
    try:
        resp = requests.post(f"{API_URL}/ask", json=payload, timeout=180)
    except requests.RequestException as exc:
        return {"error": f"API 서버에 연결하지 못했습니다 ({API_URL}). `python main.py serve`가 실행 중인지 확인하세요.\n\n{exc}"}
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return {"error": f"요청 실패 ({resp.status_code}): {detail}"}
    result = resp.json()
    if result.get("conversation_id"):
        st.query_params["conversation_id"] = result["conversation_id"]
    return result


left, right = st.columns([2, 3], gap="large")

with left:  # 왼쪽: 질문
    head, new_btn = st.columns([3, 1], vertical_alignment="bottom")
    head.subheader("질문")
    new_btn.button("새 대화", key="new_conversation", on_click=start_new_conversation, use_container_width=True,
                   help="이전 대화와 이어지지 않는 새 대화를 시작합니다.")
    st.text_area("질문 입력", key="question", height=140, label_visibility="collapsed",
                 placeholder="고용보험법에 관해 궁금한 점을 입력하세요.")

    st.caption("질문 예시 (누르면 입력칸에 채워집니다)")
    for i, ex in enumerate(EXAMPLES):
        st.button(ex, key=f"example_{i}", on_click=fill_example, args=(ex,), use_container_width=True)

    submitted = st.button("질문하기", type="primary", use_container_width=True)
    if submitted:
        q = st.session_state.question.strip()
        if not q:
            st.warning("질문을 입력하세요.")
        else:
            with st.spinner("관련 조항을 찾고 답변을 만드는 중입니다…"):
                st.session_state.result = {"question": q, **ask(q)}

with right:  # 오른쪽: 답변·조항
    result = st.session_state.result

    st.subheader("답변")
    if result is None:
        st.info("왼쪽에서 질문을 입력하고 **질문하기**를 누르면 답변이 여기에 표시됩니다.")
    elif "error" in result:
        st.error(result["error"])
    else:
        st.caption(f"질문: {result['question']}")
        if result["insufficient"]:
            st.warning(result["answer"])
        else:
            with st.container(border=True):
                st.markdown(result["answer"])

    st.subheader("참조한 조항 (관련도 순)")
    sources = (result or {}).get("sources") or []
    if result is None or "error" in result:
        st.caption("답변을 만들 때 참조한 조항이 리랭커 관련도 순으로 표시됩니다.")
    elif not sources:
        st.caption("관련도가 기준에 못 미쳐 참조한 조항이 없습니다.")
    else:
        ranked = sorted(sources, key=lambda s: s.get("scores", {}).get("rerank_score", 0.0), reverse=True)
        for s in ranked:
            score = s.get("scores", {}).get("rerank_score")
            where = " > ".join(x for x in (s.get("chapter"), s.get("section")) if x)
            pages = s.get("page")
            if pages and s.get("page_end") and s["page_end"] != pages:
                pages = f"{pages}-{s['page_end']}"
            tags = []
            if s.get("cited"):
                tags.append("답변에 인용됨")
            if s.get("ref_from"):
                tags.append(f"참조 조문: {s['ref_from']}에서 참조")
            title = f"[{s['index']}] {s.get('article') or s['label']}"
            if score is not None:
                title += f" · 관련도 {score:.3f}"
            if tags:
                title += " · " + " · ".join(tags)
            with st.expander(title, expanded=False):
                st.caption(" · ".join(str(x) for x in (where, f"p.{pages}" if pages else "", s.get("source")) if x))
                if score is not None:
                    st.progress(min(max(score, 0.0), 1.0))
                st.text(s.get("text", ""))

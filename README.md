# 고용보험법(Employment Insurance Act) RAG
1차 검증 범위: 실업급여(제4장)

[고용보험법](https://www.law.go.kr/LSW/lsInfoP.do?lsId=001761#AJAX)

고용보험법 PDF를 근거로 질문에 답하고 조문 출처를 `[1]`, `[2]`처럼 표시하는 문서 기반 질의응답 RAG입니다.

## 구성

| 단계 | 선택 | 비고 |
|---|---|---|
| Document Loader | `PyPDFLoader(mode="page", extraction_mode="layout")` | `.txt`, `.md`도 로드 (Markdown은 제목 구조 보존) |
| Chunking | 조 하나 = 청크 하나(`law_article_full`, 조문을 자르지 않음). 조문이 없는 문서는 800자/겹침 120자(**문자 수**) 재귀 분할 | 아래 "청킹" 참고 |
| Embedding | `BAAI/bge-m3` (sentence-transformers, 1024차원, 최대 8192토큰) | 접두어 없음. 이전 기본값 `nlpai-lab/KoE5`는 `config.yaml`에서 모델·접두어를 바꿔 다시 쓸 수 있음 |
| Vector DB | ChromaDB (로컬 영속, cosine) | `data/index/chroma` |
| Retriever | **hybrid** = 벡터 검색 + `langchain_teddynote.retrievers.KiwiBM25Retriever`, RRF 결합 | `vector`, `bm25`로 바꿀 수 있음 |
| Reranker | `BAAI/bge-reranker-v2-m3` (CrossEncoder) | 후보 12개 → 상위 4개 |
| LLM | `llm.provider`로 선택. 현재 **OpenAI `gpt-5.4-mini`**(`ChatOpenAI`) / 원래 지정: Upstage **Solar Mini 4.5** `solar-mini-4-5`(`ChatUpstage`) | 제공자 변경은 재색인 불필요 |
| 실행 | CLI(`main.py`) + FastAPI(`src/api/routes.py`) + Streamlit(`ui/streamlit_app.py`) | |

모든 값은 `config.yaml`에서 바꿉니다.

### 기본값과 변경 사항
- **청킹**: 법령 질문에는 해당 조문 전체가 빠짐없이 전달되어야 하므로 기본값은 `strategy: law_article_full`입니다.
  - 조문 하나를 길이와 상관없이 청크 하나로 만듭니다. 가장 긴 조문(제77조의8)도 약 1,350토큰이라 BGE-M3(8192토큰)와 리랭커(`max_length: 2048`)가 자르지 않고 처리합니다.
  - "제N조(제목)" 줄마다 끊고, 장·절 제목(`제4장 실업급여 > 제2절 구직급여`)을 청크 머리와 메타데이터(`chapter`, `section`, `article`)에 붙입니다.
  - `strategy: law_article`을 쓰면 800자가 넘는 조문만 항(①②…)과 줄바꿈을 우선해 재귀 분할합니다. 겹침은 120자이고, 뒷조각에는 `제N조(…) (계속)`을 붙입니다.
  - 페이지를 이어 붙인 뒤 나누므로, 페이지 경계를 넘는 조문도 한 청크가 됩니다. 이 경우 `page`와 `page_end`를 모두 기록합니다.
  - 조문이 2개 미만인 문서(일반 텍스트, Markdown)는 제목 → 문단 → 줄바꿈 → 문장 순의 재귀 분할을 씁니다.
- **검색**: Retriever로 KiwiBM25와 벡터 DB(BGE-M3)가 함께 지정되어 기본값을 `hybrid`로 정했습니다. 법령 질의는 "구직급여일액", "소정급여일수"처럼 용어가 정확히 일치하는 경우가 많아 BM25가 도움이 됩니다. KiwiBM25 인덱스는 Chroma 컬렉션의 청크로 메모리에 만듭니다.
- **근거 부족 판정**: 재정렬 최고 점수가 `reranker.min_score`(기본 0.05)보다 낮으면 LLM을 호출하지 않고 "확인 가능한 근거가 부족합니다"라고 답합니다. LLM도 프롬프트 규칙에 따라 같은 문장으로 답할 수 있습니다.
- **머리말·꼬리말 제거**: law.go.kr PDF의 `법제처 N 국가법령정보센터` 줄을 지웁니다(`documents.strip_line_patterns`).

### LLM 제공자 바꾸기
`config.yaml`의 `llm` 항목만 바꿉니다.
- OpenAI: `provider: openai`, `model: gpt-5.4-mini`, `temperature: null` (GPT-5 계열은 temperature를 보내지 않음), `reasoning_effort: low`
- Upstage: `provider: upstage`, `model: solar-mini-4-5`, `temperature: 0.1`, `reasoning_effort: null`

## 설치

Python 3.12 기준입니다. GPU(CUDA)가 있으면 임베딩과 리랭커가 fp16으로 실행되고, 없으면 CPU를 씁니다.

```powershell
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
# (선택) CUDA용 torch를 먼저 설치. CPU만 쓸 때는 생략
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

처음 실행할 때 Hugging Face에서 BGE-M3(약 2.3GB)와 bge-reranker-v2-m3(약 2.2GB)를 내려받습니다.

## 환경 변수

`.env.example`을 `.env`로 복사하고 값을 채웁니다. `.env`는 git에 올라가지 않습니다.

| 이름 | 용도 |
|---|---|
| `OPENAI_API_KEY` | `llm.provider: openai`일 때 (`ask`에서만 필요. `ingest`와 `retrieve`는 키 없이 동작) |
| `UPSTAGE_API_KEY` | `llm.provider: upstage`일 때 (Solar Mini 4.5) |
| `RAG_CONFIG` | (선택) 다른 설정 파일 경로 |
| `RAG_API_URL` | (선택) Streamlit이 호출할 API 주소, 기본 `http://127.0.0.1:8000` |

**외부로 전송되는 데이터**: `ask`를 실행하면 질문과, 검색된 최종 청크 4개의 본문·출처 표기(파일명, 장·절·조, 쪽)가 설정한 LLM 제공자(OpenAI 또는 Upstage) API로 전송됩니다. 임베딩과 재정렬은 로컬에서 실행되어 외부로 보내지 않습니다(모델 파일 다운로드만 Hugging Face에서 받습니다).

## 문서 배치

1. [국가법령정보센터 고용보험법](https://www.law.go.kr/LSW/lsInfoP.do?lsId=001761) 화면에서 "저장 → PDF"로 내려받습니다.
2. 내려받은 파일을 `data/raw/`에 둡니다(예: `data/raw/고용보험법.pdf`). 이 폴더의 파일은 git에 올라가지 않습니다.
   - 텍스트를 추출할 수 없는 스캔 PDF는 색인에서 제외하고, `ingest` 결과의 `skipped_files`에 파일명과 사유를 표시합니다.

## 실행

```powershell
python main.py ingest                                    # 로드 → 청킹 → 임베딩 → Chroma 저장
python main.py retrieve "구직급여의 수급 요건은?"           # 검색·재정렬만 (LLM 호출 없음)
python main.py ask "구직급여의 수급 요건은?"                # 답변 + 출처 [1], [2]
python main.py ask "구직급여일액 상한액은?" --filter '{"chapter": "제4장 실업급여"}'   # 장 필터
python main.py --json retrieve "소정급여일수"             # JSON 출력
```

API와 UI:

```powershell
python main.py serve                     # FastAPI: http://127.0.0.1:8000/docs  (POST /ask, /retrieve, GET /health)
streamlit run ui/streamlit_app.py        # 다른 터미널에서 실행
```

## 재색인 규칙

- `ingest`를 다시 실행해도 중복이 생기지 않습니다. 청크 ID는 `파일명::조문키::본문해시`이므로, 바뀌지 않은 청크는 건너뛰고 바뀐 조문만 새로 임베딩합니다. 바뀐 조문의 이전 청크와 폴더에서 지워진 파일의 청크는 삭제합니다.
- **임베딩 모델·접두어·정규화, 청킹 전략·크기·겹침**을 바꾸면 인덱스 지문이 바뀌어 다른 컬렉션(`eia_law_<해시>`)을 씁니다. 이때 `python main.py ingest`로 **재색인해야** 합니다. 재색인 전에 `retrieve`를 실행하면 색인하라는 안내가 나옵니다. 이전 컬렉션은 자동으로 지우지 않습니다.
  ```powershell
  python main.py index list                 # 컬렉션 목록, 현재 설정과 맞는 컬렉션 표시(active)
  python main.py index drop eia_law_xxxxxxxx
  ```
- **재색인이 필요 없는 변경**: LLM 모델(`llm.model`, 예: `solar-pro2`), 리랭커, `retrieval.mode`, `candidate_k`, `final_k`, `min_score`.

## 프로젝트 구조

| 경로 | 책임 |
|---|---|
| `src/ingestion/loader.py` | PDF/텍스트/Markdown 로드, 스캔 PDF 판별, 출처 메타데이터 |
| `src/chunking/chunker.py` | 조문 경계 분할·재귀 분할, 고정 청크 ID |
| `src/embeddings/embedder.py` | 문서/질의 임베딩(모델별 접두어 설정 지원) |
| `src/vectordb/vector_store.py` | Chroma 저장·동기화(upsert + 이전 청크 삭제)·벡터 검색, 인덱스 지문 |
| `src/retrieval/retriever.py` | vector / KiwiBM25 / hybrid(RRF), 메타데이터 필터 |
| `src/retrieval/reranker.py` | bge-reranker-v2-m3 재정렬 |
| `src/prompts/prompt_templates.py` | 답변 규칙, 문맥·출처 표기, 근거 부족 문구 |
| `src/llm/llm_client.py` | Upstage(ChatUpstage) 연결 |
| `src/pipeline.py` | ingest / retrieve / ask 조립 |
| `src/api/routes.py` | FastAPI |
| `ui/streamlit_app.py` | Streamlit UI (API 호출) |
| `main.py` | CLI |
| `tests/` | 가상 문서(`tests/fixtures/`)와 별도 테스트 인덱스로 검증 |

공통 형식: 모듈 사이에서는 LangChain `Document`를 주고받습니다. 메타데이터는 `source`(파일명), `chunk_id`, `page`/`page_end`, `chapter`, `section`, `article`, `file_hash`, `doc_type`입니다.

## 테스트

```powershell
python tests/fixtures/make_fixtures.py         # 가상 문서 생성 (테스트 실행 시 없으면 자동 생성)
pytest                                         # 대역(해시 임베딩·가짜 LLM)으로 흐름 검증
pytest --run-models                            # 실제 BGE-M3 + bge-reranker로 검색·근거부족 판정 검증
python main.py --config tests/config.test.yaml ingest     # 실제 진입점으로 가상 문서 색인 (tests/.index)
python main.py --config tests/config.test.yaml retrieve "구직급여 수급 요건"
```

`tests/fixtures/docs/`의 문서는 테스트를 위해 지어낸 **가상 법령**이며, 실제 고용보험법과 내용이 다릅니다.

## 기술적 챌린지

### 1. 조문이 잘려 일부만 LLM에 전달되는 문제

**문제**

고용보험법 문서의 조항 단위로 청크를 만들려 하였는데, 부분적으로 잘려서 전체적인 문맥을 LLM으로 보내지 못하였다.

- 예: "구직급여를 받으려면 어떤 요건이 필요한가요?"에서 제40조(구직급여의 수급 요건)가 800자 기준으로 3조각으로 나뉘었다. 가운데 조각이 검색 후보 12개에 들지 못해 LLM은 제6호 내용을 받지 못했고, "제6호의 내용은 확인할 수 없다"는 답변이 나왔다.
- 이 프로젝트의 목표는 법률 질문에 해당 조문을 **빠짐없이** 보여 주는 것이므로, 조문 일부 누락은 핵심 실패로 보았다.

**원인**

| 단계 | 원인 |
|---|---|
| 청킹 | 800자가 넘는 조문을 항 중간에서 나누어, 뒷조각에는 "다음 각 호의 요건"과 같은 앞 문맥이 없다. 조각마다 따로 검색되므로 일부 조각만 후보에 남는다. |
| 임베딩 | KoE5는 최대 512토큰까지만 받는다. 조문 149개 중 19개가 512토큰을 넘고, 가장 긴 제77조의8은 약 1,350토큰이다. 그래서 조문 단위로 청크를 만들면 뒷부분이 임베딩에 반영되지 않는다. 800자 분할은 이 한도 때문에 필요했다. |
| 리랭커 | `max_length: 512`라 긴 청크의 뒷부분을 보지 않고 점수를 매긴다. |
| 답변 생성 | 조문 전체를 받은 뒤에도 LLM이 제5·6호, 기준기간(②항) 같은 세부 내용을 "해당할 것" 정도로 줄여 썼다. |

**해결**

1. **청킹**: 조 하나를 길이와 상관없이 청크 하나로 만드는 `strategy: law_article_full`을 추가하고 기본값으로 삼았다. 청크 수는 184개에서 150개로 줄었다.
2. **임베딩**: 긴 조문도 한 번에 임베딩하도록 KoE5(512토큰)를 BGE-M3(8192토큰, 1024차원)로 바꿨다. 코드는 바꾸지 않았고 `config.yaml`만 수정했다. BGE-M3는 접두어를 쓰지 않으므로 `query_prefix`와 `passage_prefix`를 비웠다.
3. **리랭커**: `max_length`를 512에서 2048로 늘렸다. 4GB GPU에 맞춰 `batch_size`를 4로 줄였다.
4. **프롬프트**: 시스템 프롬프트에 규칙 세 개를 추가했다.
   - 요건·절차·금액을 묻는 질문에는 항·호를 빠짐없이 번호를 붙여 적는다.
   - "다만", "제N호에 해당하는 경우" 같은 단서는 무엇에 해당하는지만 말하지 말고 내용을 적는다.
   - "원하시면 …" 같은 후속 제안을 붙이지 않는다.

> 임베딩 모델만 바꾸고 800자 분할을 유지했을 때는 제40조가 여전히 조각으로 나뉘어 한 조각이 빠졌다. 조문을 자르지 않게 한 것은 **청킹 변경**이고, **임베딩 모델 교체**는 조 단위 청크를 끝까지 임베딩할 수 있게 한 전제 조건이다.

**결과**

제4장 실업급여에 관한 질문 20개(`eval/questions.yaml`)로 검색 단계만 비교했다(LLM 호출 없음).

| 지표 | 이전 (KoE5 + 800자 분할 + 리랭커 512) | 현재 (BGE-M3 + 조 단위 + 리랭커 2048) |
|---|---|---|
| 정답 조문이 후보 12개 안에 듦 | 1.00 | 1.00 |
| 정답 조문이 최종 4개 안에 듦 (hit@4) | 0.95 | **1.00** |
| 정답 조문 **전체**가 LLM에 전달됨 (full@4) | 0.80 | **1.00** |
| MRR | 0.90 | **0.94** |
| 질문당 검색 시간 | 1.43초 | 1.30초 |

- 제40조 질문에서는 조문 전체가 청크 하나로 1위에 올랐다. 같은 질문을 3번 실행했을 때 3번 모두 ①항 제1~6호(제5호 가·나목 포함)와 ②항 기준기간이 빠짐없이 답변에 들어갔다.
- 질문 세트는 개발자가 직접 만든 20개라 규모가 작다. 결과는 참고용이며 통계적으로 강한 근거는 아니다.
- 한계:
  - 조문 전체를 넣으므로 LLM 입력 토큰이 늘어난다.
  - 긴 조문은 벡터 하나에 여러 내용이 섞여, 세부 항목만 묻는 질문에서 벡터 순위가 밀릴 수 있다. 지금은 BM25와 리랭커가 이를 보완한다.

**재현**

```powershell
python main.py --config config.koe5.yaml ingest     # 이전 구성 인덱스 (이미 있으면 변경분만 반영)
python main.py ingest                               # 현재 구성 인덱스
python scripts/eval_retrieval.py --configs config.koe5.yaml config.yaml   # 결과는 logs/eval/에 JSON으로 저장
```

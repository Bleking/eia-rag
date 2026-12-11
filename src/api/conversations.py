"""대화 내역을 SQLite에 저장하기"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import tiktoken


# 같은 대화의 최근 턴을 토큰 예산 안에서 시간순으로 반환한다.
def load_history(path: Path, conversation_id: str, token_budget: int) -> str:
    if not path.exists() or token_budget <= 0:
        return ""

    encoder = tiktoken.get_encoding("o200k_base")
    turns = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'conversation_turns'"
        ).fetchone():
            return ""
        rows = db.execute(
            "SELECT question, answer FROM conversation_turns WHERE conversation_id = ? ORDER BY id DESC",
            (conversation_id,),
        )
        for question, answer in rows:
            turn = json.dumps({"question": question, "answer": answer}, ensure_ascii=False)
            token_budget -= len(encoder.encode_ordinary(turn + "\n"))
            if token_budget < 0:
                break
            turns.append(turn)
    
    return "\n".join(reversed(turns))

# 대화 내역(질문, 답변, 조항) 저장
def save_turn(path: Path, conversation_id: str, question: str, answer: str, context: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversation_turns (
                id INTEGER PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                context TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS conversation_turns_by_conversation
            ON conversation_turns (conversation_id, id)
        """)
        cursor = db.execute(
            "INSERT INTO conversation_turns (conversation_id, question, answer, context) VALUES (?, ?, ?, ?)",
            (conversation_id, question, answer, json.dumps(context, ensure_ascii=False)),
        )
        return cursor.lastrowid

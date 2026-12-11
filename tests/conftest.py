from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIXTURES = ROOT / "tests" / "fixtures" / "docs"
TEST_CONFIG = ROOT / "tests" / "config.test.yaml"


def pytest_addoption(parser):
    parser.addoption("--run-models", action="store_true", help="실제 임베딩·bge-reranker 모델을 내려받아 사용하는 테스트 실행")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-models"):
        return
    skip = pytest.mark.skip(reason="--run-models 옵션이 필요합니다 (실제 임베딩/리랭커 모델 사용)")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def fixture_docs():
    if not (FIXTURES / "virtual_law.pdf").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "fixtures" / "make_fixtures.py")], check=True)
    return FIXTURES


@pytest.fixture
def tmp_cfg(tmp_path):
    """가상 문서를 임시 폴더로 복사하고 임시 인덱스를 쓰는 설정."""
    from src.utils.config import load_config

    docs = tmp_path / "docs"
    shutil.copytree(FIXTURES, docs)
    return load_config(TEST_CONFIG, overrides={
        "documents": {"path": str(docs)},
        "vectordb": {"persist_directory": str(tmp_path / "index")},
        "conversations": {"path": str(tmp_path / "conversations.sqlite3")},
        "logging": {"file": None},
    })

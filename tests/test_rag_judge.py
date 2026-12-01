import json

import httpx
import pytest

from app.rag.cloud.client import OpenRouterClient
from app.rag.cloud.judge import OpenRouterJudge, RESPONSE_SCHEMA
from app.rag.config import JudgeConfig
from app.rag.models import Chunk, RAGError


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-only")


def chunk(identifier, text):
    return Chunk(identifier, "doc:a", text, {"pdf_page": 1})


def client(result):
    def handle(request):
        payload = json.loads(request.content)
        assert payload["response_format"]["json_schema"]["schema"] == RESPONSE_SCHEMA
        return httpx.Response(200, json={"model": payload["model"], "choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps(result)}}]})
    return OpenRouterClient(transport=httpx.MockTransport(handle))


def test_judge_returns_exact_pool_relevance_and_quotes():
    candidates = [chunk("chunk:a", "Nghiên cứu ghi nhận 12 ca."),
                  chunk("chunk:b", "Nội dung không liên quan.")]
    result = {"judgments": [
        {"chunk_id": "chunk:a", "relevant": True, "quote": "ghi nhận 12 ca"},
        {"chunk_id": "chunk:b", "relevant": False, "quote": ""},
    ]}
    output = OpenRouterJudge(JudgeConfig(enabled=True), client(result)).label(
        {"question_id": "q01", "query": "Có bao nhiêu ca?"}, candidates, authorize=lambda: None)
    assert output == {"chunk:a": {"relevant": True, "quote": "ghi nhận 12 ca"},
                      "chunk:b": {"relevant": False, "quote": ""}}


@pytest.mark.parametrize("judgments", [
    [{"chunk_id": "forged", "relevant": True, "quote": "bịa"}],
    [{"chunk_id": "chunk:a", "relevant": True, "quote": "bịa đặt"}],
    [{"chunk_id": "chunk:a", "relevant": "yes", "quote": "exact"}],
    [{"chunk_id": "chunk:a", "relevant": False, "quote": "unneeded"}],
    [],
])
def test_judge_rejects_forged_malformed_or_incomplete_judgments(judgments):
    with pytest.raises(RAGError, match="invalid_judge_response"):
        OpenRouterJudge(JudgeConfig(enabled=True), client({"judgments": judgments})).label(
            {"question_id": "q01", "query": "question"},
            [chunk("chunk:a", "exact evidence")], authorize=lambda: None)


def test_judge_rejects_duplicate_candidates_without_sending_request():
    with pytest.raises(RAGError, match="invalid_judge_candidates"):
        OpenRouterJudge(JudgeConfig(enabled=True), client({"judgments": []})).label(
            {"query": "question"}, [chunk("chunk:a", "one"), chunk("chunk:a", "two")],
            authorize=lambda: None)


def test_judge_rechecks_authorization_after_response():
    checks = []
    result = {"judgments": [{"chunk_id": "chunk:a", "relevant": True, "quote": "evidence"}]}
    OpenRouterJudge(JudgeConfig(enabled=True), client(result)).label(
        {"query": "question"}, [chunk("chunk:a", "exact evidence")],
        authorize=lambda: checks.append(True))
    assert len(checks) == 2

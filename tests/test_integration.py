"""Real services with the keys from .env. Never run on GitHub: there are no keys there.

python -m pytest -m integration -rs            all (one tiny paid call per model)
python -m pytest -m "integration and not paid" -rs    only the free ones
A test without its key is skipped, not passed.
"""

import pytest

from src import config
from src.providers.base import InvokeOptions, Provider
from src.providers.deepseek import DeepSeekProvider
from src.providers.qwen import QwenProvider
from src.tools.search_knowledge_base import search_knowledge_base, search_knowledge_base_reranked

pytestmark = pytest.mark.integration

QUESTION = "VPN-403 error"
EXPECTED_DOC = "KB-VPN-002"


@pytest.fixture
def pinecone_key():
    if not config.get_secrets().pinecone_api_key.get_secret_value():
        pytest.skip("PINECONE_API_KEY is empty")


def test_real_dense_search(pinecone_key):
    """Embedding + Pinecone, in the namespace for tests. Free."""
    result = search_knowledge_base(QUESTION, namespace="test")
    assert EXPECTED_DOC in [hit.doc_id for hit in result.hits]


def test_real_app_search(pinecone_key):
    """The search of the app: hybrid + rerank. Reads only; 1 of 500 free rerank requests."""
    result = search_knowledge_base_reranked(QUESTION)
    assert result.hits[0].doc_id == EXPECTED_DOC
    if result.rerank_error:
        pytest.skip(f"hybrid search works, but rerank did not answer: {result.rerank_error}")


@pytest.fixture(params=["deepseek", "qwen"])
def provider(request) -> Provider:
    secrets = config.get_secrets()
    if request.param == "deepseek":
        if not secrets.deepseek_api_key.get_secret_value():
            pytest.skip("DEEPSEEK_API_KEY is empty")
        return DeepSeekProvider()
    if not secrets.qwen_base_url:
        pytest.skip("QWEN_BASE_URL is empty: no server is rented")
    return QwenProvider()


def test_real_model_is_reachable(provider):
    health = provider.health()
    assert health.ok, health.problem


@pytest.mark.paid
def test_real_model_answers(provider):
    messages = [{"role": "user", "content": "Reply with the single word: ready"}]
    result = provider.invoke(messages, InvokeOptions(max_tokens=10))
    assert "ready" in result.text.lower()
    assert result.usage.prompt_tokens > 0

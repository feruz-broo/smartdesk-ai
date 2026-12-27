"""Real services with the keys from .env. Never run on GitHub: there are no keys there.

python -m pytest -m integration -rs            all (one tiny paid call per model)
python -m pytest -m "integration and not paid" -rs    only the free ones
A test without its key is skipped, not passed.
"""

import asyncio

import pytest

from src import config
from src.chat import ChatService, new_id
from src.graph.build import build_graph, open_checkpointer
from src.providers.base import InvokeOptions, Provider
from src.providers.deepseek import DeepSeekProvider
from src.providers.qwen import QwenProvider
from src.tools.search_knowledge_base import search_knowledge_base, search_knowledge_base_reranked
from src.tracing import Tracing, open_client
from tests.graph_fakes import CID, World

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


def test_real_langsmith_gets_a_clean_trace(tmp_path):
    """Fake model and search, real LangSmith: send one trace and read it back. Free."""
    key = config.get_secrets().langsmith_api_key.get_secret_value()
    if not key:
        pytest.skip("LANGSMITH_API_KEY is empty")
    client, project, thread = open_client(key), "smartdesk-ai-test", new_id()
    graph = build_graph(World(tmp_path).deps(), open_checkpointer(tmp_path / "c.db"))
    service = ChatService(graph, Tracing(client, project, "integration-test"))
    service.ask(thread, "user-9", "VPN-403, write to anna@corp.example")
    service.tracing.flush()

    top, everything = asyncio.run(read_back(client, project, thread))
    assert top, "the trace did not arrive in 20 seconds"
    assert top.metadata["retrieval_ids"] == [CID]
    assert "[email]" in everything
    assert "anna@" not in everything and "user-9" not in everything


async def read_back(client, project: str, thread: str):
    """The top line of the trace (None if it did not arrive) and all texts of the trace."""
    for _ in range(10):  # LangSmith needs a few seconds before a trace can be read
        await asyncio.sleep(2)
        project_id = str((await client.aread_project(project_name=project)).id)
        found = client.runs.query(
            project_ids=[project_id],
            filter=f'and(eq(metadata_key, "thread_id"), eq(metadata_value, "{thread}"))',
            selects=["ID", "NAME", "END_TIME", "INPUTS", "OUTPUTS", "METADATA", "ERROR"],
        )
        runs = [run async for run in found]
        top = next((run for run in runs if run.name == "question" and run.end_time), None)
        if top:
            return top, str(runs)
    return None, ""

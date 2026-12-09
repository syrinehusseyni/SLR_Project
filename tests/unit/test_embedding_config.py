"""Choix du fournisseur d'embeddings depuis le .env : Ollama local ou API distante compatible OpenAI.

Aucun test n'utilise Ollama ni un vrai service : un faux serveur HTTP local repond.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from slrresearch.core.config import Settings
from slrresearch.core.errors import ConfigError
from slrresearch.extraction.retrieval import (
    OllamaEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
    build_embedding_client,
)


class _Server:
    """Faux serveur : memorise les requetes, renvoie les statuts de `statuses` puis un succes."""

    def __init__(self, statuses=(), reverse=False):
        self.requests = []
        outer = self
        pending = list(statuses)

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                if pending:
                    self.send_response(pending.pop(0))
                    self.end_headers()
                    return
                inputs = body["input"]
                if self.path.endswith("/api/embed"):
                    payload = {"embeddings": [[float(len(t)), 1.0] for t in inputs]}
                else:
                    data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(inputs)]
                    payload = {"data": list(reversed(data)) if reverse else data}
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server_factory():
    servers = []

    def make(**kwargs):
        servers.append(_Server(**kwargs))
        return servers[-1]

    yield make
    for s in servers:
        s.close()


def test_defaults_stay_ollama():
    s = Settings.from_env({})
    assert s.embedding_provider == "ollama"
    assert s.embedding_signature == "nomic-embed-text"
    assert isinstance(build_embedding_client(s), OllamaEmbeddingClient)


def test_ollama_model_comes_from_env():
    s = Settings.from_env({"OLLAMA_EMBEDDING_MODEL": "mxbai-embed-large", "OLLAMA_BASE_URL": "http://h:1234"})
    client = build_embedding_client(s)
    assert (client.model, client.base_url) == ("mxbai-embed-large", "http://h:1234")
    assert s.embedding_signature == "mxbai-embed-large"


def test_remote_provider_comes_from_env():
    s = Settings.from_env({"EMBEDDING_PROVIDER": "OpenAI", "EMBEDDING_MODEL": "m-1",
                           "EMBEDDING_BASE_URL": "https://api.exemple.test/v1/", "EMBEDDING_API_KEY": "k"})
    client = build_embedding_client(s)
    assert isinstance(client, OpenAICompatibleEmbeddingClient)
    assert (client.model, client.base_url) == ("m-1", "https://api.exemple.test/v1")
    assert s.embedding_signature == "openai:m-1"


def test_unknown_provider_and_missing_key_are_refused():
    with pytest.raises(ConfigError):
        Settings.from_env({"EMBEDDING_PROVIDER": "inconnu"})
    with pytest.raises(ConfigError, match="EMBEDDING_API_KEY"):
        build_embedding_client(Settings.from_env({"EMBEDDING_PROVIDER": "openai"}))


def test_remote_client_sends_key_model_and_batches(server_factory):
    srv = server_factory()
    client = OpenAICompatibleEmbeddingClient(srv.url, "m-1", "secret", batch_size=2)
    vectors = client.embed_documents(["a", "bb", "ccc"])
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert [len(r["body"]["input"]) for r in srv.requests] == [2, 1]
    assert srv.requests[0]["path"] == "/embeddings"
    assert srv.requests[0]["auth"] == "Bearer secret"
    assert srv.requests[0]["body"]["model"] == "m-1"
    assert client.embed_query("zzzz") == [4.0, 1.0]


def test_remote_client_restores_order_by_index(server_factory):
    srv = server_factory(reverse=True)
    client = OpenAICompatibleEmbeddingClient(srv.url, "m", "k")
    assert client.embed_documents(["a", "bb", "ccc"]) == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]


def test_remote_client_retries_temporary_errors(server_factory):
    srv = server_factory(statuses=[429, 503])
    client = OpenAICompatibleEmbeddingClient(srv.url, "m", "k", retry_delay=0)
    assert client.embed_query("abc") == [3.0, 1.0]
    assert len(srv.requests) == 3


def test_remote_client_error_never_leaks_the_key(server_factory):
    srv = server_factory(statuses=[401])
    client = OpenAICompatibleEmbeddingClient(srv.url, "m", "TRES-SECRET", retry_delay=0)
    with pytest.raises(ConfigError) as err:
        client.embed_query("x")
    assert "401" in str(err.value) and "TRES-SECRET" not in str(err.value)
    assert len(srv.requests) == 1  # 401 n'est pas retente


def test_ollama_client_still_works(server_factory):
    srv = server_factory()
    client = OllamaEmbeddingClient(srv.url, "nomic-embed-text")
    assert client.embed_documents(["ab"]) == [[2.0, 1.0]]
    assert srv.requests[0]["path"] == "/api/embed"
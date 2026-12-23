import json
import os
import socket
import time
from itertools import chain
from typing import Any

import httpx2
import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from pydantic import Field

os.environ["TZ"] = "UTC"
time.tzset()


def _no_network(*args, **kwargs):
    raise RuntimeError("tests must not use the network")


@pytest.fixture(autouse=True)
def block_network(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)


class FakeChatModel(GenericFakeChatModel):
    """The one fake chat model of the tests: it answers from `messages` in turn and raises the exceptions among them.

    It keeps the messages of every call in `calls`. Binding tools returns the model itself: its replies are scripted,
    so tools do not change them.
    """

    calls: list[Any] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        reply = next(self.messages)
        if isinstance(reply, BaseException):
            raise reply
        self.messages = chain([reply], self.messages)
        return super()._generate(messages, stop, run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._generate(messages, stop, run_manager, **kwargs).generations[0].message
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                **reply.model_dump(exclude={"type", "tool_calls", "invalid_tool_calls"}),
                tool_call_chunks=[
                    {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": i}
                    for i, call in enumerate(reply.tool_calls)
                ],
            )
        )

    def bind_tools(self, tools, **kwargs):
        return self


class InMemoryKeyring(KeyringBackend):
    priority = 0

    def __init__(self):
        super().__init__()
        self.passwords = {}

    def get_password(self, service, username):
        return self.passwords.get((service, username))

    def set_password(self, service, username, password):
        self.passwords[(service, username)] = password

    def delete_password(self, service, username):
        if self.passwords.pop((service, username), None) is None:
            raise PasswordDeleteError("not found")


@pytest.fixture(autouse=True)
def memory_keyring(request, monkeypatch):
    """Every test but a live one gets an empty in-memory keychain and no key environment variables."""
    if request.node.get_closest_marker("live"):
        yield None
        return
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    saved = keyring.get_keyring()
    backend = InMemoryKeyring()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(saved)


class MockServer:
    """An `httpx2.Client` that records each request and answers from `replies` in turn, repeating the last one.

    A reply is an `httpx2.Response` or an exception to raise.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.client = httpx2.Client(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def serve():
    """Start a `MockServer`; HTTP clients are injected, so tests pass it `server.client`."""
    servers = []

    def start(*replies):
        servers.append(MockServer(*replies))
        return servers[-1]

    yield start
    for server in servers:
        server.client.close()

import keyring
import pytest
from keyring.backends import fail

from terllm import keys

KEY = "test-key-not-real"


def test_keychain_wins_over_the_environment_variable(memory_keyring, monkeypatch):
    memory_keyring.set_password("terllm", "gemini", KEY)
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert keys.read_key("gemini") == KEY


@pytest.mark.parametrize(("provider", "env_var"), [("gemini", "GEMINI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY")])
def test_environment_variable_is_used_when_the_keychain_has_no_key(monkeypatch, provider, env_var):
    monkeypatch.setenv(env_var, KEY)
    assert keys.read_key(provider) == KEY


def test_environment_variable_is_used_when_there_is_no_keychain(monkeypatch):
    keyring.set_keyring(fail.Keyring())
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    assert keys.read_key("openrouter") == KEY


def test_missing_key_names_the_keychain_and_the_environment_variable():
    with pytest.raises(keys.KeysError) as error:
        keys.read_key("openrouter")
    assert "keychain" in str(error.value)
    assert "OPENROUTER_API_KEY" in str(error.value)
    assert "terllm key set openrouter" in str(error.value)


def test_store_and_delete_use_the_terllm_service(memory_keyring):
    keys.store_key("gemini", KEY)
    assert memory_keyring.passwords == {("terllm", "gemini"): KEY}
    keys.delete_key("gemini")
    assert memory_keyring.passwords == {}


def test_deleting_a_missing_key_is_a_clear_error():
    with pytest.raises(keys.KeysError, match="No gemini key in the OS keychain"):
        keys.delete_key("gemini")


@pytest.mark.parametrize("call", [keys.read_key, keys.delete_key, lambda p: keys.store_key(p, KEY)])
def test_unknown_provider_is_rejected_with_the_known_ones(call):
    with pytest.raises(keys.KeysError, match=r"Unknown provider 'openai'\. Known providers: gemini, openrouter\."):
        call("openai")


def test_redact_replaces_keys_from_the_keychain_and_the_environment(memory_keyring, monkeypatch):
    memory_keyring.set_password("terllm", "gemini", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key-not-real")
    assert keys.redact(f"sent {KEY} and env-key-not-real") == "sent [REDACTED] and [REDACTED]"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        ("Authorization: Bearer sk-or-abc123", "Authorization: Bearer [REDACTED]"),
        ("{'authorization': 'Bearer sk-or-abc123'}", "{'authorization': 'Bearer [REDACTED]'}"),
        ('{"Authorization": "Bearer sk-or-abc123", "x": 1}', '{"Authorization": "Bearer [REDACTED]", "x": 1}'),
        ("GET https://h/v1/models?key=AIza123&alt=json", "GET https://h/v1/models?key=[REDACTED]&alt=json"),
        ("GET https://h/v1/models?alt=json&api_key=AIza123", "GET https://h/v1/models?alt=json&api_key=[REDACTED]"),
        ("429 Too Many Requests, retry in 30s", "429 Too Many Requests, retry in 30s"),
    ],
)
def test_redact_replaces_bearer_headers_and_key_query_parameters(text, redacted):
    assert keys.redact(text) == redacted


def test_redact_works_without_a_keychain(monkeypatch):
    keyring.set_keyring(fail.Keyring())
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert keys.redact(f"error: {KEY}") == "error: [REDACTED]"


def test_shown_redacts_and_escapes_everything_that_is_not_printable_but_tabs(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    text = f"a\x1b[2K\r\n‮\x00\tb {KEY} é"
    assert keys.shown(text) == "a\\x1b[2K\\r\\n\\u202e\\x00\tb [REDACTED] é"


def test_stream_display_redacts_split_key_and_header(monkeypatch):
    from terllm.keys import StreamDisplay

    monkeypatch.setenv("GEMINI_API_KEY", "known-secret")
    stream = StreamDisplay()
    pieces = [stream.feed(chunk) for chunk in ["Hello known-", "secret; Authorization: Bea", "rer hidden", "-value."]]
    pieces.append(stream.finish())
    assert "".join(pieces) == "Hello [REDACTED]; Authorization: Bearer [REDACTED]"

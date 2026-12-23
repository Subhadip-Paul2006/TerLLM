import os
import re
from contextlib import suppress

import keyring
from keyring.errors import KeyringError, NoKeyringError, PasswordDeleteError

SERVICE = "terllm"
ENV_VARS = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
PRIVACY_WARNINGS = {
    "gemini": "Warning: Gemini's free tier may use your prompts, including your source code, to train its models.",
}
REDACTED = "[REDACTED]"
_SECRET_PATTERNS = (
    re.compile(r"(authorization[\"']?\s*[:=]\s*[\"']?bearer\s+)[^\s\"',;}]+", re.IGNORECASE),
    re.compile(r"([?&](?:api_)?key=)[^&\s\"'#]+", re.IGNORECASE),
)


class KeysError(Exception):
    """A key problem the user can fix; the message never contains a key."""


def check_provider(provider: str) -> None:
    if provider not in ENV_VARS:
        raise KeysError(f"Unknown provider '{provider}'. Known providers: {', '.join(ENV_VARS)}.")


def read_key(provider: str) -> str:
    check_provider(provider)
    try:
        key = keyring.get_password(SERVICE, provider)
    except NoKeyringError:
        key = None
    key = key or os.environ.get(ENV_VARS[provider])
    if not key:
        raise KeysError(
            f"No {provider} key: it is not in the OS keychain and {ENV_VARS[provider]} is not set. "
            f"Run `terllm key set {provider}` or set {ENV_VARS[provider]}."
        )
    return key


def store_key(provider: str, key: str) -> None:
    check_provider(provider)
    try:
        keyring.set_password(SERVICE, provider, key)
    except KeyringError:
        raise _keychain_unusable(provider) from None


def delete_key(provider: str) -> None:
    check_provider(provider)
    try:
        keyring.delete_password(SERVICE, provider)
    except PasswordDeleteError:
        raise KeysError(f"No {provider} key in the OS keychain.") from None
    except KeyringError:
        raise _keychain_unusable(provider) from None


def _keychain_unusable(provider: str) -> KeysError:
    return KeysError(f"The OS keychain could not be used. Set {ENV_VARS[provider]} instead.")


def redact(text: str) -> str:
    """Replace every known key, Bearer header and `key=`/`api_key=` query value with REDACTED.

    Use it on every error or log message that can hold a request or a response.
    """
    return _redact(text, _known_keys())


def _redact(text: str, keys: set[str]) -> str:
    for key in sorted(keys, key=len, reverse=True):
        text = text.replace(key, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(rf"\g<1>{REDACTED}", text)
    return text


def shown(text: str, *, known_keys: set[str] | None = None) -> str:
    """`text` redacted, with every character that is not printable escaped (`\\x1b`, `\\r`, `\\n`, a bidi override),
    so it cannot move the cursor, change colours or fake a line on the terminal; tabs stay.

    Everything TerLLM shows on a terminal but an answer goes through it: the changes to approve and every notice. It
    escapes newlines too, so TerLLM's own line breaks are never in `text`: lines are shown one at a time.
    """
    return _escape(redact(text) if known_keys is None else _redact(text, known_keys))


def _escape(text: str) -> str:
    return "".join(c if c.isprintable() or c == "\t" else repr(c)[1:-1] for c in text)


def _known_keys() -> set[str]:
    found = set()
    for provider, env_var in ENV_VARS.items():
        with suppress(KeyringError):
            found.add(keyring.get_password(SERVICE, provider))
        found.add(os.environ.get(env_var))
    return {key for key in found if key}


class StreamDisplay:
    """Redact a stream before printing it, including keys split across chunks.

    Retain the current text so a credential header split across chunks is
    recognized, and delay any suffix which might be the start of a known key.
    """

    def __init__(self) -> None:
        self._text = ""
        self._printed = 0
        self._keys = _known_keys()

    def feed(self, text: str) -> str:
        lines = text.split("\n")
        self._text += lines[0]
        complete = []
        for line in lines[1:]:
            complete.append(self.finish() + "\n")
            self._text = line
        hold = max(
            (length for key in self._keys for length in range(1, len(key)) if self._text.endswith(key[:length])),
            default=0,
        )
        complete.append(self._render(self._text[:-hold] if hold else self._text))
        return "".join(complete)

    def finish(self) -> str:
        result = self._render(self._text)
        self._text = ""
        self._printed = 0
        return result

    def _render(self, text: str) -> str:
        safe = shown(text, known_keys=self._keys)
        result = safe[self._printed :]
        self._printed = len(safe)
        return result

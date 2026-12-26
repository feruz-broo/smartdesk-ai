"""Find secrets in a user's message before it leaves this computer (Step 14).

Search (Pinecone) and DeepSeek are services of other companies. A message with a
password, key or card number is therefore not sent anywhere: the user is asked to
write it again without the secret, and only the masked text is kept in the chat.

These are simple patterns. A password made only of letters is NOT recognized. Without
"password is ..." it is recognized only if it looks strong, like "Abcd1234!".
"""

import re

from src.retrieval.rewrite import CODE_RE

HIDDEN = "[hidden]"

# "password is X", "password for VPN: X", "пароль X" is not enough: a sign or "is" is needed.
PASSWORD_RE = re.compile(
    r"(?:password|passcode|pwd|парол\w*)(?:[ \t]+\w+){0,3}?[ \t]*(?:[:=]|\bis\b|\bэто\b|[—-][ \t])"
    r"[ \t]*(?:(?:still|now|currently|actually|just|set to|the same)[ \t]+){0,2}"
    r"(?P<secret>\S{6,})",
    re.IGNORECASE,
)
# A message about signing in + a word with a small and a big letter, a digit and a symbol.
SIGN_IN_RE = re.compile(
    r"\b(?:pass|passwords?|passcode|pwd|login|credentials)\b|парол", re.IGNORECASE
)
# Not product names ("Office365!"), links and email addresses.
STRONG_RE = re.compile(
    r"(?<!\S)(?!(?i:office|windows|outlook|microsoft|iphone|android)\d)"
    r"(?=\S*[a-z])(?=\S*[A-Z])(?=\S*\d)(?=\S*[!$%^&*#@])(?!https?:)(?!\S+@\S+\.)\S{8,}"
)
PIN_RE = re.compile(
    r"\b(?:PIN|(?:MFA|verification|security|one-time) code)[ \t]*(?:[:=]|\bis\b)[ \t]*(?P<secret>\d{4,8})\b",
    re.IGNORECASE,
)
KEY_RE = re.compile(r"\b(?:sk-|pcsk_|lsv2_|ghp_|gho_|github_pat_|hf_|AKIA)[A-Za-z0-9_-]{10,}")
CARD_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")


def looks_like_password(word: str) -> bool:
    """Has a digit and is not an error code such as PWD-002 or 0x80070005."""
    word = word.strip(".,;!?\"'()")
    is_code = CODE_RE.fullmatch(word) or re.fullmatch(r"0x[0-9a-fA-F]+", word)
    return any(c.isdigit() for c in word) and len(word) >= 6 and not is_code


def is_card_number(text: str) -> bool:
    """The Luhn check sum: true for card numbers, false for most other long numbers."""
    digits = [int(c) for c in reversed(text) if c.isdigit()]
    return sum(d if i % 2 == 0 else sum(divmod(2 * d, 10)) for i, d in enumerate(digits)) % 10 == 0


def hide_secrets(text: str) -> tuple[str, bool]:
    """The text with secrets masked, and whether there were any."""

    def hide_password(match: re.Match) -> str:
        secret = match["secret"]
        return match[0].replace(secret, HIDDEN) if looks_like_password(secret) else match[0]

    masked = KEY_RE.sub(HIDDEN, text)
    masked = CARD_RE.sub(lambda m: HIDDEN if is_card_number(m[0]) else m[0], masked)
    masked = PASSWORD_RE.sub(hide_password, masked)
    masked = PIN_RE.sub(lambda m: m[0].replace(m["secret"], HIDDEN), masked)
    if SIGN_IN_RE.search(masked):
        masked = STRONG_RE.sub(HIDDEN, masked)
    return masked, masked != text

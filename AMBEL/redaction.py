"""Mask common sensitive identifiers in stored method literals and structured fields."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

SENSITIVE_FIELD_RE = re.compile(
    r"(?i)(?:authorization|proxy-authorization|cookie|set-cookie|api[-_]?key|"
    r"access[-_]?token|refresh[-_]?token|password|passwd|secret|session(?:id)?|"
    r"imei|imsi|iccid|android[-_]?id|advertising[-_]?id|device[-_]?id|phone|"
    r"mobile|email|latitude|longitude|location|user[-_]?id)"
)
EMAIL_RE = re.compile(r"(?i)(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])")
MAC_RE = re.compile(r"(?i)(?<![0-9a-f])(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?![0-9a-f])")
IPV4_RE = re.compile(r"(?<![0-9])(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})(?:\.(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})){3}(?![0-9])")
DOMAIN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,24}(?![A-Za-z0-9_.-])"
)
COMMON_NETWORK_TLDS = {
    "app", "biz", "cloud", "cn", "co", "com", "dev", "edu", "gov", "info",
    "io", "me", "mobi", "net", "online", "org", "site", "tech", "top", "uk",
    "us", "xyz",
}
NON_NETWORK_DOTTED_PREFIXES = (
    "android.", "androidx.", "dalvik.", "java.", "javax.", "kotlin.",
    "kotlinx.", "org.w3c.", "org.xml.",
)
LONG_IDENTIFIER_RE = re.compile(r"(?<![0-9])[0-9]{14,20}(?![0-9])")
PHONE_RE = re.compile(r"(?<![0-9A-Za-z])\+?[0-9][0-9 ()-]{7,18}[0-9](?![0-9A-Za-z])")
BEARER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*")
SENSITIVE_HEADER_RE = re.compile(
    r"(?im)^(authorization|proxy-authorization|cookie|set-cookie|x-api-key|"
    r"x-auth-token)\s*:\s*.*$"
)
SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(authorization|api[-_]?key|access[-_]?token|refresh[-_]?token|password|"
    r"passwd|secret|session(?:id)?|imei|imsi|iccid|android[-_]?id|advertising[-_]?id|"
    r"device[-_]?id|phone|mobile|email|latitude|longitude|location|user[-_]?id)"
    r"\s*([=:])\s*([^&;\s,}\]]+)"
)
QUOTED_STRING_RE = re.compile(r'(?s)(["\'])(.*?)(?<!\\)\1')


@dataclass
class RedactionContext:
    """Create irreversible aliases whose equality scope is one application.

    The raw-to-alias map exists only in memory and is never written.  An app
    namespace prevents the same value from receiving the same visible alias in
    different apps, while repeated values across one app's BCUs remain linkable.
    """

    namespace: str
    aliases: Dict[Tuple[str, str], str] = field(default_factory=dict)
    counters: Counter = field(default_factory=Counter)

    @staticmethod
    def canonical_kind(kind: str) -> str:
        normalized = re.sub(r"[^a-z0-9]+", "_", str(kind).lower()).strip("_") or "value"
        if normalized in {"domain", "host", "target", "destination_host"}:
            return "endpoint"
        if normalized in {"authorization", "credential", "secret", "bearer", "basic"}:
            return "secret"
        return normalized[:24]

    def token(self, kind: str, value: Any) -> str:
        canonical = self.canonical_kind(kind)
        normalized_value = "" if value is None else str(value).strip()
        key = (canonical, normalized_value)
        if key not in self.aliases:
            self.counters[canonical] += 1
            label = re.sub(r"[^A-Za-z0-9]+", "", self.namespace.upper())[:12] or "BCU"
            self.aliases[key] = f"<{canonical.upper()}_{label}_{self.counters[canonical]:03d}>"
        return self.aliases[key]

def redact_text(text: str, redactor: RedactionContext, counts: Counter) -> str:
    """Redact common secrets/identifiers while preserving within-app links."""
    def replace_header(match: re.Match[str]) -> str:
        counts["sensitive_header"] += 1
        name = match.group(1)
        return f"{name}: {redactor.token('secret', match.group(0))}"

    def replace(pattern: re.Pattern[str], kind: str, value: str) -> str:
        def inner(match: re.Match[str]) -> str:
            counts[kind] += 1
            return redactor.token(kind, match.group(0))
        return pattern.sub(inner, value)

    def replace_assignment(match: re.Match[str]) -> str:
        counts["sensitive_assignment"] += 1
        return f"{match.group(1)}{match.group(2)}{redactor.token(match.group(1)[:24], match.group(3))}"

    def replace_domain(match: re.Match[str]) -> str:
        candidate = match.group(0)
        lowered = candidate.lower()
        if lowered.startswith(NON_NETWORK_DOTTED_PREFIXES):
            return candidate
        if any(character.isupper() or character in "_$" for character in candidate):
            return candidate
        suffix = lowered.rstrip(".").rsplit(".", 1)[-1]
        if suffix not in COMMON_NETWORK_TLDS:
            return candidate
        counts["domain"] += 1
        return redactor.token("domain", candidate)

    result = SENSITIVE_HEADER_RE.sub(replace_header, text)
    result = SENSITIVE_ASSIGNMENT_RE.sub(replace_assignment, result)
    result = replace(BEARER_RE, "credential", result)
    result = replace(EMAIL_RE, "email", result)
    result = replace(MAC_RE, "mac", result)
    result = replace(IPV4_RE, "ip", result)
    result = DOMAIN_RE.sub(replace_domain, result)
    result = replace(LONG_IDENTIFIER_RE, "long_id", result)
    result = replace(PHONE_RE, "phone", result)
    return result


def redact_structured_value(
    value: Any, redactor: RedactionContext, counts: Counter, field_name: str = ""
) -> Any:
    if field_name and SENSITIVE_FIELD_RE.search(field_name):
        counts["sensitive_field_value"] += 1
        if value is None:
            return None
        return {
            "redacted": redactor.token(field_name[:24] or "field", value),
        }
    if isinstance(value, dict):
        return {
            str(name): redact_structured_value(item, redactor, counts, str(name))
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [redact_structured_value(item, redactor, counts, field_name) for item in value]
    if isinstance(value, str):
        return redact_text(value, redactor, counts)
    return value


def redact_code_literals(text: str, redactor: RedactionContext) -> Tuple[str, Dict[str, int]]:
    """Sanitize values inside Java/Smali string literals without altering identifiers."""
    counts: Counter = Counter()

    def replace_literal(match: re.Match[str]) -> str:
        quote_char = match.group(1)
        return quote_char + redact_text(match.group(2), redactor, counts) + quote_char

    return QUOTED_STRING_RE.sub(replace_literal, text), dict(sorted(counts.items()))

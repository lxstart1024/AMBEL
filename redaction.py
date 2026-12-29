from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

SENSITIVE_NAME = (
    r"(?:proxy[-_])?authorization|(?:set[-_])?cookie|(?:x[-_])?api[-_]?key|"
    r"(?:(?:x[-_])?(?:access|refresh|auth|id|session|security)[-_]?)?token|"
    r"password|passwd|(?:client[-_]?)?secret|session(?:[-_]?id)?|"
    r"imei|imsi|iccid|android[-_]?id|advertising[-_]?id|device[-_]?id|"
    r"phone(?:[-_]?number)?|mobile|e[-_]?mail|latitude|longitude|location|user[-_]?id"
)
SENSITIVE_FIELD = re.compile(rf"(?:^|[-_])({SENSITIVE_NAME})(?:$|[-_])", re.I)
HEADER = re.compile(
    r"(?im)^([ \t]*(?:authorization|proxy-authorization|cookie|set-cookie|"
    r"x-api-key|x-auth-token)[ \t]*:[ \t]*)([^\r\n]+)"
)
ASSIGNMENT = re.compile(
    rf"""(?i)\b({SENSITIVE_NAME})\b(["']?\s*(?:[=:]|,\s*(?=["']))\s*)"""
    r"""(?:"((?:\\.|[^"\\\r\n])*)"|'((?:\\.|[^'\\\r\n])*)'|([^&;\s,}\]"']+))"""
)
PERSONAL_PATH = re.compile(
    r"""(?i)(?:(?:(?<![\w])[A-Z]:[\\/]+|/(?:Users|home|private/var/folders)/|~[\\/]+)[^\r\n"'<>|;,)]+)"""
)
EMAIL = re.compile(r"(?i)(?<![A-Z0-9._%+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
API_KEY = re.compile(r"(?<![\w-])(?:sk-[\w-]{16,}|AIza[\w-]{30,})(?![\w-])")
PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
OUTGOING_CHECKS = (
    PERSONAL_PATH, EMAIL, API_KEY, PRIVATE_KEY,
    re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/-]{12,}"),
)
PATTERNS = (
    ("path", PERSONAL_PATH),
    ("secret", re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*")),
    ("secret", API_KEY),
    ("email", EMAIL),
    ("mac", re.compile(r"(?i)(?<![\da-f])(?:[\da-f]{2}[:-]){5}[\da-f]{2}(?![\da-f])")),
    ("ip", re.compile(r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d)")),
    ("id", re.compile(r"(?i)(?<![\da-f])[\da-f]{64}(?![\da-f])")),
    ("id", re.compile(r"(?<![0-9])[0-9]{14,20}(?![0-9])")),
)
DOMAIN = re.compile(
    r"(?<![\w.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:app|biz|cloud|cn|co|com|dev|edu|gov|info|io|me|mobi|net|online|org|site|tech|top|uk|us|xyz)"
    r"(?![\w.-])"
)
PHONE = re.compile(r"(?<![\w])\+?\d(?:[ ()-]*\d){8,17}(?![\w])")
QUOTED = re.compile(r""""(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'""")


@dataclass
class RedactionContext:
    namespace: str
    aliases: dict[tuple[str, str], str] = field(default_factory=dict, repr=False)
    counters: Counter = field(default_factory=Counter, repr=False)

    def token(self, kind, value):
        kind = re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_")[:24] or "value"
        if kind in {"authorization", "credential", "bearer", "basic"}:
            kind = "secret"
        key = (kind, str(value).strip())
        if key not in self.aliases:
            self.counters[kind] += 1
            label = re.sub(r"[^A-Za-z0-9]+", "", self.namespace.upper())[:12] or "BCU"
            self.aliases[key] = f"<{kind.upper()}_{label}_{self.counters[kind]:03d}>"
        return self.aliases[key]

    def text(self, value, code=False):
        def assignment(match):
            name, sep, double, single, plain = match.groups()
            if code and plain and sep.strip() == "=" and match.start():
                if value[match.start() - 1] not in "?&\"'" and not plain[0].isdigit():
                    return match.group()
            quote = '"' if double is not None else "'" if single is not None else ""
            content = double if double is not None else single if single is not None else plain
            return name + sep + quote + self.token(name, content) + quote

        def literals(text):
            text = DOMAIN.sub(lambda m: self.token("endpoint", m.group()), text)
            return PHONE.sub(lambda m: self.token("phone", m.group()), text)

        value = re.sub(r"(?i)(https?://)([^\s/@]+)@", lambda m: m[1] + self.token("secret", m[2]) + "@", value)
        value = HEADER.sub(lambda m: m[1] + self.token("secret", m[2]), value)
        for kind, pattern in PATTERNS:
            value = pattern.sub(lambda m: self.token(kind, m.group()), value)
        value = ASSIGNMENT.sub(assignment, value)
        if code:
            return QUOTED.sub(lambda m: literals(m.group()), value)
        return literals(value)

    def clean(self, value, name="", code=False):
        if value is None:
            return None
        if sensitive := SENSITIVE_FIELD.search(name):
            return self.token(sensitive[1], value)
        if isinstance(value, dict):
            return {self.text(k): self.clean(v, k, code) for k, v in value.items()}
        if isinstance(value, list):
            return [self.clean(v, code=code) for v in value]
        if isinstance(value, str):
            return self.text(value, code)
        return value


def check_outgoing(prompt):
    for text in (prompt["system"], prompt["user"]):
        if any(pattern.search(text) for pattern in OUTGOING_CHECKS):
            raise ValueError("Sensitive content in outgoing prompt")

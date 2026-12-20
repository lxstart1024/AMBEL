"""Use the unchanged o200k_base tokenizer with a bundled, verified local cache.

No model request, tokenizer download, or approximate character-count fallback.
The cache filename is SHA-1 of the official URL (tiktoken's cache convention);
the file CONTENT is checked with SHA-256 from tiktoken 0.12.0's definition.
"""
import hashlib
import os
import threading
from pathlib import Path

ENCODING_NAME = 'o200k_base'
OFFICIAL_URL = 'https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken'
EXPECTED_SHA256 = '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d'
CACHE_FILENAME = hashlib.sha1(OFFICIAL_URL.encode('utf-8')).hexdigest()
CACHE_DIR = Path(__file__).resolve().parent / 'resources' / 'tiktoken'
_ENCODING = None
_LOCK = threading.RLock()


def verify_resource(cache_dir=None):
    directory = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    path = directory / CACHE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing tokenizer resource: {path}")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError(f"Tokenizer SHA-256 mismatch: {actual}")
    return {'encoding': ENCODING_NAME, 'resource': str(path), 'bytes': len(data),
            'sha256': actual, 'sha256_verified': True}


def get_offline_encoding():
    global _ENCODING
    with _LOCK:
        if _ENCODING is not None:
            return _ENCODING
        verify_resource()
        import tiktoken
        # Use the library's ORIGINAL encoding constructor and token rules.
        # The verified cache is read-only; no global/system settings are changed.
        previous = os.environ.get('TIKTOKEN_CACHE_DIR')
        os.environ['TIKTOKEN_CACHE_DIR'] = str(CACHE_DIR)
        try:
            encoding = tiktoken.get_encoding(ENCODING_NAME)
        finally:
            if previous is None:
                os.environ.pop('TIKTOKEN_CACHE_DIR', None)
            else:
                os.environ['TIKTOKEN_CACHE_DIR'] = previous
        _ENCODING = encoding
        return encoding

# Unified request budgeting. Cache stores counts only; no downloaded fallback.
from storage import digest
_COUNTS = {}

def estimate(prompt, safety_factor):
    import math
    key = digest(prompt)
    if key not in _COUNTS:
        enc = get_offline_encoding()
        _COUNTS[key] = sum(len(enc.encode(prompt[k], disallowed_special=())) for k in ('system', 'user')) + 64
    return math.ceil(_COUNTS[key] * safety_factor)

def fits(prompt, model, budget, safety_factor):
    count = estimate(prompt, safety_factor)
    limit = min(model['context_tokens'] - model['max_output_tokens'], model.get('provider_max_input_tokens', 10**10), budget)
    return count, count <= limit

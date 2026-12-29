import copy
import json
import os
import re

import requests
from jsonschema.exceptions import ValidationError

import config as C
from redaction import check_outgoing
from storage import read, compact


AUTH_ERROR = "Authentication or permission denied"
MODEL_ERROR = "Invalid or unavailable model ID"


def provider_reason(error, status=None):
    if isinstance(error, str):
        try:
            error = json.loads(error)
        except ValueError:
            pass
    if isinstance(error, dict) and error.get("error"):
        error = error["error"]
    data = error if isinstance(error, dict) else {}
    status = status or data.get("code")
    text = str(error).lower().replace("_", " ").replace("-", " ")
    if str(status) in ("401", "403") or any(word in text for word in (
            "invalid api key", "incorrect api key", "api key not valid", "api key invalid", "unauthenticated",
            "authentication", "permission denied", "permission error", "unauthorized")):
        return AUTH_ERROR
    if (data.get("param") in ("model", "model_id") or
            ("model" in text and any(word in text for word in (
                "not found", "does not exist", "not exist", "not supported", "not available",
                "unsupported model", "supported api model", "invalid model", "unknown model",
                "no access", "do not have access", "unavailable model")))):
        return MODEL_ERROR
    for phrases, message in (
        (("quota", "insufficient balance"), "Insufficient quota or balance"),
        (("rate limit", "resource exhausted"), "Rate limit exceeded"),
        (("context length", "token limit", "too many tokens"), "Token limit exceeded"),
        (("invalid json", "malformed json"), "Invalid request JSON"),
        (("duplicate custom id", "duplicate request"), "Duplicate batch request ID"),
        (("safety", "content filter", "blocked"), "Content blocked"),
        (("expired",), "Batch expired"),
        (("cancelled", "canceled"), "Batch cancelled"),
        (("invalid argument", "invalid request"), "Invalid request"),
    ):
        if any(phrase in text for phrase in phrases):
            return message
    return "Provider error"


class ResponseError(ValueError):
    pass


class HTTPFailure(RuntimeError):
    def __init__(self, code, message):
        self.status_code = code
        super().__init__(f"HTTP {code}: {provider_reason(message, code)}")


def should_pause(error):
    return any(reason in str(error) for reason in (AUTH_ERROR, MODEL_ERROR))


def models():
    registry = read(C.MODEL_REGISTRY)['models']
    by = {m['name']: m for m in registry}
    if len(by) != len(registry) or len(set(C.SELECTED_MODELS)) != len(C.SELECTED_MODELS):
        raise ValueError('Duplicate model selection or registration')
    if not C.SELECTED_MODELS:
        raise ValueError("Select at least one model")
    out = {}
    for name in C.SELECTED_MODELS:
        if name not in by:
            raise ValueError("Unknown model in SELECTED_MODELS")
        m = copy.deepcopy(by[name])
        if not isinstance(m.get("model_id"), str) or not m["model_id"].strip():
            raise ValueError("Missing model ID for " + name)
        m['max_output_tokens'] = C.MAX_OUTPUT_TOKENS
        required = 'synchronous' if name.startswith(('deepseek', 'qwen')) else 'batch'
        if m['api_mode'] != required:
            raise ValueError('Unexpected API mode for ' + name)
        if not 0 < m['max_output_tokens'] < m['context_tokens']:
            raise ValueError('Invalid output budget for the context window')
        out[name] = m
    return out


def sanitize(error):
    if isinstance(error, ValidationError):
        return "Invalid output schema: " + str(error.validator)
    if isinstance(error, (json.JSONDecodeError, requests.exceptions.JSONDecodeError)):
        return "Invalid JSON response"
    if isinstance(error, (HTTPFailure, ResponseError)):
        return str(error)
    if isinstance(error, str):
        if error in ("Invalid JSON response", "Empty provider response", "Single request exceeds batch limit",
                     "Missing result in completed batch", "Invalid batch result", "Empty batch result",
                     "Missing uploaded batch file ID", "Invalid batch submission response", "Missing remote batch ID",
                     "Timeout", "ReadTimeout", "ConnectTimeout", "ConnectionError", "SSLError", "ProxyError"):
            return error
        prefix, _, body = error.partition(": ")
        if re.fullmatch(r"HTTP [0-9]{3}|Batch (?:request failed|failed|expired|cancelled)", prefix):
            return f"{prefix}: {provider_reason(body, prefix[5:] if prefix.startswith('HTTP ') else None)}"
    if isinstance(error, (dict, list, str)):
        return provider_reason(error)
    return type(error).__name__


def http(m, method, path, **kw):
    if not path.startswith('/') or '://' in path or not m['base_url'].startswith('https://'):
        raise ValueError("Expected an HTTPS provider with a relative request path")
    key = os.environ.get(m['api_key_env'])
    if not key:
        raise ValueError('Missing API key environment variable: ' + m['api_key_env'])
    if m['provider'] == 'anthropic':
        headers = {'x-api-key': key, 'anthropic-version': '2023-06-01'}
    elif m['provider'] == 'gemini':
        headers = {'x-goog-api-key': key}
    else:
        headers = {'Authorization': 'Bearer ' + key}
    if "json" in kw:
        headers["Content-Type"] = "application/json"
        kw["data"] = compact(kw.pop("json")).encode("utf-8")
    r = requests.request(method, m['base_url'].rstrip('/') + path, headers=headers,
                         timeout=C.API_TIMEOUT_SECONDS, allow_redirects=False, **kw)
    if not r.ok or 300 <= r.status_code < 400:
        raise HTTPFailure(r.status_code, r.text)
    return r


def body(m, prompt, schema):
    check_outgoing(prompt)
    provider, limit = m["provider"], m["max_output_tokens"]
    message = {"role": "user", "content": prompt["user"]}
    if provider == "openai_compatible":
        fmt = {"type": "json_object"}
        if m["structured_output_style"] == "json_schema":
            fmt = {"type": "json_schema", "json_schema": {
                "name": "ambel_behavior_analysis", "strict": True, "schema": schema}}
        instruction = {"role": m.get("instruction_role", "system"), "content": prompt["system"]}
        return {"model": m["model_id"], "messages": [instruction, message],
                m["max_tokens_field"]: limit, "response_format": fmt}
    if provider == "anthropic":
        return {"model": m["model_id"], "system": prompt["system"], "messages": [message],
                "max_tokens": limit, "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    if provider == "gemini":
        return {"systemInstruction": {"parts": [{"text": prompt["system"]}]},
                "contents": [{"role": "user", "parts": [{"text": prompt["user"]}]}],
                "generationConfig": {"maxOutputTokens": limit, "responseMimeType": "application/json",
                                     "responseJsonSchema": schema}}
    raise ValueError("Unsupported provider")


def endpoint(m):
    if m["api_mode"] != "synchronous" or m["provider"] != "openai_compatible":
        raise ValueError("Synchronous dispatch is reserved for DeepSeek and Qwen")
    return "/chat/completions"


def first_candidate(raw, field):
    items = raw.get(field)
    if not isinstance(items, list) or not items:
        feedback = raw.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ResponseError("Prompt blocked by provider")
        raise ResponseError(f"Missing or empty response {field}")
    if not isinstance(items[0], dict):
        raise ResponseError(f"Invalid response item in {field}")
    return items[0]


def require_stop(reason, expected):
    if reason == expected:
        return
    if reason in ("length", "max_tokens", "MAX_TOKENS", "model_context_window_exceeded"):
        raise ResponseError("Model output truncated at the token limit")
    if reason in ("content_filter", "SAFETY", "PROHIBITED_CONTENT", "refusal", "BLOCKLIST"):
        raise ResponseError("Model output blocked or refused")
    raise ResponseError("Missing or incomplete model finish state")


def response_text(parts, provider):
    if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
        raise ResponseError("Missing or invalid response parts")
    texts = [part.get("text") for part in parts
             if not part.get("thought") and (provider != "anthropic" or part.get("type") == "text")]
    if not all(isinstance(text, str) for text in texts):
        raise ResponseError("Missing or invalid model text")
    return "".join(texts)


def decode(m, raw):
    if not isinstance(raw, dict):
        raise ResponseError("Expected a JSON response object")
    if raw.get("error"):
        raise ResponseError(provider_reason(raw["error"]))
    provider = m["provider"]
    if provider == "openai_compatible":
        item = first_candidate(raw, "choices")
        require_stop(item.get("finish_reason"), "stop")
        message = item.get("message")
        if not isinstance(message, dict):
            raise ResponseError("Missing or invalid model message")
        if message.get("refusal"):
            raise ResponseError("Model output refused")
        text = message.get("content")
    elif provider == "anthropic":
        require_stop(raw.get("stop_reason"), "end_turn")
        text = response_text(raw.get("content"), provider)
    elif provider == "gemini":
        item = first_candidate(raw, "candidates")
        require_stop(item.get("finishReason"), "STOP")
        content = item.get("content")
        if not isinstance(content, dict):
            raise ResponseError("Missing or invalid candidate content")
        text = response_text(content.get("parts"), provider)
    else:
        raise ResponseError("Unsupported provider")
    if not isinstance(text, str) or not text.strip():
        raise ResponseError("Empty model response")
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResponseError(f"Invalid output JSON at line {exc.lineno}, column {exc.colno}") from None
    if not isinstance(result, dict):
        raise ResponseError("Expected a JSON object from the model")
    return result


def inline_results(remote, task_ids):
    if not isinstance(remote, dict):
        raise ResponseError("Invalid Gemini batch response")
    meta = remote.get("metadata")
    state = (meta.get("state") if isinstance(meta, dict) else None) or remote.get("state") or ""
    if remote.get("error") or str(state).endswith(("_FAILED", "_CANCELLED", "_EXPIRED")):
        return [{"key": k, "error": remote.get("error") or state} for k in task_ids]
    if not (remote.get("done") or str(state).endswith("_SUCCEEDED")):
        return None
    output = remote.get("response") or remote.get("dest")
    if not isinstance(output, dict):
        raise ResponseError("Missing Gemini batch output")
    rows = output.get("inlinedResponses", output.get("inlined_responses"))
    if isinstance(rows, dict):
        rows = rows.get("inlinedResponses", rows.get("inlined_responses"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ResponseError("Expected Gemini inline batch results")
    if any(row.get("metadata") is not None and not isinstance(row["metadata"], dict) for row in rows):
        raise ResponseError("Invalid Gemini batch metadata")
    keys = [(row.get("metadata") or {}).get("key") or row.get("key") for row in rows]
    if len(rows) == len(task_ids) and not any(keys):
        return [dict(row, key=key) for row, key in zip(rows, task_ids)]
    if not all(isinstance(k, str) and k for k in keys):
        raise ResponseError("Missing Gemini batch result ID")
    return rows


def check_environment(selected):
    missing = [m["api_key_env"] for m in selected.values() if not os.environ.get(m["api_key_env"])]
    if missing:
        raise ValueError("Missing API keys: " + ", ".join(missing))


def prepare_batch(model, items, title):
    provider = model["provider"]
    if provider == "openai_compatible":
        url = "/v1/chat/completions"
        lines = (compact({"custom_id": item["id"], "method": "POST", "url": url,
                          "body": item["body"]}) for item in items)
        data = ("\n".join(lines) + "\n").encode()
        uploaded = http(model, "POST", "/files", data={"purpose": "batch"},
                        files={"file": (title + ".jsonl", data, "application/jsonl")}).json()
        if not isinstance(uploaded, dict) or not isinstance(uploaded.get("id"), str) or not uploaded["id"]:
            raise ResponseError("Missing uploaded batch file ID")
        return {"input_file_id": uploaded["id"], "endpoint": url,
                "completion_window": "24h", "metadata": {"local_id": title}}
    if provider == "anthropic":
        return {"requests": [{"custom_id": item["id"], "params": item["body"]} for item in items]}
    if provider == "gemini":
        requests_list = [{"request": item["body"], "metadata": {"key": item["id"]}} for item in items]
        return {"batch": {"displayName": title, "inputConfig": {"requests": {"requests": requests_list}}}}
    raise ValueError("Unsupported batch provider")


def submit_batch(model, payload, title):
    if model["provider"] == "gemini":
        route = "/models/" + model["model_id"] + ":batchGenerateContent"
    else:
        route = "/v1/messages/batches" if model["provider"] == "anthropic" else "/batches"
    reply = http(model, "POST", route, json=payload).json()
    if not isinstance(reply, dict):
        raise ResponseError("Invalid batch submission response")
    if reply.get("error"):
        raise ResponseError(provider_reason(reply["error"]))
    rid = reply.get("id") or reply.get("name")
    if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", rid):
        raise ResponseError("Missing remote batch ID")
    return reply


def file_rows(response):
    try:
        rows = [json.loads(line) for line in response.content.decode("utf-8").splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ResponseError("Invalid batch JSONL data") from None
    if not all(isinstance(row, dict) for row in rows):
        raise ResponseError("Invalid batch result item")
    return rows


def fetch_batch(job):
    model, rid = job["model"], job["remote_id"]
    if model["provider"] == "gemini":
        remote = http(model, "GET", "/" + rid.lstrip("/")).json()
        return inline_results(remote, job["task_ids"])
    if model["provider"] == "anthropic":
        route = "/v1/messages/batches/" + rid
        state = http(model, "GET", route).json()
        if isinstance(state, dict) and state.get("error"):
            raise ResponseError(provider_reason(state["error"]))
        if not isinstance(state, dict) or not state.get("processing_status"):
            raise ResponseError("Missing Anthropic batch status")
        if state["processing_status"] != "ended":
            return None
        return file_rows(http(model, "GET", route + "/results"))
    remote = http(model, "GET", "/batches/" + rid).json()
    if isinstance(remote, dict) and remote.get("error") and not remote.get("status"):
        raise ResponseError(provider_reason(remote["error"]))
    if not isinstance(remote, dict) or not remote.get("status"):
        raise ResponseError("Missing batch status")
    status = remote["status"]
    if status not in ("completed", "failed", "expired", "cancelled"):
        return None
    rows = []
    for key in ("output_file_id", "error_file_id"):
        if remote.get(key):
            rows.extend(file_rows(http(model, "GET", "/files/" + remote[key] + "/content")))
    errors = remote.get("errors") or remote.get("error")
    if status != "completed" or errors:
        received = {row.get("custom_id") for row in rows}
        rows.extend({"custom_id": tid, "batch_status": status, "error": errors or status}
                    for tid in job["task_ids"] if tid not in received)
    return rows


def batch_response(model, row):
    if row is None:
        return None, "Missing result in completed batch"
    if not isinstance(row, dict):
        return None, "Invalid batch result"
    status = None
    error = row.get("error")
    response = row.get("response")
    if model["provider"] == "anthropic":
        result = row.get("result")
        if isinstance(result, dict):
            error = error or result.get("error") or result.get("type")
            if result.get("type") == "succeeded":
                response = result.get("message")
                error = row.get("error")
    elif model["provider"] == "openai_compatible" and isinstance(response, dict):
        status = response.get("status_code")
        response = response.get("body")
        if status != 200:
            error = error or response or "Provider error"
    if isinstance(response, dict) and response.get("error"):
        error = error or response["error"]
    if not error and isinstance(response, dict):
        return response, ""
    if not error:
        return None, "Empty batch result"
    state = row.get("batch_status")
    prefix = f"Batch {state}" if state in ("failed", "expired", "cancelled") else "Batch request failed"
    return None, f"{prefix}: {provider_reason(error, status)}"

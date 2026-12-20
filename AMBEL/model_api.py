"""Request formats, transport, and response parsing for all five providers."""
import copy
import json
import os
import requests
import config as C
from storage import read, compact

class HTTPFailure(RuntimeError):
    def __init__(self, code, message):
        self.status_code = code
        super().__init__(f'HTTP {code}: {message}')


def models():
    registry = read(C.MODEL_REGISTRY)['models']
    by = {m['name']: m for m in registry}
    if len(by) != len(registry) or len(set(C.SELECTED_MODELS)) != len(C.SELECTED_MODELS):
        raise ValueError('Duplicate model selection or registration')
    if not C.SELECTED_MODELS:
        raise ValueError("Select at least one model")
    out = {}
    for name in C.SELECTED_MODELS:
        m = copy.deepcopy(by[name])
        m['max_output_tokens'] = C.MAX_OUTPUT_TOKENS
        required = 'synchronous' if name.startswith(('deepseek', 'qwen')) else 'batch'
        if m['api_mode'] != required:
            raise ValueError('Unexpected API mode for ' + name)
        if not 0 < m['max_output_tokens'] < m['context_tokens']:
            raise ValueError('Invalid output budget for the context window')
        out[name] = m
    return out


def sanitize(error):
    text = str(error)
    for m in read(C.MODEL_REGISTRY)['models']:
        key = os.environ.get(m['api_key_env'], '')
        if key:
            text = text.replace(key, '[REDACTED]')
    return text[:4000]


def http(m, method, path, **kw):
    if not path.startswith('/') or '://' in path:
        raise ValueError('Expected a provider-relative URL')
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
        raise HTTPFailure(r.status_code, sanitize(r.text))
    return r


def body(m, prompt, schema):
    """Use one semantic prompt and schema with each provider's request envelope."""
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


def decode(m, raw):
    if not isinstance(raw, dict):
        raise ValueError('Expected a JSON response object')
    provider = m['provider']
    if provider == 'openai_compatible':
        choice = raw['choices'][0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError('Incomplete response: ' + str(choice.get('finish_reason')))
        text = choice['message']['content']
    elif provider == 'anthropic':
        if raw.get('stop_reason') != 'end_turn':
            raise ValueError('Incomplete response: ' + str(raw.get('stop_reason')))
        text = ''.join(x.get('text', '') for x in raw.get('content', []) if x.get('type') == 'text')
    else:
        choice = raw['candidates'][0]
        if choice.get('finishReason') != 'STOP':
            raise ValueError('Incomplete response: ' + str(choice.get('finishReason')))
        text = ''.join(x.get('text', '') for x in choice['content']['parts'] if not x.get('thought'))
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Empty model response')
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    return json.loads(text)


def inline_results(remote, task_ids):
    """Unwrap only complete inline Gemini jobs and retain request identity."""
    state = (remote.get("metadata") or {}).get("state") or remote.get("state", "")
    if remote.get("error") or state.endswith(("_FAILED", "_CANCELLED", "_EXPIRED")):
        return [{"key": k, "error": remote.get("error") or state} for k in task_ids]
    if not (remote.get("done") or state.endswith("_SUCCEEDED")):
        return None
    output = remote.get("response") or remote.get("dest") or {}
    rows = output.get("inlinedResponses", output.get("inlined_responses"))
    if isinstance(rows, dict):
        rows = rows.get("inlinedResponses", rows.get("inlined_responses"))
    if not isinstance(rows, list):
        raise ValueError("Expected Gemini inline batch results")
    # Inline results follow input order when no metadata is returned.
    if len(rows) == len(task_ids) and all(not ((row.get("metadata") or {}).get("key") or row.get("key"))
                                          for row in rows):
        rows = [dict(row, key=key) for row, key in zip(rows, task_ids)]
    return rows


def check_environment(selected):
    missing = [m["api_key_env"] for m in selected.values() if not os.environ.get(m["api_key_env"])]
    if missing:
        raise ValueError("Missing API keys: " + ", ".join(missing))


def prepare_batch(model, items, title):
    """Prepare the provider payload before recording a submission attempt."""
    provider = model["provider"]
    if provider == "openai_compatible":
        url = "/v1/chat/completions"
        lines = (compact({"custom_id": item["id"], "method": "POST", "url": url,
                          "body": item["body"]}) for item in items)
        data = ("\n".join(lines) + "\n").encode()
        uploaded = http(model, "POST", "/files", data={"purpose": "batch"},
                        files={"file": (title + ".jsonl", data, "application/jsonl")}).json()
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
    return http(model, "POST", route, json=payload).json()


def fetch_batch(job):
    """Return None while running, otherwise a list of keyed result rows."""
    model, rid = job["model"], job["remote_id"]
    if model["provider"] == "gemini":
        remote = http(model, "GET", "/" + rid.lstrip("/")).json()
        return inline_results(remote, job["task_ids"])
    if model["provider"] == "anthropic":
        route = "/v1/messages/batches/" + rid
        if http(model, "GET", route).json().get("processing_status") != "ended":
            return None
        data = http(model, "GET", route + "/results").content.decode("utf-8")
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    remote = http(model, "GET", "/batches/" + rid).json()
    if remote.get("status") not in ("completed", "failed", "expired", "cancelled"):
        return None
    rows = []
    for key in ("output_file_id", "error_file_id"):
        if remote.get(key):
            data = http(model, "GET", "/files/" + remote[key] + "/content").content.decode("utf-8")
            rows.extend(json.loads(line) for line in data.splitlines() if line.strip())
    return rows


def batch_response(model, row):
    if row is None:
        return None, "Missing result in completed batch"
    if model["provider"] == "anthropic":
        result = row.get("result") or {}
        raw = result.get("message") if result.get("type") == "succeeded" else None
    elif model["provider"] == "gemini":
        raw = row.get("response")
    else:
        result = row.get("response") or {}
        raw = result.get("body") if result.get("status_code") == 200 else None
    return raw, "" if raw is not None else sanitize(compact(row.get("error") or row))

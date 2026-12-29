import argparse
import time
import uuid
from collections import defaultdict
from pathlib import Path

import jsonschema

import config as C
import model_api as API
from prompts import app_prompt, bcu_prompt
from redaction import check_outgoing
from storage import compact, digest, lock, now, read, write
from token_budget import estimate, fits
from input_organization import SCENARIOS

SCHEMA = read(C.ROOT / "output_schema.json")
VALIDATOR = jsonschema.validators.validator_for(SCHEMA)(SCHEMA)


def validate_output(task, parsed):
    VALIDATOR.validate(parsed)
    allowed = set(task["allowed_ids"])
    key = set(parsed["key_evidence"])
    if len(key) != len(parsed["key_evidence"]) or key - allowed:
        raise API.ResponseError("Duplicate or invisible key evidence ID")
    claims = parsed["behavior_claims"]
    if not claims and parsed["judgment"]["label"] != "insufficient":
        raise API.ResponseError("A definitive judgment requires a supported behavior claim")
    if len({c["claim_id"] for c in claims}) != len(claims):
        raise API.ResponseError("Duplicate claim ID")
    for claim in claims:
        if (not claim["text"].strip() or not claim["claim_id"].strip()
                or not claim["evidence_ids"] or set(claim["evidence_ids"]) - allowed):
            raise API.ResponseError("Empty claim or invalid evidence ID")
    if not parsed["explanation"]:
        raise API.ResponseError("Expected an explanation or a statement of insufficient evidence")
    for i, step in enumerate(parsed["explanation"], 1):
        if step["step"] != i or not step["statement"].strip():
            raise API.ResponseError("Expected consecutive, nonempty explanation steps")
        if set(step["evidence_ids"]) - key:
            raise API.ResponseError("Explanation citations must belong to key evidence")
        if not step["evidence_ids"] and parsed["judgment"]["label"] != "insufficient":
            raise API.ResponseError("A definitive judgment requires cited support for each step")


def load_inputs():
    path = C.OUTPUT_ROOT / "prepared" / "conditions.json"
    if not path.exists():
        raise FileNotFoundError("Run 01_prepare_inputs.py first.")
    rows = read(path)
    if not rows or not any(row["scenario"] == "FULL_O3" for row in rows):
        raise API.ResponseError("Missing FULL_O3 inputs")
    actual = defaultdict(set)
    expected = {}
    evidence, aligned = {}, {}
    for row in rows:
        key = (row["app_id"], row["bcu_id"])
        if row["scenario"] in actual[key] or row["scenario"] not in SCENARIOS:
            raise API.ResponseError("Duplicated or unknown input condition")
        condition = row["scenario"]
        if row["condition_id"] != digest([row["bcu_id"], condition, row["input_hash"]])[:32]:
            raise API.ResponseError("Invalid condition identity")
        if condition.startswith("FULL_"):
            if evidence.setdefault(key, row["base_hash"]) != row["base_hash"]:
                raise API.ResponseError("The organization conditions contain different evidence")
            if condition != "FULL_O1":
                value = row.get("alignment_hash")
                if not value or aligned.setdefault(key, value) != value:
                    raise API.ResponseError("Missing or inconsistent entity alignment. Prepare fresh inputs.")
        actual[key].add(condition)
        if row["scenario"] == "FULL_O3":
            if row.get("has_explicit_relations") is not True:
                raise API.ResponseError("FULL_O3 requires explicit relations. Prepare fresh inputs.")
            expected[key] = set(row["conditions"])
            if any(s.startswith("FULL_") and s not in expected[key] for s in C.SCENARIOS):
                raise API.ResponseError("Missing a full-evidence organization")
            if set(row["requested"]) != set(C.SCENARIOS):
                raise API.ResponseError("Selected conditions differ from the input preparation settings.")
    if actual != expected:
        raise API.ResponseError("Incomplete condition set. Run 01_prepare_inputs.py with the selected scenarios.")
    return rows


def make_task(model, prompt, allowed, **details):
    limit = C.APP_INPUT_TOKEN_BUDGET if details["level"] == "application" else model["context_tokens"]
    tokens, ok = fits(prompt, model, limit, C.TOKEN_SAFETY_FACTOR)
    if not ok:
        raise API.ResponseError(f"Complete request exceeds the input budget ({tokens} estimated tokens)")
    task = dict(details, model=model["name"], model_config=model, allowed_ids=sorted(allowed),
                prompt_hash=digest(prompt), model_hash=digest(model), estimated_input_tokens=tokens)
    task["task_id"] = digest(task)[:40]
    if task["level"] == "application":
        task["prompt"] = prompt
    return task


def task_prompt(task):
    if task["level"] == "application":
        prompt = task["prompt"]
    else:
        path = C.OUTPUT_ROOT / "prepared" / "inputs" / (task["condition_id"] + ".json")
        stored = read(path)
        if sorted(stored["allowed_ids"]) != task["allowed_ids"]:
            raise API.ResponseError("The prepared evidence identifiers have changed")
        prompt = stored["prompt"]
    if digest(prompt) != task["prompt_hash"]:
        raise API.ResponseError("The prepared prompt has changed")
    return prompt


def result_for(task):
    path = C.OUTPUT_ROOT / "task_results" / (task["task_id"] + ".json")
    if not path.exists():
        return None
    result = read(path)
    if result.get("record_hash") != digest({k: v for k, v in result.items() if k != "record_hash"}):
        raise API.ResponseError("Result integrity check failed")
    if any(result[k] != task[k] for k in ("task_id", "prompt_hash", "model_hash")):
        raise API.ResponseError("The result does not match its task")
    return result


def write_final(path, result, **metadata):
    final = dict(result, **metadata)
    final["task_result_hash"] = final.pop("record_hash")
    final["record_hash"] = digest(final)
    if not path.exists() or read(path) != final:
        write(path, final)


def split_cards(cards, model):
    if not cards:
        raise API.ResponseError("No BCU reports to aggregate")
    if fits(app_prompt(cards), model, C.APP_INPUT_TOKEN_BUDGET, C.TOKEN_SAFETY_FACTOR)[1]:
        return [cards]
    groups = []
    start = 0
    while start < len(cards):
        low, high = start, len(cards)
        while low < high:
            end = (low + high + 1) // 2
            prompt = app_prompt(cards[start:end], intermediate=True)
            if fits(prompt, model, C.APP_INPUT_TOKEN_BUDGET, C.TOKEN_SAFETY_FACTOR)[1]:
                low = end
            else:
                high = end - 1
        if low == start:
            raise API.ResponseError("A single intact report exceeds the application input budget")
        groups.append(cards[start:low])
        start = low
    if len(groups) == 1:
        raise API.ResponseError("The final application prompt exceeds the input budget")
    return groups


def application_tasks(model, app, scenario, selected, results):
    condition_ids = [row["condition_id"] for row in selected]
    case_id = digest([app, scenario, model["name"], condition_ids])[:32]
    cards = [{"source_bcu_ids": [row["bcu_alias"]], "analysis": result["parsed"]}
             for row, result in zip(selected, results)]
    depth = 0
    while True:
        groups = split_cards(cards, model)
        pending, next_cards = [], []
        failed = False
        for number, group in enumerate(groups):
            lineage = sorted({b for card in group for b in card["source_bcu_ids"]})
            task = make_task(model, app_prompt(group, intermediate=len(groups) > 1), lineage, level="application",
                             app_id=app, scenario=scenario, case_id=case_id,
                             depth=depth, group=number, source_bcu_ids=lineage,
                             is_final=len(groups) == 1)
            result = result_for(task)
            if result is None:
                pending.append(task)
            elif not result["success"]:
                failed = True
            elif len(groups) == 1:
                write_final(C.OUTPUT_ROOT / "finals" / "application" / model["name"] / (case_id + ".json"),
                            result, source_bcu_ids=lineage, condition_ids=condition_ids,
                            aggregation_depth=depth + 1)
                return [], {"case_id": case_id, "status": "complete", "depth": depth + 1}
            else:
                next_cards.append({"source_bcu_ids": lineage, "analysis": result["parsed"]})
        if pending or failed:
            return pending, {"case_id": case_id, "status": "failed" if failed else "ready", "depth": depth}
        if (len(next_cards) >= len(cards) and
                estimate(app_prompt(next_cards), 1.0) >= estimate(app_prompt(cards), 1.0)):
            raise API.ResponseError("Aggregation did not converge with complete reports")
        cards = next_cards
        depth += 1


def select_members(members, scenario, by_condition):
    selected = []
    changed = False
    for original in members:
        row = by_condition.get((original["bcu_id"], scenario))
        if row is None:
            if scenario.startswith("FULL_") or scenario in original["conditions"]:
                raise API.ResponseError("Missing required input for an eligible BCU")
            row = original
        else:
            changed = True
        selected.append(row)
    return selected if changed else []


def frontier(rows, models, level, paused=None):
    paused = {} if paused is None else paused
    ready, status, plan = defaultdict(list), [], []
    held = held_ids()
    template = bcu_prompt({})
    prefix = template["user"].split("[BCU]\n", 1)[0] + "[BCU]\n"
    apps = defaultdict(list)
    for row in rows:
        apps[row["app_id"]].append(row)

    def register(task):
        if task["task_id"] in held:
            return "pending_remote_or_unknown"
        name = task["model"]
        if name in paused:
            return "paused"
        if len(ready[name]) < C.MAX_NEW_TASKS_PER_MODEL_PER_CYCLE:
            ready[name].append(task)
        summary = {key: task[key] for key in ("task_id", "level", "model", "scenario", "estimated_input_tokens")}
        plan.append(dict(summary, model_id=models[name]["model_id"], api_mode=models[name]["api_mode"],
                         max_output_tokens=C.MAX_OUTPUT_TOKENS))
        return "ready"

    for app, app_rows in sorted(apps.items()):
        results = {}
        by_condition = {(row["bcu_id"], row["scenario"]): row for row in app_rows}
        for row in app_rows:
            cid = row["condition_id"]
            stored = read(C.OUTPUT_ROOT / "prepared" / "inputs" / (cid + ".json"))
            if (digest(stored) != row["input_hash"] or stored["prompt"]["system"] != template["system"]
                    or not stored["prompt"]["user"].startswith(prefix)):
                raise API.ResponseError(f"Prepared input or output format changed: {cid}")
            for name, model in models.items():
                info = dict(level="bcu", model=name, app_id=app, condition_id=cid, scenario=row["scenario"])
                try:
                    task = make_task(model, stored["prompt"], stored["allowed_ids"],
                                     level="bcu", app_id=app, condition_id=cid, scenario=row["scenario"],
                                     bcu_id=row["bcu_id"], bcu_alias=row["bcu_alias"])
                    result = result_for(task)
                    if result and result["success"]:
                        results[name, cid] = result
                        final_path = C.OUTPUT_ROOT / "finals" / "bcu" / name / (cid + ".json")
                        write_final(final_path, result, bcu_id=row["bcu_id"], bcu_alias=row["bcu_alias"])
                        state = "complete"
                    elif result:
                        state = "failed"
                    elif level != "application":
                        state = register(task)
                    else:
                        state = "waiting_for_bcu"
                    if level != "application":
                        status.append(dict(info, task_id=task["task_id"], status=state))
                except (ValueError, OSError) as exc:
                    status.append(dict(info, status="blocked", error=API.sanitize(exc)))
        if level == "bcu":
            continue
        members = sorted((r for r in app_rows if r["scenario"] == "FULL_O3"), key=lambda r: r["bcu_id"])
        for scenario in C.SCENARIOS:
            selected = select_members(members, scenario, by_condition)
            for name, model in models.items():
                info = dict(level="application", model=name, app_id=app, scenario=scenario)
                if not selected:
                    status.append(dict(info, status="not_applicable"))
                    continue
                reports = [results.get((name, r["condition_id"])) for r in selected]
                if any(r is None for r in reports):
                    status.append(dict(info, status="waiting_for_bcu"))
                    continue
                try:
                    tasks, state = application_tasks(model, app, scenario, selected, reports)
                    states = [register(t) for t in tasks]
                    if states and "ready" not in states and state["status"] != "failed":
                        state["status"] = "paused" if "paused" in states else "pending_remote_or_unknown"
                    status.append(dict(info, **state))
                except (ValueError, OSError) as exc:
                    status.append(dict(info, status="blocked", error=API.sanitize(exc)))
    for item in status:
        if item["status"] == "paused":
            item["error"] = paused[item["model"]]
    write(C.OUTPUT_ROOT / "run_status.json", status)
    write(C.OUTPUT_ROOT / "current_plan.json", plan)
    return ready, status


def finish(task, raw=None, error='', transport='synchronous', tag=None):
    tid = task['task_id']
    tag = tag or uuid.uuid4().hex
    record = {k: task[k] for k in ('task_id', 'model', 'level', 'app_id', 'scenario', 'prompt_hash', 'model_hash')}
    usage = raw.get("usage", raw.get("usageMetadata")) if isinstance(raw, dict) else None
    counts = {key: value for key, value in usage.items() if isinstance(value, int)} if isinstance(usage, dict) else None
    record.update(time=now(), success=False, transport=transport,
                  error=API.sanitize(error) if error else "Empty provider response",
                  model_id=task["model_config"]["model_id"], usage=counts)
    if raw is not None:
        try:
            parsed = API.decode(task['model_config'], raw)
            validate_output(task, parsed)
            try:
                check_outgoing({"system": "", "user": compact(parsed)})
            except ValueError:
                raise API.ResponseError("Sensitive or invalid content in model output") from None
            record.update(success=True, parsed=parsed, error='')
        except Exception as e:
            record['error'] = API.sanitize(e)
    record['record_hash'] = digest(record)
    attempt = {"record": record}
    if C.SAVE_RAW_RESPONSES:
        attempt["raw_response"] = raw
    write(C.OUTPUT_ROOT / "attempts" / tid / (tag + ".json"), attempt)
    old = result_for(task)
    if not old or not old.get('success'):
        write(C.OUTPUT_ROOT / 'task_results' / (tid + '.json'), record)
    if record['success'] and task['level'] == 'bcu':
        write_final(C.OUTPUT_ROOT / 'finals' / 'bcu' / task['model'] / (task['condition_id'] + '.json'), record, bcu_id=task['bcu_id'], bcu_alias=task['bcu_alias'])
    print('RESULT', task['model'], task['level'], task['scenario'], tid[:10], 'OK' if record['success'] else record['error'], flush=True)
    return record


def jobs():
    return [(p, read(p)) for p in sorted((C.OUTPUT_ROOT / 'jobs').glob('*.json'))]


def held_ids():
    held = {tid for _, j in jobs() if j['state'] in ('preparing', 'submitting', 'submission_unknown', 'submitted', 'result_saved') for tid in j['task_ids']}
    for p in (C.OUTPUT_ROOT / 'sync_intents').glob('*.json'):
        if read(p)['state'] == 'unknown':
            held.add(p.stem)
    return held


def sync_one(task):
    tid = task["task_id"]
    model = task["model_config"]
    path = C.OUTPUT_ROOT / "sync_intents" / (tid + ".json")
    payload = API.body(model, task_prompt(task), SCHEMA)
    write(path, {"state": "unknown", "task_id": tid, "time": now()})
    try:
        response = API.http(model, "POST", API.endpoint(model), json=payload)
    except Exception as exc:
        code = getattr(exc, "status_code", None)
        rejected = isinstance(code, int) and 400 <= code < 500 and code not in (408, 409)
        error = API.sanitize(exc)
        finish(task, error=error)
        write(path, {"state": "failed" if rejected else "unknown", "task_id": tid, "error": error})
        return error
    try:
        raw = response.json()
    except ValueError:
        result = finish(task, error="Invalid JSON response")
    else:
        result = finish(task, raw)
    write(path, {"state": "complete" if result["success"] else "failed", "task_id": tid})
    return result["error"]


def submit_group(tasks):
    model = tasks[0]["model_config"]
    title = "ambel_" + uuid.uuid4().hex
    path = C.OUTPUT_ROOT / "jobs" / (title + ".json")
    job = dict(local_id=title, model=model, task_ids=[t["task_id"] for t in tasks],
               state="preparing", remote_id="", time=now())
    write(path, job)
    try:
        items = [{"id": t["task_id"], "body": API.body(model, task_prompt(t), SCHEMA)} for t in tasks]
        payload = API.prepare_batch(model, items, title)
        job["state"] = "submitting"
        write(path, job)
        reply = API.submit_batch(model, payload, title)
        remote_id = reply.get("id") or reply.get("name")
        if not isinstance(remote_id, str) or not remote_id.strip():
            raise API.ResponseError("Missing remote batch ID")
        job.update(state="submitted", remote_id=remote_id)
        write(path, job)
        print("BATCH_SUBMITTED", model["name"], remote_id, flush=True)
    except Exception as exc:
        code = getattr(exc, "status_code", getattr(exc, "code", None))
        rejected = isinstance(code, int) and 400 <= code < 500 and code not in (408, 409)
        unknown = job["state"] != "preparing" and not rejected
        job.update(state="submission_unknown" if unknown else "failed", error=API.sanitize(exc))
        write(path, job)
        if not unknown:
            for task in tasks:
                finish(task, error=job["error"], transport="batch", tag=title)
        print("BATCH_ERROR", model["name"], job["state"], job["error"], flush=True)
        return job["error"]
    return ""


def pause_on_error(paused, name, error):
    if not API.should_pause(error):
        return False
    if name not in paused:
        paused[name] = error
        print("MODEL_PAUSED", name, error, flush=True)
    return True


def collect(paused=None):
    paused = {} if paused is None else paused
    for path, job in jobs():
        name = job["model"]["name"]
        if name not in C.SELECTED_MODELS or name in paused:
            continue
        if job["state"] not in ("submitted", "result_saved"):
            continue
        cache = C.OUTPUT_ROOT / "job_results" / (job["local_id"] + ".json")
        try:
            rows = read(cache) if cache.exists() else API.fetch_batch(job)
            if rows is None:
                continue
            if C.SAVE_RAW_RESPONSES:
                write(cache, rows)
                job["state"] = "result_saved"
                write(path, job)
            mapped = {}
            for row in rows:
                key = row.get("custom_id") or (row.get("metadata") or {}).get("key") or row.get("key")
                if key is None or key in mapped:
                    raise API.ResponseError("Missing or duplicate batch result ID")
                mapped[key] = row
            if set(mapped) - set(job["task_ids"]):
                raise API.ResponseError("Unrecognized task in batch response")
            for tid in job["task_ids"]:
                task = read(C.OUTPUT_ROOT / "tasks" / (tid + ".json"))
                if task["task_id"] != tid or task["model_config"] != job["model"]:
                    raise API.ResponseError("Batch request identity mismatch")
                previous = result_for(task)
                if previous and previous["success"]:
                    continue
                raw, error = API.batch_response(job["model"], mapped.get(tid))
                result = finish(task, raw, error, "batch", job["local_id"])
                pause_on_error(paused, name, result["error"])
            job["state"] = "collected"
            job.pop("read_error", None)
            write(path, job)
        except Exception as exc:
            job["read_error"] = API.sanitize(exc)
            write(path, job)
            pause_on_error(paused, name, job["read_error"])
            print("COLLECT_DEFERRED", name, job["read_error"], flush=True)


def reconcile():
    if C.RECONCILE_JOB_ID:
        if Path(C.RECONCILE_JOB_ID).name != C.RECONCILE_JOB_ID:
            raise API.ResponseError('Use the local job ID without a path')
        p = C.OUTPUT_ROOT / 'jobs' / (C.RECONCILE_JOB_ID + '.json')
        j = read(p)
        if j["model"]["name"] not in C.SELECTED_MODELS:
            raise API.ResponseError("Select the model that owns the batch before reconciliation")
        if j['state'] not in ('preparing', 'submitting', 'submission_unknown'):
            raise API.ResponseError('Only pending submissions can be reconciled')
        if C.RECONCILE_REMOTE_ID:
            j.update(state='submitted', remote_id=C.RECONCILE_REMOTE_ID)
        elif C.CONFIRM_NO_REMOTE_JOB:
            j['state'] = 'released'
        else:
            raise API.ResponseError('Verify the remote job ID or confirm that no job was created')
        write(p, j)
    for tid in C.RELEASE_UNKNOWN_SYNC_TASKS:
        if len(tid) != 40 or any(x not in '0123456789abcdef' for x in tid):
            raise API.ResponseError('Invalid task ID')
        p = C.OUTPUT_ROOT / 'sync_intents' / (tid + '.json')
        x = read(p)
        if read(C.OUTPUT_ROOT / "tasks" / (tid + ".json"))["model"] not in C.SELECTED_MODELS:
            raise API.ResponseError("Select the model that owns the request before reconciliation")
        if x["state"] != "unknown":
            raise API.ResponseError("Only unresolved synchronous submissions can be released")
        write(C.OUTPUT_ROOT / 'retry_history' / (tid + '_unknown.json'), x)
        p.unlink()


def retry_failed(level):
    held = held_ids()
    for p in (C.OUTPUT_ROOT / 'task_results').glob('*.json'):
        r = read(p)
        if r["model"] not in C.SELECTED_MODELS:
            continue
        if r['success'] or r['task_id'] in held or (level != 'all' and r['level'] != level):
            continue
        if len(list((C.OUTPUT_ROOT / 'attempts' / r['task_id']).glob('*.json'))) >= C.MAX_ATTEMPTS:
            continue
        target = C.OUTPUT_ROOT / 'retry_history' / (p.stem + '_' + uuid.uuid4().hex + '.json')
        write(target, r)
        p.unlink()
    print('Released eligible failures. Successful and unresolved tasks are retained.')


def dispatch(ready, paused=None):
    paused = {} if paused is None else paused
    for name, group in ready.items():
        if not group or name in paused:
            continue
        model = group[0]["model_config"]
        chunk, size, tokens = [], 0, 0
        for task in group:
            write(C.OUTPUT_ROOT / "tasks" / (task["task_id"] + ".json"), task)
            if model["api_mode"] == "synchronous":
                if pause_on_error(paused, name, sync_one(task)):
                    break
                continue
            payload = API.body(model, task_prompt(task), SCHEMA)
            nb = len(compact(payload).encode()) + 256
            nt = task["estimated_input_tokens"]
            if nb > C.BATCH_MAX_BYTES or nt > C.BATCH_MAX_INPUT_TOKENS:
                finish(task, error="Single request exceeds batch limit", transport="batch")
                continue
            if chunk and (len(chunk) >= C.BATCH_MAX_REQUESTS or size + nb > C.BATCH_MAX_BYTES
                          or tokens + nt > C.BATCH_MAX_INPUT_TOKENS):
                if pause_on_error(paused, name, submit_group(chunk)):
                    break
                chunk, size, tokens = [], 0, 0
            chunk.append(task)
            size += nb
            tokens += nt
        if chunk and name not in paused:
            pause_on_error(paused, name, submit_group(chunk))


def check_run_settings(models, persist=False):
    for name, model in models.items():
        path = C.OUTPUT_ROOT / "settings" / (name + ".json")
        settings = dict(model=model, budget=C.APP_INPUT_TOKEN_BUDGET, safety=C.TOKEN_SAFETY_FACTOR,
                        application_prompt=digest([app_prompt([]), app_prompt([], intermediate=True)]))
        if path.exists():
            if read(path) != settings:
                raise API.ResponseError(f"Changed settings for {name}. Use a new OUTPUT_ROOT.")
        elif persist:
            write(path, settings)


def main():
    parser = argparse.ArgumentParser(description="Analyze BCUs and aggregate each model's reports by application.")
    parser.add_argument("--action", choices=("plan", "work", "collect", "status", "retry"), default=C.ACTION)
    parser.add_argument("--level", choices=("all", "bcu", "application"), default=C.LEVEL)
    args = parser.parse_args()
    if args.action == "work" and not C.EXECUTE_API:
        raise API.ResponseError("Set EXECUTE_API=True to submit requests. Use plan for an offline preview.")
    with lock(C.OUTPUT_ROOT):
        if args.action == "retry":
            reconcile()
            retry_failed(args.level)
            return
        rows = load_inputs()
        models = API.models()
        if args.action == "work":
            API.check_environment(models)
        check_run_settings(models, persist=args.action == "work")
        paused = {}
        for _ in range(C.MAX_WORK_CYCLES if args.action == "work" else 1):
            if args.action in ("collect", "work"):
                collect(paused)
            ready, status = frontier(rows, models, args.level, paused)
            print("Saved run_status.json and current_plan.json.", flush=True)
            if args.action != "work":
                return
            if ready:
                dispatch(ready, paused)
            active = any(j["state"] in ("submitted", "result_saved") and
                         j["model"]["name"] in models and j["model"]["name"] not in paused
                         for _, j in jobs())
            if not ready and not active:
                complete = all(s["status"] in ("complete", "not_applicable") for s in status)
                if paused:
                    raise RuntimeError("Check model IDs and credentials for: " + ", ".join(sorted(paused)))
                if not complete:
                    raise RuntimeError("Unresolved tasks. Inspect run_status.json, jobs and sync_intents.")
                print("FINISHED")
                return
            if active and not ready:
                time.sleep(C.POLL_SECONDS)
        frontier(rows, models, args.level, paused)
        if paused:
            raise RuntimeError("Check model IDs and credentials for: " + ", ".join(sorted(paused)))
        print("Work window ended. Run work again to resume.")


if __name__ == "__main__":
    main()

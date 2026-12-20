"""Read evidence and explicit links from completed BCUs. Never infer missing edges."""

from collections import Counter

from dataset import COMPONENT, NETWORK, STATIC, applications
from redaction import RedactionContext, redact_code_literals, redact_structured_value
from storage import digest

BASE = {"context", "decompiled", "dalvik", "runtime", "network"}
LINKS = {"relation", "runtime_relation", "hybrid_relation", "dual_relation", "network_relation"}
PRIVATE_KEYS = {
    "label", "ground_truth", "judgment", "judgement", "reference_label", "app_id", "bcu_id",
    "source_path", "file_path", "source_file", "apk_sha256", "apk", "apk_file", "graph_event_id",
    "entity_id", "entity_ids", "relation_id", "relation_ids", "atom_id", "citation_ids",
    "evidence_id", "evidence_ids", "method_id", "node_id", "relations", "edges", "outgoing_relations",
    "event_id", "anchor_id", "source_id", "target_id", "source_entity_id", "target_entity_id",
    "source_node_id", "target_node_id", "parent_id", "incoming_relations", "edge_id", "edge_ids",
    "class_label", "malware_family", "annotation", "reference", "reference_facts", "prediction",
    "rule_id", "tier", "tier_reason_codes", "disposition", "uncertainties", "claim_guardrail",
}
FIELD_GROUPS = {
    "decompiled": {"source_code", "decompiled_code"},
    "dalvik": {"dalvik", "davik_data", "dalvik_data", "smali"},
    "runtime": {"instance", "instance_hash", "runtime", "dynamic", "runtime_stack", "depth",
                "runtime_matched", "runtime_stack_depth", "event_timestamp_ms", "event_ts_ms",
                "occurrence_count", "raw_stack_line", "matched"},
    "network": {"requests", "network_evidence", "dest_ip", "dest_port", "record_groups",
                "flow_reconstruction", "sequence_summary", "destination"},
}
CONSTRAINTS = [
    "Static reachability alone does not establish execution.",
    "Stack adjacency alone does not establish call direction.",
    "Membership alone does not establish causality or a data flow.",
]


def public_value(value):
    """Strip local metadata even when nested inside an evidence value."""
    if isinstance(value, list):
        return [public_value(v) for v in value]
    if isinstance(value, dict):
        keys = {k.lower() for k in value}
        if {"source", "target"} <= keys or {"from", "to", "type"} <= keys:
            raise ValueError("Store links separately from evidence attributes")
        return {k: public_value(v) for k, v in value.items() if k.lower() not in PRIVATE_KEYS}
    return value


def present(value):
    return value not in (None, "", [], {}) and (not isinstance(value, str) or bool(value.strip()))


def provenance_name(item):
    if isinstance(item, dict):
        item = item.get("source", item.get("type", ""))
    return str(item).lower()


def relation_category(edge, kind, declared=None):
    sources = edge.get("provenance", [])
    if not isinstance(sources, list):
        sources = [sources]
    origins = {provenance_name(v) for v in sources}
    if "hybrid" in origins or {"runtime", "network"} <= origins:
        return "hybrid_relation"
    if "network" in origins:
        return "network_relation"
    if "runtime" in origins:
        return "dual_relation" if "static" in origins else "runtime_relation"
    if "static" in origins or kind == STATIC:
        return "relation"
    if declared in LINKS:
        return declared
    raise ValueError("A dynamic BCU link needs provenance or an explicit relation category")


def frame_fields(record, kind, redactor):
    """Read an exported method sequence with its stored, addressable relation endpoints."""
    frames = record["source_info_sequence"]
    if not isinstance(frames, list) or any(not isinstance(f, dict) for f in frames):
        raise ValueError("Invalid source_info_sequence")
    if not record.get("relations"):
        raise ValueError("Missing explicit relations. Supply the relation-bearing BCU export.")
    anchor = record.get("anchor_id") or record.get("event_id") or "BCU-ANCHOR"
    scope = [(anchor, "behavior_anchor")]
    fields = []

    def add(node, group, name, value):
        if present(value):
            fields.append((node, group, name, value, None))

    if kind != STATIC:
        add(anchor, "runtime", "event_timestamp_ms", record.get("event_ts_ms"))
        if record.get("instance_hash") is not None:
            add(anchor, "runtime", "instance", redactor.token("instance", record["instance_hash"]))
    if kind == NETWORK:
        for key in ("target", "dest_ip", "dest_port", "requests", "network_evidence"):
            value = record.get(key)
            if present(value):
                add(anchor, "network", key, redact_structured_value(value, redactor, Counter()))
    elif kind == COMPONENT:
        for key in ("component_type", "component_class", "method"):
            add(anchor, "context", key, record.get(key))
        manifest = record.get("manifest_info")
        if isinstance(manifest, dict):
            permitted = ("type", "exported", "permission", "intent_filters", "declaration")
            context = {k: manifest[k] for k in permitted if k in manifest}
            add(anchor, "context", "manifest", redact_structured_value(context, redactor, Counter()))
    else:
        for name in ("entry", "terminal"):
            add(anchor, "context", name, record.get(name))

    for frame in frames:
        node = frame.get("entity_id")
        if not node:
            raise ValueError("Each stored method frame needs its own entity_id")
        scope.append((node, "method"))
        signature = frame.get("signature") or {
            k: frame[k] for k in ("class_name", "method_name", "descriptor", "input_parameters",
                                  "output_parameters", "java_params") if frame.get(k) is not None
        }
        add(node, "context", "method_signature", signature)
        if frame.get("source_code"):
            code, _ = redact_code_literals(str(frame["source_code"]), redactor)
            add(node, "decompiled", "source_code", code)
        bytecode = frame.get("dalvik_data") or frame.get("davik_data") or frame.get("dalvik")
        if isinstance(bytecode, str):
            bytecode, _ = redact_code_literals(bytecode, redactor)
        add(node, "dalvik", "dalvik", bytecode)
        if kind != STATIC:
            for key in ("depth", "matched", "raw_stack_line"):
                add(node, "runtime", key, frame.get(key))
    if not frames and kind != STATIC:
        add(anchor, "runtime", "runtime_stack", record.get("stack"))
    for edge in record["relations"]:
        if not isinstance(edge, dict):
            raise ValueError("Expected a stored relation object")
        add(edge.get("source"), relation_category(edge, kind, edge.get("category")), "relation", edge)
    return scope, fields


def indexed_fields(record):
    """Read the archived scope and evidence atoms without joining any external inventory."""
    scope = [(e["entity_id"], e["entity_type"]) for e in record["scope"]]
    fields = [(a["entity_id"], a["category"], a["field"], a["value"], a["atom_id"])
              for a in record["atoms"]]
    described = {node for node, _, field, _, _ in fields if field in {"method_key", "method_signature"}}
    for entity in record["scope"]:
        if entity.get("method_key") and entity["entity_id"] not in described:
            fields.append((entity["entity_id"], "context", "method_key", entity["method_key"], None))
    return scope, fields


def prompt_fields(identity, record, kind, redactor):
    """Alias stored references and reject missing, ambiguous or ungrounded links."""
    if "atoms" in record and "scope" in record:
        scope, fields = indexed_fields(record)
    else:
        scope, fields = frame_fields(record, kind, redactor)
    ids = {node: "N-" + digest([identity, node])[:24] for node, _ in scope}
    if not ids or len(ids) != len(scope) or any(not node or not role for node, role in scope):
        raise ValueError("Missing or repeated entity identifier or missing entity type")
    entities = [{"entity_id": ids[node], "entity_type": role} for node, role in scope]
    items, trace = [], {}
    linked = False
    for pos, (node, category, field, value, original) in enumerate(fields):
        if category not in BASE | LINKS or node not in ids:
            raise ValueError(f"Invalid field category or entity at item {pos}")
        if not isinstance(field, str) or not field or field.lower() in PRIVATE_KEYS:
            raise ValueError(f"Invalid evidence field at item {pos}")
        if any(field.lower() in names and category != group for group, names in FIELD_GROUPS.items()):
            raise ValueError(f"Evidence field {field!r} is misclassified at item {pos}")
        if kind == STATIC and category in {"runtime", "network"}:
            raise ValueError("A statically supported BCU cannot carry dynamic observations")
        token = digest([identity, original if original is not None else pos])[:24]
        if token in trace:
            raise ValueError("Duplicate evidence identifier")
        source = {"entity": node, "atom": original, "position": pos}
        if field == "relation":
            if (not isinstance(value, dict) or category not in LINKS
                    or node != value.get("source") or value.get("target") not in ids):
                raise ValueError("Invalid stored relation or unresolved endpoint")
            if not isinstance(value.get("type"), str) or not value["type"].strip():
                raise ValueError("Missing relation type")
            category = relation_category(value, kind, category)
            if kind == STATIC and category != "relation":
                raise ValueError("A statically supported BCU cannot carry dynamic links")
            if category == "dual_relation" and not isinstance(value.get("provenance"), list):
                raise ValueError("A dual-source relation requires a list of provenance records")
            linked |= value["target"] != node
            source["relation"] = value.get("relation_id")
            link = {k: value[k] for k in ("type", "provenance", "subtype", "guard", "assurance",
                                          "confidence", "warning", "callsites", "analysis_source") if k in value}
            value = dict(public_value(link), source=ids[node], target=ids[value["target"]], relation_id="R-" + token)
        elif field == "network_event_membership":
            if kind != NETWORK or value.get("event_id") not in ids:
                raise ValueError("Invalid network event reference")
            value = {"event_id": ids[value["event_id"]]}
            category = "network_relation"
        else:
            if category in LINKS:
                raise ValueError(f"Unexpected relation field {field!r}")
            value = public_value(value)
            if not present(value):
                continue
        trace[token] = source
        items.append(dict(atom_id=token, entity_id=ids[node], category=category, field=field, value=value))
    if not linked:
        raise ValueError("No stored inter-entity relation. O3 needs explicit relation endpoints and types.")
    if not any(a["category"] in BASE for a in items):
        raise ValueError("No base evidence for the BCU")
    return entities, items, {"entities": {v: k for k, v in ids.items()}, "items": trace}


def source_bcus(root):
    for app_id, records in applications(root):
        redactor = RedactionContext(app_id[-10:])
        for key, (kind, record, origins) in records.items():
            identity = digest([app_id, key])[:32]
            try:
                entities, items, aliases = prompt_fields(identity, record, kind, redactor)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"Invalid BCU {origins[0]['file']} record {origins[0]['record']}: {exc}") from exc
            yield dict(app_id=app_id, bcu_id=identity, bcu_type=kind, scope=entities, atoms=items,
                       provenance_constraints=CONSTRAINTS), dict(origins=origins, source_ids=aliases)

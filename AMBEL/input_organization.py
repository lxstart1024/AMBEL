"""Control evidence visibility and organization over a fixed BCU scope."""

import tempfile
from collections import defaultdict
from pathlib import Path

import config as C
from dataset import COMPONENT, NETWORK
from evidence import source_bcus, provenance_name
from prompts import bcu_prompt
from storage import digest, lock, read, write

SCENARIOS = {
    "FULL_O3": ("FULL", "O3"),
    "REP_DEC_O3": ("REP_DEC", "O3"),
    "REP_DALVIK_O3": ("REP_DALVIK", "O3"),
    "NO_RUNTIME_O3": ("NO_RUNTIME", "O3"),
    "NO_NETWORK_O3": ("NO_NETWORK", "O3"),
    "FULL_O1": ("FULL", "O1"),
    "FULL_O2": ("FULL", "O2"),
}


def applicable(bcu, variant):
    present = {a["category"] for a in bcu["atoms"]}
    if variant in ("REP_DEC", "REP_DALVIK"):
        return {"dalvik", "decompiled"} <= present
    if variant == "NO_RUNTIME":
        return bcu["bcu_type"] in (NETWORK, COMPONENT) and bool(
            present & {"runtime", "runtime_relation", "dual_relation", "hybrid_relation"}
        )
    if variant == "NO_NETWORK":
        return bcu["bcu_type"] == NETWORK and "network" in present
    return variant == "FULL"


def visible_atoms(bcu, variant):
    hidden = {
        "FULL": set(), "REP_DEC": {"dalvik"}, "REP_DALVIK": {"decompiled"},
        "NO_RUNTIME": {"runtime", "runtime_relation", "hybrid_relation"},
        "NO_NETWORK": {"network", "network_relation", "hybrid_relation"},
    }[variant]
    for atom in bcu["atoms"]:
        if atom["category"] in hidden:
            continue
        if variant == "NO_RUNTIME" and atom["category"] == "dual_relation":
            value = dict(atom["value"])
            value["provenance"] = [p for p in value["provenance"] if provenance_name(p) == "static"]
            if not value["provenance"]:
                raise ValueError("A dual-source relation lacks an independent static source")
            # Retain only independently attributed static provenance on a shared link.
            value = {k: value[k] for k in ("source", "target", "relation_id", "type", "provenance")}
            atom = dict(atom, category="relation", value=value)
        yield atom


def render(bcu, variant, organization):
    """Expose the same base values by source, by entity, or by entity with relations."""
    alias = "BCU-" + bcu["bcu_id"]
    view = {"bcu_id": alias, "provenance_constraints": bcu["provenance_constraints"]}
    by_source = defaultdict(list)
    by_entity = defaultdict(list)
    relations = defaultdict(list)
    allowed = set()
    mapping = {}
    for atom in visible_atoms(bcu, variant):
        eid = "E-" + atom["atom_id"]
        node = atom["entity_id"]
        item = {"evidence_id": eid, "category": atom["category"],
                "field": atom["field"], "value": atom["value"]}
        if atom["field"] in ("relation", "network_event_membership"):
            if organization != "O3":
                continue
            relations[node].append(item)
            if "relation_id" in atom["value"]:
                allowed.add(atom["value"]["relation_id"])
        else:
            by_source[atom["category"]].append(item)
            by_entity[node].append(item)
        allowed.add(eid)
        mapping[eid] = {"entity": node, "field": atom["field"], "category": atom["category"]}

    if organization == "O1":
        # Independent ordering prevents matching item positions across sources.
        view["evidence_by_source"] = {
            source: sorted(items, key=lambda i: i["evidence_id"])
            for source, items in by_source.items()
        }
    elif organization in ("O2", "O3"):
        cards = []
        for node in sorted(bcu["scope"], key=lambda n: n["entity_id"]):
            node_id = node["entity_id"]
            card = {"entity": node, "evidence": sorted(by_entity[node_id], key=lambda i: i["evidence_id"])}
            if organization == "O3":
                card["relations"] = relations[node_id]
            cards.append(card)
            allowed.add(node_id)
        view["entities"] = cards
    else:
        raise ValueError(f"Unknown organization: {organization}")
    if organization == "O1":
        base = [i for items in view["evidence_by_source"].values() for i in items]
    else:
        base = [i for card in view["entities"] for i in card["evidence"]]
    if not base:
        raise ValueError(f"No visible base evidence under {variant} for {alias}")
    return view, sorted(allowed), mapping, digest(sorted(base, key=lambda i: i["evidence_id"]))


def build_inputs(target):
    index = []
    seen = set()
    for bcu, provenance in source_bcus(C.DATASET_ROOT):
        bcu_id = bcu["bcu_id"]
        if bcu_id in seen:
            raise ValueError(f"Duplicate BCU identity: {bcu_id}")
        seen.add(bcu_id)
        evidence_hashes, alignments = set(), set()
        available = [s for s in C.SCENARIOS if applicable(bcu, SCENARIOS[s][0])]
        for scenario in available:
            variant, organization = SCENARIOS[scenario]
            view, allowed, mapping, base_hash = render(bcu, variant, organization)
            if variant == "FULL":
                evidence_hashes.add(base_hash)
            data = {"prompt": bcu_prompt(view), "allowed_ids": allowed}
            input_hash = digest(data)
            cid = digest([bcu_id, scenario, input_hash])[:32]
            row = dict(condition_id=cid, app_id=bcu["app_id"], bcu_id=bcu_id,
                       bcu_alias=view["bcu_id"], bcu_type=bcu["bcu_type"],
                       scenario=scenario, input_hash=input_hash, base_hash=base_hash)
            if variant == "FULL" and organization != "O1":
                aligned = [{"entity": c["entity"], "evidence": c["evidence"]} for c in view["entities"]]
                row["alignment_hash"] = digest(aligned)
                alignments.add(row["alignment_hash"])
            if scenario == "FULL_O3":
                linked = any(item["field"] == "relation" and item["value"]["source"] != item["value"]["target"]
                             for card in view["entities"] for item in card["relations"])
                if not linked:
                    raise ValueError(f"Missing explicit relation in {provenance['origins'][0]['file']}")
                row["conditions"] = available
                row["requested"] = list(C.SCENARIOS)
                row["has_explicit_relations"] = linked
            index.append(row)
            write(target / "inputs" / f"{cid}.json", data)
            write(target / "trace" / f"{cid}.json", dict(provenance, evidence=mapping))
        if len(evidence_hashes) != 1 or len(alignments) != 1:
            raise ValueError(f"Inconsistent base evidence across organizations for {bcu_id}")
    if not index:
        raise ValueError("No precomputed BCU records found under benign/ or malware/")
    write(target / "conditions.json", index)
    return index


def prepare():
    if ("FULL_O3" not in C.SCENARIOS or set(C.SCENARIOS) - SCENARIOS.keys()
            or len(set(C.SCENARIOS)) != len(C.SCENARIOS)):
        raise ValueError("Use distinct supported scenarios including FULL_O3")
    root = Path(C.DATASET_ROOT).resolve()
    out = Path(C.OUTPUT_ROOT).resolve()
    if out.is_relative_to(root):
        raise ValueError("Keep the output directory outside the input dataset")
    with lock(out):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp) / "prepared"
            rows = build_inputs(stage)
            target = out / "prepared"
            if target.exists():
                if read(target / "conditions.json") != rows:
                    raise ValueError("The prepared inputs changed. Select a new OUTPUT_ROOT.")
                for file in stage.rglob("*.json"):
                    old = target / file.relative_to(stage)
                    if not old.is_file() or file.read_bytes() != old.read_bytes():
                        raise ValueError(f"Existing inputs differ at {old}. Select a new OUTPUT_ROOT.")
            else:
                stage.rename(target)
        print("Prepared inputs in", target)


if __name__ == "__main__":
    prepare()

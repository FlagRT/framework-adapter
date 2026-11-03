"""Load explicitly reviewed local qualification records; never manufacture passes.

The file is a trusted operator configuration, not a signature or sandbox. Evidence
hashes detect stale/missing artifacts, not whether their scientific conclusion is
correct. No network retrieval and no automatic approval of a measured environment.
"""
from dataclasses import fields
import hashlib
import json
from pathlib import Path

from .policy import Capability, Environment


def environment_from_record(identity):
    """Read explicit vendor identities or the exact legacy Ascend-only schema."""
    current = {f.name for f in fields(Environment)}
    legacy = (current - {"backend", "device_type", "backend_version"}) | {"torch_npu"}
    if not isinstance(identity, dict):
        raise ValueError("Incomplete environment schema")
    if set(identity) == legacy:
        identity = dict(identity)
        identity["backend_version"] = identity.pop("torch_npu")
        identity.update(backend="ascend", device_type="npu")
    elif set(identity) != current:
        raise ValueError("Incomplete environment schema")
    environment = Environment(**identity)
    if not environment.complete():
        raise ValueError("Unverified environment identity")
    return environment


def load_records(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or set(data) != {"schema", "records"}
            or type(data["schema"]) is not int or data["schema"] != 1):
        raise ValueError("Unsupported admission document schema")
    if not isinstance(data["records"], list):
        raise ValueError("records must be a list")
    records = []
    for item in data["records"]:
        required = {"environment", "operator", "dtype", "shape", "stages",
                    "evidence", "evidence_sha256", "status", "revision"}
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("Unexpected capability fields")
        environment = environment_from_record(item["environment"])
        if item["status"] not in ("passed", "failed", "revoked", "unknown"):
            raise ValueError("Unknown capability status")
        if type(item["revision"]) is not int or item["revision"] < 1:
            raise ValueError("Invalid admission revision")
        if not isinstance(item["shape"], list) or not item["shape"] or any(
                type(n) is not int or n <= 0 for n in item["shape"]):
            raise ValueError("Invalid shape")
        if (not isinstance(item["stages"], list) or not item["stages"]
                or any(stage not in ("forward", "backward") for stage in item["stages"])):
            raise ValueError("Invalid stages")
        for field in ("operator", "dtype", "evidence", "evidence_sha256"):
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError("Missing " + field)
        evidence = (path.parent / item["evidence"]).resolve()
        # Keep review bundles relocatable and do not read unrelated host files.
        if path.parent not in evidence.parents or not evidence.is_file():
            raise ValueError("Evidence must be a file within the review bundle")
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != item["evidence_sha256"]:
            raise ValueError("Evidence hash mismatch")
        records.append(Capability(environment, item["operator"], item["dtype"],
                                  tuple(item["shape"]), tuple(item["stages"]),
                                  str(evidence), item["status"], item["revision"]))
    return tuple(records)

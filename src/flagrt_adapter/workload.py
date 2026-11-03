"""Exact, reviewed model-workload admission layered above kernel qualification.

The integration measures model artifacts and actual settings. A user-supplied
model label is not measurement. Review files are trusted configuration with
hashed evidence, not signatures, automatic approval, or online accuracy checks.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

from .records import environment_from_record


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Workload:
    model_id: str
    phase: str
    model_sha256: str
    settings_sha256: str
    operators_sha256: str

    def valid(self):
        return (isinstance(self.model_id, str) and bool(self.model_id.strip())
                and self.phase in ('train', 'inference')
                and all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)
                        for value in (self.model_sha256, self.settings_sha256,
                                      self.operators_sha256)))


def measured_workload(model_id, phase, model_artifacts, settings, operators):
    """Call with verified artifact hashes and the settings actually used by code.

    Integrations must include data/weight identity, precision, optimizer, seeds,
    shape/step bounds, execution mode and relevant code identities in settings.
    No wildcard approval or inference of unmeasured fields is performed here.
    """
    if not all(isinstance(x, dict) and x for x in (model_artifacts, settings, operators)):
        raise ValueError('Nonempty measured model artifacts/settings/operators required')
    result = Workload(model_id, phase, fingerprint(model_artifacts),
                      fingerprint(settings), fingerprint(operators))
    if not result.valid():
        raise ValueError('Invalid workload identity')
    return result


@dataclass(frozen=True)
class WorkloadReview:
    environment: object
    workload: Workload
    status: str
    revision: int
    evidence: str


def load_workload_reviews(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or set(data) != {'schema', 'reviews'}
            or type(data['schema']) is not int or data['schema'] != 1
            or not isinstance(data['reviews'], list)):
        raise ValueError('Invalid workload review schema')
    reviews = []
    for item in data['reviews']:
        if not isinstance(item, dict) or set(item) != {
                'environment', 'workload', 'status', 'revision', 'evidence', 'evidence_sha256'}:
            raise ValueError('Unexpected workload review fields')
        environment = environment_from_record(item['environment'])
        if not isinstance(item['workload'], dict) or set(item['workload']) != set(Workload.__dataclass_fields__):
            raise ValueError('Invalid workload fields')
        workload = Workload(**item['workload'])
        if not workload.valid() or item['status'] not in ('passed', 'failed', 'revoked', 'unknown'):
            raise ValueError('Invalid workload identity/status')
        if type(item['revision']) is not int or item['revision'] < 1:
            raise ValueError('Invalid workload revision')
        if not isinstance(item['evidence'], str) or not item['evidence'].strip():
            raise ValueError('Missing workload evidence')
        evidence = (path.parent / item['evidence']).resolve()
        if path.parent not in evidence.parents or not evidence.is_file():
            raise ValueError('Workload evidence must be inside review bundle')
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != item['evidence_sha256']:
            raise ValueError('Workload evidence hash mismatch')
        reviews.append(WorkloadReview(environment, workload, item['status'],
                                      item['revision'], str(evidence)))
    return tuple(reviews)


def review_reason(actual, workload, operators, reviews):
    if not isinstance(workload, Workload) or not workload.valid():
        return 'workload_unverified'
    if workload.operators_sha256 != fingerprint(operators):
        return 'workload_configuration_mismatch'
    matching = [r for r in reviews if r.environment == actual and r.workload == workload]
    # A newer positive record cannot silently undo a recorded denial.
    if any(r.status in ('failed', 'revoked') for r in matching):
        return 'workload_denied'
    if not any(r.status == 'passed' and r.revision == 1 for r in matching):
        return 'workload_unverified'
    return None


@dataclass(frozen=True)
class WorkloadPolicy:
    base: object
    rejection: str | None

    @property
    def operator(self):
        return self.base.operator

    def reason(self, actual, spec):
        # A positive model review never bypasses per-call kernel/input checks.
        if self.rejection:
            return self.rejection
        return self.base.reason(actual, spec)

"""Dependency-free exact two-input embedding admission and review loading."""
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
from .records import environment_from_record

@dataclass(frozen=True)
class EmbeddingSignature:
    weight_shape: tuple
    indices_shape: tuple
    weight_dtype: str = 'torch.float32'
    indices_dtype: str = 'torch.int64'

    def valid(self):
        return (len(self.weight_shape) == 2 and len(self.indices_shape) == 2
                and all(type(n) is int and n > 0 for n in self.weight_shape+self.indices_shape)
                and self.weight_dtype == 'torch.float32' and self.indices_dtype == 'torch.int64')


def embedding_signature(raw):
    """Parse the same exact two-input contract in configs and evidence."""
    if not isinstance(raw, dict) or set(raw) != {f.name for f in fields(EmbeddingSignature)}:
        raise ValueError('Invalid embedding signature fields')
    if any(not isinstance(raw[k], list) for k in ('weight_shape', 'indices_shape')):
        raise ValueError('Invalid embedding shapes')
    signature = EmbeddingSignature(tuple(raw['weight_shape']), tuple(raw['indices_shape']),
                                  raw['weight_dtype'], raw['indices_dtype'])
    if not signature.valid():
        raise ValueError('Unsupported embedding signature')
    return signature


@dataclass(frozen=True)
class EmbeddingQualification:
    environment: object
    signature: EmbeddingSignature
    status: str
    stages: tuple
    evidence: str
    revision: int = 1


@dataclass(frozen=True)
class EmbeddingPolicy:
    expected: object
    signatures: tuple
    capabilities: tuple = ()
    experimental: bool = False
    strict: bool = False
    operator: str = 'embedding'

    def reason(self, actual, spec):
        signature, device = spec
        if not self.experimental: return 'experimental_disabled'
        if actual != self.expected: return 'environment_mismatch'
        if not actual.complete(): return 'environment_unverified'
        if device != actual.device_type: return 'device'
        if not signature.valid() or signature not in self.signatures: return 'embedding_signature'
        matched = [r for r in self.capabilities
                   if r.environment == actual and r.signature == signature]
        if any(r.status in ('failed','revoked') for r in matched): return 'capability_denied'
        if not any(r.status == 'passed' and r.revision == 1 and r.evidence
                   and {'forward','backward'} <= set(r.stages) for r in matched):
            return 'capability_unverified'
        return None


def load_embedding_records(path):
    """Explicit trusted review bundle; distinct schema from unary shape records."""
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if (not isinstance(data,dict) or set(data) != {'schema','kind','records'}
            or type(data['schema']) is not int or data['schema'] != 1
            or data['kind'] != 'embedding-dense-no-padding-v1'
            or not isinstance(data['records'],list)):
        raise ValueError('Invalid embedding review schema')
    result=[]
    for item in data['records']:
        if not isinstance(item,dict) or set(item) != {
                'environment','signature','status','stages','evidence','evidence_sha256','revision'}:
            raise ValueError('Invalid embedding review fields')
        raw=item['signature']
        signature=embedding_signature(raw)
        if item['status'] not in ('passed','failed','revoked','unknown'):
            raise ValueError('Invalid status')
        if type(item['revision']) is not int or item['revision'] != 1:
            raise ValueError('Invalid revision')
        if (not isinstance(item['stages'],list) or not item['stages']
                or any(s not in ('forward','backward') for s in item['stages'])):
            raise ValueError('Invalid stages')
        if not isinstance(item['evidence'],str) or not item['evidence'].strip():
            raise ValueError('Missing evidence')
        evidence=(path.parent/item['evidence']).resolve()
        if path.parent not in evidence.parents or not evidence.is_file():
            raise ValueError('Evidence outside review bundle')
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != item['evidence_sha256']:
            raise ValueError('Evidence hash mismatch')
        result.append(EmbeddingQualification(environment_from_record(item['environment']),signature,
            item['status'],tuple(item['stages']),str(evidence),item['revision']))
    return tuple(result)

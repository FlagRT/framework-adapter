"""Strict, dependency-free training configuration. Loading does not enable kernels."""
import json
from pathlib import Path
from .policy import OperatorPolicy, Capability
from .records import load_records
from .embedding_policy import (EmbeddingPolicy, EmbeddingQualification,
                               embedding_signature, load_embedding_records)


def load_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data)-{'schema','enabled','operators','records','require_target','workload_reviews','embedding_records'} or not {'schema','enabled','operators','records'} <= set(data):
        raise ValueError('Expected schema/enabled/operators/records and optional require_target')
    if type(data['schema']) is not int or data['schema'] not in (1, 2, 3, 4) or type(data['enabled']) is not bool:
        raise ValueError('Invalid schema or enabled switch')
    if 'require_target' in data and (data['schema'] not in (2, 3, 4) or type(data['require_target']) is not bool):
        raise ValueError('require_target is a schema 2 boolean')
    if data.get('require_target') and (not data['enabled'] or not data['operators']):
        raise ValueError('Target required but disabled or empty')
    allowed = {'silu','sigmoid','tanh','relu'} | ({'embedding'} if data['schema'] == 4 else set())
    if not isinstance(data['operators'],dict) or set(data['operators'])-allowed:
        raise ValueError('Unsupported operator for this schema')
    for name,spec in data['operators'].items():
        if name == 'embedding':
            if (not isinstance(spec, dict) or set(spec) != {'signatures'}
                    or not isinstance(spec['signatures'], list) or not spec['signatures']):
                raise ValueError('Embedding requires explicit signatures')
            signatures = tuple(embedding_signature(raw) for raw in spec['signatures'])
            if len(set(signatures)) != len(signatures):
                raise ValueError('Duplicate embedding signature')
            continue
        if not isinstance(spec,dict) or set(spec) != {'shapes','dtypes'}:
            raise ValueError('Each operator needs shapes and dtypes')
        if not isinstance(spec['shapes'],list) or not spec['shapes']:
            raise ValueError('Explicit nonempty shape list required')
        for shape in spec['shapes']:
            if not isinstance(shape,list) or not shape or any(type(n) is not int or n<=0 for n in shape):
                raise ValueError('Invalid shape')
        if not isinstance(spec['dtypes'],list) or not spec['dtypes'] or any(
                d not in ('torch.float32','torch.float16','torch.bfloat16') for d in spec['dtypes']):
            raise ValueError('Invalid dtypes')
    if data['records'] is not None and (not isinstance(data['records'],str) or not data['records'].strip()):
        raise ValueError('records must be null or a path')
    if (data['schema'] in (3, 4)) != ('workload_reviews' in data):
        raise ValueError('Schema 3/4 requires workload_reviews; legacy schemas cannot use it')
    if ('embedding' in data['operators']) != ('embedding_records' in data):
        raise ValueError('embedding_records is required exactly when embedding is configured')
    if 'embedding_records' in data:
        record = data['embedding_records']
        if record is not None and (not isinstance(record, str) or not record.strip()):
            raise ValueError('embedding_records must be null or a path')
    if data['schema'] in (3, 4):
        review = data['workload_reviews']
        if review is not None and (not isinstance(review, str) or not review.strip()):
            raise ValueError('workload_reviews must be null or a path')
        if review:
            data['workload_reviews'] = str((path.parent / review).resolve())
    # Disabled mode does not need FlagGems or qualification files at all.
    records = load_records(path.parent/data['records']) if data['enabled'] and data['records'] else ()
    if data['enabled'] and data.get('embedding_records'):
        records += load_embedding_records(path.parent/data['embedding_records'])
    return data, records


def policies_from_config(config, records, actual, *, workload=None):
    unary_records = tuple(r for r in records if isinstance(r, Capability))
    embedding_records = tuple(r for r in records if isinstance(r, EmbeddingQualification))
    policies = {}
    for name, spec in config['operators'].items():
        if name == 'embedding':
            policies[name] = EmbeddingPolicy(actual,
                tuple(embedding_signature(raw) for raw in spec['signatures']),
                embedding_records, experimental=config['enabled'])
        else:
            policies[name] = OperatorPolicy(actual,tuple(tuple(s) for s in spec['shapes']),
                tuple(spec['dtypes']),config['enabled'],unary_records,operator=name)
    if config.get('schema') in (3, 4) and config['enabled']:
        from .workload import load_workload_reviews, review_reason, WorkloadPolicy
        reviews = load_workload_reviews(config['workload_reviews']) if config.get('workload_reviews') else ()
        reason = review_reason(actual, workload, config['operators'], reviews)
        policies = {name:WorkloadPolicy(policy, reason) for name, policy in policies.items()}
    return policies

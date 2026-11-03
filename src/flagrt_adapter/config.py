"""Strict, dependency-free training configuration. Loading does not enable kernels."""
import json
from pathlib import Path
from .policy import OperatorPolicy
from .records import load_records


def load_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data)-{'schema','enabled','operators','records','require_target','workload_reviews'} or not {'schema','enabled','operators','records'} <= set(data):
        raise ValueError('Expected schema/enabled/operators/records and optional require_target')
    if type(data['schema']) is not int or data['schema'] not in (1, 2, 3) or type(data['enabled']) is not bool:
        raise ValueError('Invalid schema or enabled switch')
    if 'require_target' in data and (data['schema'] not in (2, 3) or type(data['require_target']) is not bool):
        raise ValueError('require_target is a schema 2 boolean')
    if data.get('require_target') and (not data['enabled'] or not data['operators']):
        raise ValueError('Target required but disabled or empty')
    if not isinstance(data['operators'],dict) or set(data['operators'])-{'silu','sigmoid','tanh'}:
        raise ValueError('Only explicit silu/sigmoid/tanh entry points supported')
    for name,spec in data['operators'].items():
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
    if (data['schema'] == 3) != ('workload_reviews' in data):
        raise ValueError('Schema 3 requires workload_reviews; legacy schemas cannot use it')
    if data['schema'] == 3:
        review = data['workload_reviews']
        if review is not None and (not isinstance(review, str) or not review.strip()):
            raise ValueError('workload_reviews must be null or a path')
        if review:
            data['workload_reviews'] = str((path.parent / review).resolve())
    # Disabled mode does not need FlagGems or qualification files at all.
    records = load_records(path.parent/data['records']) if data['enabled'] and data['records'] else ()
    return data, records


def policies_from_config(config, records, actual, *, workload=None):
    policies = {name:OperatorPolicy(actual,tuple(tuple(s) for s in spec['shapes']),
             tuple(spec['dtypes']),config['enabled'],records,operator=name)
            for name,spec in config['operators'].items()}
    if config.get('schema') == 3 and config['enabled']:
        from .workload import load_workload_reviews, review_reason, WorkloadPolicy
        reviews = load_workload_reviews(config['workload_reviews']) if config.get('workload_reviews') else ()
        reason = review_reason(actual, workload, config['operators'], reviews)
        policies = {name:WorkloadPolicy(policy, reason) for name, policy in policies.items()}
    return policies

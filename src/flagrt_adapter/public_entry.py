"""Measured identity for the reviewed device-context language-model entry.

No model approval is issued here. Inputs must be immutable/read-only while the
worker runs. Content measurements are provenance, not a security signature.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from .workload import measured_workload

ENTRY_SHA = '67c5365654a3f0d0ea077f06ebe267acbc947b1ae5db79a95ff4ca15d6b58e06'
MODEL_PATH_SHA = '308109da33889aa72a00506d0356c0637fc6c4f6c4aca572f0d0145edba1431d'


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def content_manifest(root, *, python_only=False):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(p in ('.git', '__pycache__', '.cache') for p in relative.parts):
            continue
        if path.is_symlink() and path.is_dir():
            raise ValueError('Directory symlinks are not supported in measured inputs')
        if path.is_symlink() and not path.exists():
            raise ValueError('Broken input symlink: ' + str(relative))
        if not path.is_file() or path.suffix == '.pyc':
            continue
        if python_only and path.suffix != '.py':
            continue
        before = path.stat()
        digest = file_hash(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError('Input changed while hashing: ' + str(relative))
        result[relative.as_posix()] = digest
    if not result:
        raise ValueError('Empty measured input tree')
    return result


def resolve_public_model(root, raw):
    root = Path(root).resolve()
    entry = root / 'runtime/proto/proto_train_leg.py'
    helper = root / 'runtime/proto/model_path.py'
    if file_hash(entry) != ENTRY_SHA or file_hash(helper) != MODEL_PATH_SHA:
        raise ValueError('Public entry/helper changed; review before updating pins')
    if not raw:
        raise ValueError('Explicit DC_MODEL is required for measured training')
    spec = importlib.util.spec_from_file_location('_flagrt_model_path', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = Path(module.require_model(raw, 'DC_MODEL')).resolve()
    if not (model / 'config.json').is_file():
        raise ValueError('Local model config.json is required')
    return entry, model


def measure_public_workload(root, model, environ, operators, versions, execution):
    """Use resolved local model and the actual process environment/torch settings.

    Caller freezes DC_MODEL to this resolved directory, disallows remote code,
    and uses the pinned entry unchanged. Rank-independent identity describes
    BOTH ranks; each worker independently measures the same immutable inputs.
    """
    root, model = Path(root).resolve(), Path(model).resolve()
    resolve_public_model(root, str(model))
    if environ.get('DC_BACKEND') != 'ascend' or environ.get('DC_DIST_BT') != 'hccl':
        raise ValueError('Public wrapper currently supports ascend/hccl only')
    if (environ.get('WORLD_SIZE'), environ.get('LOCAL_WORLD_SIZE'),
            environ.get('GROUP_RANK')) != ('2', '2', '0'):
        raise ValueError('Public wrapper requires two local ranks on one host')
    bounds = {key: int(environ.get(key, default)) for key, default in
              (('MAX_STEPS', '20'), ('BATCH', '4'), ('SEQ', '128'))}
    if any(value <= 0 for value in bounds.values()) or bounds['SEQ'] < 2:
        raise ValueError('Positive training bounds and SEQ >= 2 required')
    lr = float(environ.get('LR', '1e-5'))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('Finite positive LR required')
    config = json.loads((model / 'config.json').read_text())
    # trust_remote_code=True in upstream must not escape measured local bytes.
    for filename in ('config.json', 'tokenizer_config.json'):
        path = model / filename
        if path.exists() and json.loads(path.read_text()).get('auto_map'):
            raise ValueError('Custom/remote model code is outside this integration')
    if not isinstance(config.get('model_type'), str) or not config['model_type']:
        raise ValueError('Measured model_type missing')
    artifacts = content_manifest(model)
    if not any(p.endswith(('.safetensors', '.bin')) for p in artifacts):
        raise ValueError('Local model weights are required')
    runtime_files = content_manifest(root / 'runtime', python_only=True)
    settings = dict(
        integration='device-context-public-causal-lm-v1', runtime_files=runtime_files,
        adapter_files=content_manifest(Path(__file__).parent, python_only=True), versions=dict(versions),
        execution=dict(execution), bounds=bounds, backend='ascend', dist_backend='hccl',
        world_size=2, local_world_size=2, dtype='torch.float32', phase='train',
        runtime_options={k:v for k,v in sorted(environ.items())
                         if k.startswith(('HCCL_', 'CUBLAS_', 'NPU_', 'TASK_QUEUE_',
                                          'ACL_', 'TORCH_NPU_', 'COMBINED_'))},
        optimizer=dict(name='AdamW', lr=lr, eps=1e-8, betas=[0.9, 0.999],
                       weight_decay=0.01, clip_grad_norm=1.0),
        initialization_seed=1234, rank_seeds=[1234, 1235],
        data=dict(kind='synthetic_tokens', seed_start=999, vocab_high=30000,
                  labels='input_ids'), gradient_sync='all_reduce_sum_div_world')
    workload = measured_workload('AutoModelForCausalLM:' + config['model_type'],
                                 'train', artifacts, settings, operators)
    return workload, dict(model_files=artifacts, settings=settings,
                          resolved_model=str(model), entry_sha256=ENTRY_SHA)

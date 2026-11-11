"""Startup admission without executing a target kernel or issuing qualifications."""
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
from pathlib import Path
import subprocess

from .config import policies_from_config
from .policy import InputSpec, known_compile_failure
from .embedding_policy import embedding_signature


class TargetBlocked(RuntimeError):
    """A requested target is not admitted; this is not a successful target run."""
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class FixedReasonPolicy:
    operator: str
    rejection: str

    def reason(self, *_):
        return self.rejection


@dataclass(frozen=True)
class StrictPolicy:
    base: object
    strict: bool = True

    @property
    def operator(self):
        return self.base.operator

    def reason(self, *args):
        reason = self.base.reason(*args)
        if reason:
            raise TargetBlocked(f'{self.operator}: {reason}')
        return None


def provider_precheck(config, image_id, find_spec=importlib.util.find_spec, *, compiler_build=''):
    """Only inspect availability; an import failure later must terminate the worker.

    Importing an optional provider may mutate global state, so it is deliberately
    NOT caught and converted to an in-process native retry.
    """
    if not config['enabled']:
        return 'experimental_disabled'
    if config['operators'] and all(known_compile_failure(op, image_id, compiler_build)
                                   for op in config['operators']):
        return 'known_compile_failure'
    for name in ('flag_gems', 'triton'):
        if find_spec(name) is None:
            return 'provider_missing:' + name
    return None


def package_identity(module_file):
    """Use a clean Git source identity, or a content hash for installed packages.

    No fabricated Git revision for a wheel. Installed content gets a distinct
    identity and therefore needs its own reviewed capability evidence.
    """
    package = Path(module_file).resolve().parent
    for root in (package, *package.parents):
        if (root / '.git').exists():
            git = ['git', '-c', 'safe.directory=' + str(root), '-C', str(root)]
            dirty = subprocess.check_output(git + ['status', '--porcelain', '--untracked-files=normal'], text=True)
            if dirty.strip():
                raise TargetBlocked('Dirty provider checkout')
            tracked = subprocess.check_output(git + ['ls-files', '--', str(Path(module_file).resolve())], text=True)
            if not tracked.strip():
                raise TargetBlocked('Imported provider is not tracked in its checkout')
            revision = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
            return revision, {'kind': 'git', 'root': str(root), 'revision': revision}
    return package_content_identity(module_file)


def package_content_identity(module_file):
    """Fingerprint loaded package bytes, not a claim of clean Git provenance.

    Also usable by an image-pinned launcher after explicitly auditing inert
    build artifacts outside a baked package. This does NOT approve any kernel,
    ignore source changes in package_identity(), or identify external libraries.
    The launcher must separately pin the image and runtime dependencies.
    """
    package = Path(module_file).resolve().parent
    digest = hashlib.sha256()
    count = 0
    for path in sorted(package.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        relative = path.relative_to(package).as_posix()
        data_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update((relative + '\0' + data_hash + '\n').encode())
        count += 1
    if not count:
        raise TargetBlocked('Provider package contains no files')
    value = 'package-sha256:' + digest.hexdigest()
    return value, {'kind': 'installed-content', 'root': str(package), 'files': count, 'identity': value}


def prepare_policies(config, records, actual, provider_reason=None, *, workload=None):
    policies = policies_from_config(config, records, actual, workload=workload)
    if config['enabled'] and provider_reason:
        policies = {name: FixedReasonPolicy(name, provider_reason) for name in policies}
    checks = []
    for name, spec in config['operators'].items():
        if name == 'embedding':
            for raw in spec['signatures']:
                signature = embedding_signature(raw)
                reason = policies[name].reason(actual, (signature, actual.device_type))
                checks.append(dict(operator=name, signature=asdict(signature),
                                   decision='native' if reason else 'target', reason=reason))
            continue
        for shape in spec['shapes']:
            for dtype in spec['dtypes']:
                reason = policies[name].reason(actual, InputSpec(actual.device_type, dtype, tuple(shape), True))
                checks.append(dict(operator=name, shape=shape, dtype=dtype,
                                   decision='native' if reason else 'target', reason=reason))
    strict = config.get('require_target', False)
    report = {'require_target': strict, 'checks': checks, 'provider_reason': provider_reason,
              'workload_required': config.get('schema') in (3, 4),
              'workload': asdict(workload) if workload is not None else None}
    if strict and (not checks or any(c['reason'] for c in checks)):
        raise TargetBlocked('Target required but startup admission rejected: ' + str(checks), report)
    if strict:
        policies = {name: StrictPolicy(policy) for name, policy in policies.items()}
    return policies, report

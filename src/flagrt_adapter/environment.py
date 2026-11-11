"""Measure compiler dependencies without importing shmem or executing kernels.

The launcher freezes the wheel and installed files for the worker lifetime.
This records identity, not qualification. Exact operator/model reviews still apply.
"""
import hashlib
import importlib.metadata as metadata
import importlib.util
from pathlib import Path, PurePosixPath
import zipfile

CANN_SHMEM_VERSION = '1.6.0'
CANN_SHMEM_SHA256 = '308a1c5a3dfe039d77d1159e27f3b1c16f38f4990a19c1fc68c7c052dee2b3f5'
V3_REPAIRED_BUILD = ('flagtree==0.6.0+ascend.git15ec1a6c;'
                     'cann-shmem==1.6.0@sha256:' + CANN_SHMEM_SHA256)


def verify_installed_payload(wheel, distribution, origin):
    """Check imported location, complete package file set and every payload byte."""
    package = Path(distribution.locate_file('shmem')).resolve()
    if Path(origin).resolve() != package / '__init__.py':
        raise ValueError('shmem import is shadowed')
    with zipfile.ZipFile(wheel) as z:
        entries = [i for i in z.infolist() if i.filename.startswith('shmem/') and not i.is_dir()]
        names = [i.filename for i in entries]
        if not entries or len(names) != len(set(names)):
            raise ValueError('Empty or duplicate wheel payload')
        expected = set()
        for item in entries:
            rel = PurePosixPath(item.filename)
            if '..' in rel.parts or rel.is_absolute():
                raise ValueError('Unsafe wheel path')
            path = package.joinpath(*rel.parts[1:])
            if path.is_symlink() or not path.is_file() or package not in path.resolve().parents:
                raise ValueError('Missing or redirected installed shmem file')
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(z.read(item)).digest():
                raise ValueError('Installed shmem differs from reviewed wheel: ' + item.filename)
            expected.add(path.relative_to(package).as_posix())
    actual = set()
    for path in package.rglob('*'):
        if '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        if path.is_symlink():
            raise ValueError('Unexpected shmem symlink')
        if path.is_file():
            actual.add(path.relative_to(package).as_posix())
    if expected != actual:
        raise ValueError('Installed shmem payload file set differs')


def measure_compiler_build(overlay_wheel=None):
    builds = []
    for name in ('flagtree', 'triton-ascend'):
        try:
            builds.append(name + '==' + metadata.version(name))
        except metadata.PackageNotFoundError:
            pass
    try:
        dist = metadata.distribution('cann-shmem')
    except metadata.PackageNotFoundError:
        if overlay_wheel or importlib.util.find_spec('shmem') is not None:
            raise ValueError('Unidentified shmem overlay')
        return ';'.join(builds)
    if not overlay_wheel:
        raise ValueError('Installed cann-shmem requires its reviewed wheel')
    wheel = Path(overlay_wheel)
    if dist.version != CANN_SHMEM_VERSION or hashlib.sha256(wheel.read_bytes()).hexdigest() != CANN_SHMEM_SHA256:
        raise ValueError('Unreviewed cann-shmem version or wheel hash')
    spec = importlib.util.find_spec('shmem')
    if spec is None or spec.origin is None:
        raise ValueError('Installed shmem cannot be resolved')
    verify_installed_payload(wheel, dist, spec.origin)
    builds.append('cann-shmem==' + dist.version + '@sha256:' + CANN_SHMEM_SHA256)
    return ';'.join(builds)

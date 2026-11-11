"""Synthetic package fixtures; never issue hardware qualification."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import _adapter_package
from flagrt_adapter import Environment, Capability, InputSpec, OperatorPolicy
from flagrt_adapter import environment as e
from flagrt_adapter.policy import KNOWN_FAILED_IMAGES
from flagrt_adapter.startup import provider_precheck


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.pkg=self.root/'shmem'; self.pkg.mkdir()
        (self.pkg/'__init__.py').write_bytes(b'# synthetic\n')
        (self.pkg/'lib.so').write_bytes(b'synthetic-library')
        self.wheel=self.root/'synthetic.whl'
        with zipfile.ZipFile(self.wheel,'w') as z:
            for f in self.pkg.iterdir(): z.write(f,'shmem/'+f.name)
        self.dist=SimpleNamespace(version='1.6.0',locate_file=lambda f:self.root/f)
        self.spec=SimpleNamespace(origin=str(self.pkg/'__init__.py'))
    def check(self):
        return e.verify_installed_payload(self.wheel,self.dist,self.spec.origin)
    def measure(self, supplied=True):
        def version(name):
            if name=='flagtree': return '0.6.0+ascend.git15ec1a6c'
            raise e.metadata.PackageNotFoundError(name)
        with patch.object(e.metadata,'version',side_effect=version), patch.object(e.metadata,'distribution',return_value=self.dist), patch.object(e.importlib.util,'find_spec',return_value=self.spec), patch.object(e,'CANN_SHMEM_SHA256',hashlib.sha256(self.wheel.read_bytes()).hexdigest()):
            return e.measure_compiler_build(self.wheel if supplied else None)
    def test_exact_payload(self): self.check()
    def test_modified_payload(self):
        (self.pkg/'lib.so').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'differs'): self.check()
    def test_missing_payload(self):
        (self.pkg/'lib.so').unlink()
        with self.assertRaises(ValueError): self.check()
    def test_extra_payload(self):
        (self.pkg/'extra.py').write_text('x=1')
        with self.assertRaisesRegex(ValueError,'file set'): self.check()
    def test_shadowed_import(self):
        self.spec.origin=str(self.root/'other/__init__.py')
        with self.assertRaisesRegex(ValueError,'shadowed'): self.check()
    def test_symlink_payload(self):
        (self.pkg/'extra').symlink_to(self.pkg/'lib.so')
        with self.assertRaises(ValueError): self.check()
    def test_cache_ignored(self):
        cache=self.pkg/'__pycache__'; cache.mkdir(); (cache/'test.pyc').write_bytes(b'cache')
        self.check()
    def test_measured_identity(self):
        self.assertIn('cann-shmem==1.6.0@sha256:',self.measure())
    def test_unreported_overlay(self):
        with self.assertRaisesRegex(ValueError,'requires'): self.measure(False)
    def test_version_mismatch(self):
        self.dist.version='1.7.0'
        with self.assertRaisesRegex(ValueError,'Unreviewed'): self.measure()
    def test_hash_mismatch(self):
        with patch.object(e.metadata,'distribution',return_value=self.dist):
            with self.assertRaisesRegex(ValueError,'hash'): e.measure_compiler_build(self.wheel)
    def test_repair_still_needs_evidence(self):
        image=next(iter(KNOWN_FAILED_IMAGES))[1]
        env=Environment('test','test','test','test',image,'3.5.1',e.V3_REPAIRED_BUILD)
        spec=InputSpec('npu','torch.float32',(2,3),True)
        policy=OperatorPolicy(env,((2,3),),experimental=True)
        self.assertEqual(policy.reason(env,spec),'capability_unverified')
        cap=Capability(env,'silu','torch.float32',(2,3),('forward','backward'),'synthetic',status='passed')
        self.assertIsNone(replace(policy,capabilities=(cap,)).reason(env,spec))
        changed=replace(env,compiler_build=e.V3_REPAIRED_BUILD+'-changed')
        self.assertEqual(replace(policy,expected=changed,capabilities=(cap,)).reason(changed,spec),'known_compile_failure')
    def test_original_failure_preserved(self):
        image=next(iter(KNOWN_FAILED_IMAGES))[1]
        cfg={'enabled':True,'operators':{'silu':{}}}
        self.assertEqual(provider_precheck(cfg,image,lambda _:self.fail()),'known_compile_failure')
        self.assertIsNone(provider_precheck(cfg,image,lambda _:object(),compiler_build=e.V3_REPAIRED_BUILD))
    def test_old_evidence_does_not_match_repair(self):
        image=next(iter(KNOWN_FAILED_IMAGES))[1]
        env=Environment('test','test','test','test',image,'3.5.1',e.V3_REPAIRED_BUILD)
        old=replace(env,compiler_build='flagtree==0.6.0+ascend.git15ec1a6c')
        cap=Capability(old,'silu','torch.float32',(2,3),('forward','backward'),'synthetic',status='passed')
        p=OperatorPolicy(env,((2,3),),experimental=True,capabilities=(cap,))
        self.assertEqual(p.reason(env,InputSpec('npu','torch.float32',(2,3),True)),'capability_unverified')


if __name__=='__main__': unittest.main()

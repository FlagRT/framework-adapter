"""Startup/reporting controls; fake environments never issue NPU qualification."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import _adapter_package
from flagrt_adapter import Environment, Capability, InputSpec
from flagrt_adapter.config import load_config
from flagrt_adapter.startup import (provider_precheck, package_identity,
                                   package_content_identity, prepare_policies, TargetBlocked, StrictPolicy)
from flagrt_adapter.training import execute_training


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment(*(['synthetic']*7))
        self.config = dict(schema=2, enabled=True, require_target=False,
            operators={'silu':dict(shapes=[[2,3]],dtypes=['torch.float32'])}, records=None)
        self.cap = Capability(self.env,'silu','torch.float32',(2,3),
                              ('forward','backward'),'synthetic-only',status='passed')

    def test_disabled_never_probes_provider(self):
        self.config['enabled'] = False
        self.assertEqual(provider_precheck(self.config,'image',lambda _:self.fail('lookup')),
                         'experimental_disabled')

    def test_missing_provider_native_and_strict(self):
        reason = provider_precheck(self.config,'image',lambda _:None)
        self.assertEqual(reason,'provider_missing:flag_gems')
        policies, report = prepare_policies(self.config,(),self.env,reason)
        self.assertEqual(policies['silu'].reason(None,None),reason)
        self.assertEqual(report['checks'][0]['decision'],'native')
        self.config['require_target'] = True
        with self.assertRaises(TargetBlocked):
            prepare_policies(self.config,(),self.env,reason)

    def test_known_bad_image_skips_import_probe(self):
        from flagrt_adapter.policy import KNOWN_FAILED_IMAGES
        image = next(iter(KNOWN_FAILED_IMAGES))[1]
        self.assertEqual(provider_precheck(self.config,image,lambda _:self.fail('lookup')),
                         'known_compile_failure')

    def test_allow_partial_and_strict_denies(self):
        self.config['operators']['silu']['shapes'].append([4,3])
        _, report = prepare_policies(self.config,(self.cap,),self.env)
        self.assertEqual([x['decision'] for x in report['checks']],['target','native'])
        self.config['require_target'] = True
        with self.assertRaises(TargetBlocked):
            prepare_policies(self.config,(self.cap,),self.env)

    def test_kunlun_startup_uses_declared_device(self):
        env = replace(self.env, chip='P800', backend='kunlunxin', device_type='cuda')
        cap = replace(self.cap, environment=env)
        self.config['require_target'] = True
        policies, report = prepare_policies(self.config, (cap,), env)
        self.assertEqual(report['checks'][0]['decision'], 'target')
        self.assertIsNone(policies['silu'].reason(env, InputSpec('cuda','torch.float32',(2,3),True)))
        with self.assertRaises(TargetBlocked):
            prepare_policies(self.config, (self.cap,), env)

    def test_strict_rejects_unqualified_runtime_input(self):
        self.config['require_target'] = True
        policies,_ = prepare_policies(self.config,(self.cap,),self.env)
        with self.assertRaisesRegex(TargetBlocked,'shape'):
            policies['silu'].reason(self.env,InputSpec('npu','torch.float32',(4,3),True))

    def test_wheel_identity_is_content_based(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'flag_gems'; p.mkdir()
            init=p/'__init__.py'; init.write_text('version=1\n')
            (p/'kernel.py').write_text('kernel=1\n')
            a, meta=package_identity(init)
            self.assertTrue(a.startswith('package-sha256:'))
            self.assertEqual(meta['files'],2)
            self.assertEqual(package_identity(init)[0],a)
            (p/'kernel.py').write_text('kernel=2\n')
            self.assertNotEqual(package_identity(init)[0],a)

    def test_explicit_content_identity_never_claims_git_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'.git').mkdir()
            p=root/'src/flag_gems'; p.mkdir(parents=True)
            init=p/'__init__.py'; init.write_text('version=1\n')
            identity, detail=package_content_identity(init)
            self.assertTrue(identity.startswith('package-sha256:'))
            self.assertEqual(detail['kind'],'installed-content')
            (p/'new_kernel.py').write_text('kernel=1\n')
            self.assertNotEqual(package_content_identity(init)[0],identity)

    def test_default_identity_still_rejects_dirty_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'.git').mkdir()
            init=root/'__init__.py'; init.write_text('')
            with patch('flagrt_adapter.startup.subprocess.check_output',return_value='?? output.tar.gz\n'):
                with self.assertRaisesRegex(TargetBlocked,'Dirty provider'):
                    package_identity(init)

    def test_schema_two_and_bad_strict_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'config.json'
            p.write_text(json.dumps(self.config)); self.assertEqual(load_config(p)[0],self.config)
            for changes in ({'schema':1},{'require_target':'yes'},
                            {'require_target':True,'enabled':False}):
                p.write_text(json.dumps(dict(self.config,**changes)))
                with self.assertRaises(ValueError): load_config(p)

    def test_blocked_report_without_running_entry(self):
        self.config['require_target']=True
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); entry=root/'entry.py'; entry.write_text('raise AssertionError("must not run")')
            with self.assertRaises(TargetBlocked):
                execute_training(entry,self.config,(),self.env,None,None,root/'result.json')
            report=json.loads((root/'result.json').read_text())
            self.assertEqual(report['status'],'BLOCKED'); self.assertEqual(report['counts'],[])

    def test_upstream_failure_does_not_leave_pass(self):
        self.config['enabled']=False
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); entry=root/'entry.py'; entry.write_text('pass\n')
            def validate(): raise RuntimeError('upstream FAIL')
            with self.assertRaisesRegex(RuntimeError,'upstream FAIL'):
                execute_training(entry,self.config,(),self.env,None,None,root/'result.json',validate=validate)
            report=json.loads((root/'result.json').read_text())
            self.assertEqual(report['status'],'FAIL'); self.assertEqual(report['acceptance'],'external')

    def test_strict_empty_hit_is_not_pass(self):
        self.config['require_target']=True
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); entry=root/'entry.py'; entry.write_text('pass\n')
            with self.assertRaisesRegex(TargetBlocked,'not observed'):
                execute_training(entry,self.config,(self.cap,),self.env,None,None,root/'result.json')
            self.assertEqual(json.loads((root/'result.json').read_text())['status'],'BLOCKED')

    def test_strict_out_rejected_before_native_write(self):
        import torch
        from flagrt_adapter.bridge import ElementwiseAdapter
        policy=StrictPolicy(SimpleNamespace(operator='tanh',reason=lambda *_:None))
        out=torch.full((2,3),17.)
        with self.assertRaisesRegex(TargetBlocked,'signature'):
            with ElementwiseAdapter({'tanh':policy},self.env,None,None):
                torch.tanh(torch.zeros(2,3),out=out)
        torch.testing.assert_close(out,torch.full((2,3),17.),atol=0,rtol=0)


if __name__=='__main__': unittest.main()

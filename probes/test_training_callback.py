"""CPU callback contract controls; synthetic approvals stay in temporary fixtures."""
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
import _adapter_package
from flagrt_adapter import Environment
from flagrt_adapter.callback import CONTRACT_VERSION, run_training_callback
from flagrt_adapter.policy import OperatorPolicy
from flagrt_adapter.startup import TargetBlocked
from flagrt_adapter.workload import measured_workload


class CallbackTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.env=Environment(*(['synthetic']*7))
        self.ops={'silu':dict(shapes=[[4]],dtypes=['torch.float32'])}
        self.workload=measured_workload('synthetic-callback','train',{'weights':'fixture'},
            {'steps':1,'callback_contract':CONTRACT_VERSION,'source':'synthetic'},self.ops)
        self.config=dict(schema=3,enabled=False,operators=self.ops,records=None,
                         workload_reviews=None,require_target=False)
        self.path=self.root/'config.json'; self.save()
        self.steps=0
        self.train=Mock(side_effect=self.training)
        self.validate=Mock(side_effect=lambda value:dict(passed=value['steps']==1,steps=value['steps']))

    def save(self): self.path.write_text(json.dumps(self.config))

    def training(self):
        x=torch.ones(4,requires_grad=True)
        loss=F.silu(x).square().sum(); loss.backward()
        self.steps+=1
        return dict(steps=self.steps)

    def call(self, **overrides):
        args=dict(contract_version=CONTRACT_VERSION,config_path=self.path,workload=self.workload,
            actual=self.env,runtime=SimpleNamespace(synchronize=lambda _:None),gems=None,
            train=self.train,validate=self.validate,report_path=self.root/'result.json')
        args.update(overrides)
        return run_training_callback(**args)

    def report(self): return json.loads((self.root/'result.json').read_text())

    def review(self, status='passed'):
        evidence=self.root/'evidence.txt'; evidence.write_text('Synthetic CPU fixture only')
        self.review_item=dict(environment=asdict(self.env),workload=asdict(self.workload),
            status=status,revision=1,evidence=evidence.name,
            evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())
        (self.root/'review.json').write_text(json.dumps(dict(schema=1,reviews=[self.review_item])))
        self.config.update(enabled=True,workload_reviews='review.json'); self.save()

    def test_lightweight_import(self):
        import flagrt_adapter
        env=dict(os.environ,PYTHONPATH=str(Path(flagrt_adapter.__file__).resolve().parents[1]))
        result=subprocess.run([sys.executable,'-c',
            'import flagrt_adapter.callback; import sys; assert "torch" not in sys.modules'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_disabled_executes_once_and_validates_after_restoration(self):
        from flagrt_adapter.bridge import _active
        def validate(result):
            self.assertFalse(_active.scope)
            return dict(passed=True,steps=result['steps'])
        report=self.call(validate=validate)
        self.train.assert_called_once(); self.assertEqual(self.steps,1)
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['contract'],CONTRACT_VERSION)
        self.assertEqual(report['upstream']['steps'],1)
        self.assertEqual(report['counts'][0]['reason'],'experimental_disabled')

    def test_missing_review_retains_native(self):
        self.config['enabled']=True; self.save()
        self.assertEqual(self.call()['counts'][0]['reason'],'workload_unverified')
        self.train.assert_called_once()

    def test_strict_missing_review_never_trains(self):
        self.config.update(enabled=True,require_target=True); self.save()
        with self.assertRaises(TargetBlocked): self.call()
        self.train.assert_not_called(); self.validate.assert_not_called()
        self.assertEqual(self.report()['status'],'BLOCKED'); self.assertEqual(self.steps,0)

    def test_failed_review_never_trains(self):
        self.review('failed'); self.config['require_target']=True; self.save()
        with self.assertRaisesRegex(TargetBlocked,'workload_denied'): self.call()
        self.train.assert_not_called()

    def test_changed_workload_invalidates_review(self):
        self.review(); self.config['require_target']=True; self.save()
        with self.assertRaisesRegex(TargetBlocked,'workload_unverified'):
            self.call(workload=replace(self.workload,settings_sha256='a'*64))
        self.train.assert_not_called()

    def test_operator_set_mismatch_is_rejected(self):
        self.review(); self.config['require_target']=True
        self.config['operators']=dict(self.ops,tanh=self.ops['silu']); self.save()
        with self.assertRaisesRegex(TargetBlocked,'workload_configuration_mismatch'): self.call()
        self.train.assert_not_called()

    def test_damaged_evidence_stops(self):
        self.review(); (self.root/'evidence.txt').write_text('corrupt')
        with self.assertRaisesRegex(ValueError,'hash mismatch'): self.call()
        self.train.assert_not_called(); self.assertEqual(self.report()['status'],'FAIL')

    def test_train_failure_not_retried_and_scope_restored(self):
        from flagrt_adapter.bridge import _active
        self.train.side_effect=RuntimeError('synthetic training failure')
        with self.assertRaisesRegex(RuntimeError,'training failure'): self.call()
        self.train.assert_called_once(); self.validate.assert_not_called()
        self.assertFalse(_active.scope); self.assertEqual(self.report()['status'],'FAIL')

    def test_validation_false_fails(self):
        with self.assertRaisesRegex(RuntimeError,'validation failed'):
            self.call(validate=lambda _:dict(passed=False))
        self.assertEqual(self.report()['status'],'FAIL'); self.train.assert_called_once()

    def test_validation_exception_propagates(self):
        self.validate.side_effect=RuntimeError('bad validation')
        with self.assertRaisesRegex(RuntimeError,'bad validation'): self.call()
        self.assertEqual(self.report()['status'],'FAIL'); self.train.assert_called_once()

    def test_validation_must_be_finite_boolean_json(self):
        for i,value in enumerate((None,{},dict(passed=1),dict(passed=True,x=float('nan')),
                                  dict(passed=True,x=torch.ones(1)))):
            with self.subTest(value=value), self.assertRaises((ValueError,TypeError)):
                self.call(validate=lambda _,value=value:value,report_path=self.root/f'bad-{i}.json')
            self.assertEqual(json.loads((self.root/f'bad-{i}.json').read_text())['status'],'FAIL')

    def test_unknown_contract_and_invalid_workload_never_run(self):
        for changes in (dict(contract_version='unknown'),dict(workload=None),
                        dict(workload=replace(self.workload,phase='inference'))):
            with self.assertRaises(ValueError): self.call(**changes)
        self.train.assert_not_called()

    def test_legacy_config_is_rejected(self):
        self.config.pop('workload_reviews'); self.config['schema']=2; self.save()
        with self.assertRaisesRegex(ValueError,'schema 3'): self.call()
        self.train.assert_not_called()

    def test_existing_report_is_preserved(self):
        path=self.root/'result.json'; path.write_text('original')
        with self.assertRaises(ValueError): self.call()
        self.assertEqual(path.read_text(),'original'); self.train.assert_not_called()

    def test_invalid_or_deferred_callbacks_never_run(self):
        async def async_train(): pass
        def generator(): yield 1
        for value in (None,async_train,generator):
            with self.assertRaises(TypeError): self.call(train=value)
        self.validate.assert_not_called()

    def test_deferred_result_stops_before_validation(self):
        def generator(): yield 1
        with self.assertRaisesRegex(TypeError,'deferred execution'):
            self.call(train=lambda:generator())
        self.validate.assert_not_called(); self.assertEqual(self.report()['status'],'FAIL')

    def test_approved_synthetic_target_and_empty_hit_rejection(self):
        self.review(); self.config['require_target']=True; self.save()
        @contextmanager
        def registration(include): yield
        gems=SimpleNamespace(use_gems=registration)
        # CPU target stand-in only; production qualification is not generated.
        with patch.object(OperatorPolicy,'reason',return_value=None):
            report=self.call(gems=gems)
            self.assertEqual([r['stage'] for r in report['counts']],['backward','forward'])
            with self.assertRaisesRegex(TargetBlocked,'not observed'):
                self.call(gems=gems,train=lambda:None,report_path=self.root/'empty.json')


if __name__=='__main__': unittest.main()

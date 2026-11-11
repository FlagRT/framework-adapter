"""Unified-entry CPU controls. Fake provider admissions are never hardware evidence."""
from contextlib import contextmanager
from dataclasses import asdict, replace
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F
import _adapter_package
from flagrt_adapter.config import load_config, policies_from_config
from flagrt_adapter.embedding_policy import EmbeddingPolicy, EmbeddingSignature, EmbeddingQualification
from flagrt_adapter.policy import Environment, OperatorPolicy, Capability
from flagrt_adapter.startup import prepare_policies, TargetBlocked
from flagrt_adapter.callback import run_training_callback, CONTRACT_VERSION
from flagrt_adapter.workload import measured_workload
from flagrt_adapter.adapter import FrameworkAdapter


class UnifiedEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.env=Environment(*(['synthetic']*7), backend='ppu', device_type='cuda')
        self.sig=EmbeddingSignature((8,3),(2,3))
        self.raw=json.loads(json.dumps(asdict(self.sig)))
        self.ops={'embedding':{'signatures':[self.raw]}}
        self.config=dict(schema=4, enabled=False, operators=self.ops, records=None,
                         embedding_records=None, workload_reviews=None, require_target=False)
        self.path=self.root/'config.json'
        self.runtime=SimpleNamespace(synchronize=lambda _:None)
        self.calls=[]
        def forward(w,i,*opts):
            self.calls.append('forward'); return torch.ops.aten.embedding.default(w,i,*opts)
        def backward(g,i,n,*opts):
            self.calls.append('backward'); return torch.ops.aten.embedding_backward.default(g,i,n,*opts)
        @contextmanager
        def registration(include): yield
        self.gems=SimpleNamespace(embedding=forward, embedding_backward=backward, use_gems=registration)
        self.workload=measured_workload('synthetic-embedding','train',{'model':'fixture'},
                                      {'steps':1},self.ops)

    def load(self):
        self.path.write_text(json.dumps(self.config)); return load_config(self.path)

    def approve(self):
        evidence=self.root/'evidence.txt'; evidence.write_text('Synthetic CPU fixture only')
        common=dict(evidence=evidence.name,evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
                    environment=asdict(self.env),status='passed',revision=1)
        (self.root/'embedding.json').write_text(json.dumps(dict(schema=1,kind='embedding-dense-no-padding-v1',
            records=[dict(common,signature=self.raw,stages=['forward','backward'])])))
        (self.root/'workload.json').write_text(json.dumps(dict(schema=1,
            reviews=[dict(common,workload=asdict(self.workload))])))
        self.config.update(enabled=True,embedding_records='embedding.json',workload_reviews='workload.json')

    def train(self):
        w=torch.randn(8,3,requires_grad=True)
        F.embedding(torch.tensor([[0,0,7],[3,0,7]]),w).sum().backward()
        return {'steps':1}

    def callback(self, **kw):
        self.load()
        args=dict(contract_version=CONTRACT_VERSION,config_path=self.path,workload=self.workload,
            actual=self.env,runtime=self.runtime,gems=self.gems,train=self.train,
            validate=lambda result:dict(passed=result['steps']==1),report_path=self.root/'result.json')
        args.update(kw); return run_training_callback(**args)

    def test_dependency_free_config_import(self):
        import flagrt_adapter
        env=dict(os.environ,PYTHONPATH=str(Path(flagrt_adapter.__file__).resolve().parents[1]))
        p=subprocess.run([sys.executable,'-c','import flagrt_adapter.config; import sys; assert "torch" not in sys.modules'],
                         env=env,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_exact_config_validation(self):
        good=copy.deepcopy(self.config)
        variants=[]
        for edit in (lambda c:c.update(schema=3),lambda c:c.pop('embedding_records'),
                     lambda c:c.update(embedding_records=123),lambda c:c.pop('workload_reviews'),
                     lambda c:c['operators']['embedding'].update(shapes=[[8,3]]),
                     lambda c:c['operators']['embedding'].update(signatures=[]),
                     lambda c:c['operators']['embedding']['signatures'][0].update(indices_dtype='torch.int32'),
                     lambda c:c['operators']['embedding']['signatures'][0].update(weight_shape=[True,3]),
                     lambda c:c['operators']['embedding']['signatures'].append(copy.deepcopy(self.raw))):
            c=copy.deepcopy(good); edit(c); variants.append(c)
        for c in variants:
            self.config=c
            with self.subTest(config=c), self.assertRaises(ValueError): self.load()

    def test_off_needs_no_provider_or_files(self):
        self.config.update(embedding_records='absent.json',records='absent.json',workload_reviews='absent.json')
        report=self.callback(gems=None)
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['counts'][0]['reason'],'experimental_disabled')
        self.assertFalse(self.calls)

    def test_missing_model_review_retains_native(self):
        self.config['enabled']=True
        report=self.callback()
        self.assertEqual(report['counts'][0]['reason'],'workload_unverified')
        self.assertFalse(self.calls)

    def test_strict_missing_model_review_never_runs(self):
        self.config.update(enabled=True,require_target=True)
        with self.assertRaisesRegex(TargetBlocked,'workload_unverified'):
            self.callback(train=lambda:self.fail('Training must not run'))

    def test_qualification_and_workload_gate(self):
        self.approve(); config,records=self.load()
        policies,report=prepare_policies(config,records,self.env,workload=self.workload)
        self.assertEqual(report['checks'][0]['decision'],'target')
        self.assertTrue(report['workload_required'])
        self.assertIsNone(policies['embedding'].reason(self.env,(self.sig,'cuda')))
        self.assertEqual(policies['embedding'].reason(self.env,(replace(self.sig,indices_shape=(1,6)),'cuda')),'embedding_signature')
        _,report=prepare_policies(config,(),self.env,workload=self.workload)
        self.assertEqual(report['checks'][0]['reason'],'capability_unverified')

    def test_failed_qualification_wins(self):
        self.approve(); config,records=self.load()
        records=records+(replace(records[0],status='failed'),)
        _,report=prepare_policies(config,records,self.env,workload=self.workload)
        self.assertEqual(report['checks'][0]['reason'],'capability_denied')

    def test_changed_operator_contract_invalidates_model_review(self):
        self.approve(); self.config['operators']['embedding']['signatures'][0]['indices_shape']=[1,6]
        config,records=self.load()
        _,report=prepare_policies(config,records,self.env,workload=self.workload)
        self.assertEqual(report['checks'][0]['reason'],'workload_configuration_mismatch')

    def test_provider_block_applies_to_embedding(self):
        self.approve(); config,records=self.load()
        _,report=prepare_policies(config,records,self.env,'provider_missing:flag_gems',workload=self.workload)
        self.assertEqual(report['checks'][0]['reason'],'provider_missing:flag_gems')

    def test_corrupt_embedding_evidence_rejected(self):
        self.approve(); (self.root/'evidence.txt').write_text('corrupted')
        with self.assertRaisesRegex(ValueError,'hash'): self.load()

    def test_approved_callback_counts_and_restoration(self):
        self.approve(); self.config['require_target']=True
        with patch.object(EmbeddingPolicy,'reason',return_value=None):
            report=self.callback()
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(self.calls,['forward','backward'])
        self.assertEqual(report['embedding_gradient_copies'],1)
        self.train(); self.assertEqual(len(self.calls),2)

    def test_mixed_scope_dispatch_without_nested_modes(self):
        policy=lambda name:SimpleNamespace(operator=name,reason=lambda *_:None,strict=False)
        with FrameworkAdapter({'embedding':policy('embedding'),'relu':policy('relu')},
                              self.env,self.runtime,self.gems) as adapter:
            w=torch.randn(8,3,requires_grad=True)
            out=F.relu(F.embedding(torch.tensor([[0,0,7],[3,0,7]]),w))
            out.backward(torch.ones_like(out))
        for op in ('embedding','relu'):
            for stage in ('forward','backward'):
                self.assertEqual(adapter.operator_counts[(op,'flaggems',stage,'completed')],1)
        self.assertEqual(self.calls,['forward','backward'])


if __name__=='__main__': unittest.main()

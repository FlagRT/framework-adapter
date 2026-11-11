"""CPU control tests with a fake native provider; no hardware qualification."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import torch
import torch.nn.functional as F
import _adapter_package
from flagrt_adapter.embedding import (EmbeddingAdapter, EmbeddingPolicy,
    EmbeddingSignature, EmbeddingQualification, load_embedding_records)
from flagrt_adapter.policy import Environment
from flagrt_adapter.startup import TargetBlocked


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.env=Environment(*(['synthetic']*7),backend='ppu',device_type='cuda')
        self.sig=EmbeddingSignature((8,3),(2,3))
        self.cap=EmbeddingQualification(self.env,self.sig,'passed',('forward','backward'),'review')
        self.policy=EmbeddingPolicy(self.env,(self.sig,),(self.cap,),True)
        self.calls=[]
        def fw(w,i,*options):
            self.calls.append('fw'); return torch.ops.aten.embedding.default(w,i,*options)
        def bw(g,i,n,*options):
            self.calls.append('bw'); return torch.ops.aten.embedding_backward.default(g,i,n,*options)
        self.gems=SimpleNamespace(embedding=fw,embedding_backward=bw)
        self.runtime=SimpleNamespace(synchronize=lambda _:None)
        self.weight=torch.randn(8,3,requires_grad=True)
        self.ids=torch.tensor([[0,0,7],[3,0,7]])

    def scope(self, reason=None, strict=False):
        # Explicit fake admission solely for CPU wiring, never a qualification record.
        policy=SimpleNamespace(operator='embedding',strict=strict,reason=lambda *_:reason)
        return EmbeddingAdapter(policy,self.env,self.runtime,self.gems)

    def test_repeated_indices_forward_backward_and_scope_exit(self):
        dy=torch.randn(2,3,3)
        expected=F.embedding(self.ids,self.weight)
        dw,=torch.autograd.grad(expected,self.weight,dy)
        with self.scope() as adapter:
            y=F.embedding(input=self.ids,weight=self.weight)
            y.backward(dy)
        torch.testing.assert_close(y,expected,atol=0,rtol=0)
        torch.testing.assert_close(self.weight.grad,dw,atol=0,rtol=0)
        F.embedding(self.ids,self.weight).sum().backward()
        self.assertEqual(self.calls,['fw','bw'])
        self.assertEqual(adapter.counts[('flaggems','backward','completed')],1)

    def test_nn_embedding_entry(self):
        module=torch.nn.Embedding(8,3)
        with self.scope(): module(self.ids).backward(torch.ones(2,3,3))
        self.assertEqual(self.calls,['fw','bw'])

    def test_policy_switch_and_missing_qualification(self):
        spec=(self.sig,'cuda')
        self.assertIsNone(self.policy.reason(self.env,spec))
        for policy,reason in (
            (replace(self.policy,experimental=False),'experimental_disabled'),
            (replace(self.policy,capabilities=()),'capability_unverified'),
            (replace(self.policy,capabilities=(replace(self.cap,status='failed'),self.cap)),'capability_denied'),
            (replace(self.policy,capabilities=(replace(self.cap,stages=('forward',)),)),'capability_unverified')):
            self.assertEqual(policy.reason(self.env,spec),reason)
            with self.scope(reason) as adapter: F.embedding(self.ids,self.weight).sum().backward()
            self.assertEqual(adapter.counts[('native','forward',reason)],1)
        self.assertFalse(self.calls)

    def test_exact_two_input_signature_and_environment(self):
        self.assertEqual(self.policy.reason(self.env,(replace(self.sig,indices_shape=(1,6)),'cuda')),'embedding_signature')
        self.assertEqual(self.policy.reason(self.env,(replace(self.sig,indices_dtype='torch.int32'),'cuda')),'embedding_signature')
        self.assertEqual(self.policy.reason(replace(self.env,chip='different'),(self.sig,'cuda')),'environment_mismatch')
        self.assertEqual(self.policy.reason(self.env,(self.sig,'cpu')),'device')

    def test_options_native_and_strict_rejection(self):
        for options in ({'padding_idx':0},{'max_norm':1.0},{'scale_grad_by_freq':True},{'sparse':True}):
            with self.subTest(options=options):
                with self.scope() as adapter: F.embedding(self.ids,self.weight,**options)
                self.assertEqual(adapter.counts[('native','forward','embedding_options')],1)
                with self.assertRaises(TargetBlocked):
                    with self.scope(strict=True): F.embedding(self.ids,self.weight,**options)
        self.assertFalse(self.calls)

    def test_layout_native(self):
        with self.scope() as adapter: F.embedding(self.ids.t(),self.weight)
        self.assertEqual(adapter.counts[('native','forward','layout')],1)
        self.assertFalse(self.calls)

    def test_invalid_index_never_reaches_provider(self):
        for n in (-1,8):
            with self.assertRaises(IndexError):
                with self.scope(): F.embedding(torch.full((2,3),n),self.weight)
        self.assertFalse(self.calls)

    def test_nonfinite_weight_native(self):
        weight=self.weight.detach().clone(); weight[0,0]=float('nan')
        with self.scope() as adapter: F.embedding(self.ids,weight)
        self.assertEqual(adapter.counts[('native','forward','nonfinite_input')],1)
        self.assertFalse(self.calls)

    def test_expanded_gradient_materialized_without_value_change(self):
        expected=torch.zeros_like(self.weight)
        expected.index_add_(0,self.ids.flatten(),torch.ones(6,3))
        original=self.gems.embedding_backward
        def require_contiguous(grad,*args):
            self.assertTrue(grad.is_contiguous())
            return original(grad,*args)
        self.gems.embedding_backward=require_contiguous
        with self.scope() as adapter: F.embedding(self.ids,self.weight).sum().backward()
        torch.testing.assert_close(self.weight.grad,expected,atol=0,rtol=0)
        self.assertEqual(self.calls,['fw','bw']);self.assertEqual(adapter.gradient_copies,1)

    def test_nonfinite_gradient_aborts(self):
        with self.assertRaisesRegex(RuntimeError,'Unadmitted'):
            with self.scope() as adapter: F.embedding(self.ids,self.weight).backward(torch.full((2,3,3),float('nan')))
        self.assertEqual(self.calls,['fw']); self.assertTrue(adapter.failed)

    def test_backward_requires_live_scope(self):
        with self.scope(): y=F.embedding(self.ids,self.weight)
        with self.assertRaisesRegex(RuntimeError,'scope'): y.backward(torch.ones_like(y))
        self.assertEqual(self.calls,['fw'])

    def test_target_failure_no_retry(self):
        def fail(*_): raise RuntimeError('injected')
        self.gems.embedding=fail
        with self.assertRaisesRegex(RuntimeError,'injected'):
            with self.scope() as adapter: F.embedding(self.ids,self.weight)
        self.assertTrue(adapter.failed)
        self.assertEqual(adapter.counts[('flaggems','forward','error_no_retry')],1)
        with self.assertRaisesRegex(RuntimeError,'Failed'): adapter.__enter__()

    def test_bad_target_output_rejected(self):
        self.gems.embedding=lambda *_: torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError,'contract'):
            with self.scope(): F.embedding(self.ids,self.weight)

    def test_record_bundle_hash_and_signature(self):
        with TemporaryDirectory() as root:
            root=Path(root); evidence=root/'result.json'; evidence.write_text('{}')
            item=dict(environment=asdict(self.env),signature={**asdict(self.sig),
                'weight_shape':list(self.sig.weight_shape),'indices_shape':list(self.sig.indices_shape)},
                status='passed',stages=['forward','backward'],evidence='result.json',
                evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),revision=1)
            data=dict(schema=1,kind='embedding-dense-no-padding-v1',records=[item])
            path=root/'records.json'; path.write_text(json.dumps(data))
            self.assertEqual(load_embedding_records(path)[0].signature,self.sig)
            item['signature']['indices_shape']=[True,3]; path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'signature'): load_embedding_records(path)
            item['signature']['indices_shape']=[2,3]; path.write_text(json.dumps(data))
            evidence.write_text('changed')
            with self.assertRaisesRegex(ValueError,'hash'): load_embedding_records(path)


if __name__=='__main__': unittest.main()

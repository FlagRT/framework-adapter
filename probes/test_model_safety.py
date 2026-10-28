"""Small model CPU controls, including injected failures. No real target kernel."""
from contextlib import contextmanager
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F
import _adapter_package
from flagrt_adapter import Environment, OperatorPolicy
from flagrt_adapter.bridge import ElementwiseAdapter


class GatedMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=torch.nn.Linear(8,16); self.value=torch.nn.Linear(8,16)
        self.out=torch.nn.Linear(16,2)
    def forward(self,x):
        return self.out(torch.sigmoid(self.gate(x))*torch.tanh(self.value(x)))


class ModelSafetyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.env=Environment(*(['synthetic']*7))
        self.names=('silu','sigmoid','tanh')
        self.registrations=[]
        @contextmanager
        def registration(include):
            self.registrations.append(tuple(include)); yield
        self.gems=SimpleNamespace(use_gems=registration)
        self.runtime=SimpleNamespace(synchronize=lambda _:None)

    def scope(self,forced=True):
        policies={op:SimpleNamespace(operator=op,reason=lambda *_:None) if forced else
                  OperatorPolicy(self.env,((4,16),),operator=op) for op in self.names}
        return ElementwiseAdapter(policies,self.env,self.runtime,self.gems)

    def test_tanh_saved_output_and_variants(self):
        for func in (F.tanh,torch.tanh,torch.nn.Tanh()):
            x=torch.randn(4,16,requires_grad=True); dy=torch.randn_like(x)
            ref=func(x); refg,=torch.autograd.grad(ref,x,dy)
            with self.scope() as scope:
                y=func(x); g,=torch.autograd.grad(y,x,dy)
            torch.testing.assert_close(y,ref,atol=0,rtol=0)
            torch.testing.assert_close(g,refg,atol=0,rtol=0)
            self.assertEqual(scope.operator_counts[('tanh','flaggems','backward','completed')],1)

    def test_two_models_three_step_trajectories(self):
        models=[torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.Tanh(),torch.nn.Linear(16,2)),GatedMLP()]
        for initial in models:
            snapshots=[]
            data=torch.randn(4,8); label=torch.randn(4,2)
            for forced in (False,True):
                model=copy.deepcopy(initial); optimizer=torch.optim.SGD(model.parameters(),lr=.01)
                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    with self.scope(forced) as scope:
                        loss=(model(data)-label).square().mean(); loss.backward()
                    optimizer.step()
                    state=[p.detach().clone() for p in model.parameters()]
                    if not forced: snapshots.append(state)
                    else:
                        for a,b in zip(state,snapshots[step]): torch.testing.assert_close(a,b,atol=0,rtol=0)
                        self.assertGreater(sum(v for k,v in scope.operator_counts.items() if k[1]=='flaggems'),0)

    def failure(self,kind):
        model=GatedMLP(); optimizer=torch.optim.SGD(model.parameters(),lr=.01)
        initial=[p.detach().clone() for p in model.parameters()]
        scope=self.scope(); original=scope.target
        def target(stage,x,grad=None,operator='silu'):
            if stage==kind:
                scope.failed=True; scope.record('flaggems',stage,'error_no_retry',operator)
                raise RuntimeError('injected '+kind)
            return original(stage,x,grad,operator)
        scope.target=target
        if kind=='restore':
            @contextmanager
            def broken(include):
                yield
                raise RuntimeError('injected restore')
            self.gems.use_gems=broken
        with patch.object(optimizer,'step',wraps=optimizer.step) as step:
            with self.assertRaisesRegex(RuntimeError,'injected'):
                with scope:
                    loss=model(torch.randn(4,8)).square().mean(); loss.backward(); optimizer.step()
            step.assert_not_called()
        for a,b in zip(initial,model.parameters()): torch.testing.assert_close(a,b,atol=0,rtol=0)
        self.assertTrue(scope.failed)
        self.assertFalse(any(k[1]=='native' for k in scope.operator_counts))
        with self.assertRaises(RuntimeError): scope.__enter__()

    def test_forward_failure_no_optimizer_step(self): self.failure('forward')
    def test_backward_failure_no_optimizer_step(self): self.failure('backward')
    def test_restore_failure_no_optimizer_step(self): self.failure('restore')


if __name__=='__main__': unittest.main()

import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from flagrt_adapter.step_guard import StepCoordinator, TrainingStepGuard, PeerStepFailed


def fake_torch():
    class Tensor:
        def backward(self):
            if getattr(self, 'fail', False):
                raise RuntimeError('backward failure')
    class AdamW:
        def __init__(self): self.calls=0
        def step(self): self.calls+=1
    return SimpleNamespace(Tensor=Tensor,optim=SimpleNamespace(AdamW=AdamW))


def worker(root, rank, mode, queue):
    torch=fake_torch(); opt=None; x=torch.Tensor()
    old=(torch.Tensor.backward,torch.optim.AdamW.step)
    coord=StepCoordinator(root,rank,timeout=1,run_id='test-run')
    outcome='pass'
    try:
        with TrainingStepGuard(torch,lambda:None,coord):
            opt=torch.optim.AdamW()
            for _ in range(3):
                if rank==0 and mode=='forward': raise RuntimeError('forward failure')
                if rank==0 and mode=='backward': x.fail=True
                x.backward()
                if rank==0 and mode=='pre-update': raise RuntimeError('communication failure')
                opt.step()
    except BaseException as exc:
        outcome=type(exc).__name__
    queue.put((rank,outcome,opt.calls,old==(torch.Tensor.backward,torch.optim.AdamW.step)))


def real_worker(root, rank, queue):
    import torch
    from torch.overrides import TorchFunctionMode
    class Passthrough(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            return func(*args,**(kwargs or {}))
    original=(torch.Tensor.backward,torch.optim.AdamW.__init__)
    coord=StepCoordinator(root,rank,timeout=5,run_id='real-test')
    with TrainingStepGuard(torch,lambda:None,coord) as guard, Passthrough():
        parameter=torch.tensor([1.0],requires_grad=True)
        opt=torch.optim.AdamW([parameter],lr=.01)
        for _ in range(3):
            opt.zero_grad(); (parameter**2).sum().backward(); opt.step()
    queue.put((rank,guard.step,original==(torch.Tensor.backward,torch.optim.AdamW.__init__)))


class GuardTests(unittest.TestCase):
    def pair(self,mode):
        with tempfile.TemporaryDirectory() as tmp:
            ctx=mp.get_context('spawn'); queue=ctx.Queue()
            processes=[ctx.Process(target=worker,args=(tmp,r,mode,queue)) for r in (0,1)]
            try:
                for p in processes: p.start()
                rows=[queue.get(timeout=10) for _ in processes]
                for p in processes:
                    p.join(5); self.assertEqual(p.exitcode,0)
                return sorted(rows)
            finally:
                for p in processes:
                    if p.is_alive(): p.terminate(); p.join(5)
                queue.close()
    def test_normal_three_steps(self):
        self.assertEqual(self.pair('normal'),[(0,'pass',3,True),(1,'pass',3,True)])
    def test_forward_failure(self):
        for _,outcome,calls,restored in self.pair('forward'):
            self.assertNotEqual(outcome,'pass'); self.assertEqual(calls,0); self.assertTrue(restored)
    def test_backward_failure(self):
        for _,outcome,calls,restored in self.pair('backward'):
            self.assertNotEqual(outcome,'pass'); self.assertEqual(calls,0); self.assertTrue(restored)
    def test_failure_between_gates(self):
        for _,outcome,calls,restored in self.pair('pre-update'):
            self.assertNotEqual(outcome,'pass'); self.assertEqual(calls,0); self.assertTrue(restored)
    def test_missing_peer_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=StepCoordinator(tmp,0,timeout=.03,run_id='test')
            with self.assertRaises(PeerStepFailed): c.ready('backward',0)
            self.assertTrue((c.own/'ABORT').exists())
    def test_stale_rank_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            StepCoordinator(tmp,0,run_id='test')
            with self.assertRaises(FileExistsError): StepCoordinator(tmp,0,run_id='new')
    def test_stale_peer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=StepCoordinator(tmp,1,run_id='old')
            (old.own/'backward-0').touch()
            current=StepCoordinator(tmp,0,run_id='new')
            with self.assertRaisesRegex(PeerStepFailed,'another run'): current.ready('backward',0)
    def test_step_without_backward(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch=fake_torch(); opt=None
            with self.assertRaises(PeerStepFailed):
                with TrainingStepGuard(torch,lambda:None,StepCoordinator(tmp,0,run_id='x')):
                    opt=torch.optim.AdamW()
                    opt.step()
            self.assertEqual(opt.calls,0)
    def test_abort_prevents_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=StepCoordinator(tmp,0,run_id='x'); c.abort('x')
            with self.assertRaises(PeerStepFailed): c.ready('update',0)
    def test_invalid_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kw in ({'world_size':3},{'timeout':0},{'timeout':float('nan')},{'run_id':''}):
                with self.subTest(kw=kw),self.assertRaises(ValueError):
                    StepCoordinator(tmp,0,**({'run_id':'x'}|kw))
    def test_sync_error_publishes_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch=fake_torch(); coord=StepCoordinator(tmp,0,run_id='x')
            def sync(): raise RuntimeError('device error')
            with self.assertRaises(RuntimeError):
                with TrainingStepGuard(torch,sync,coord): torch.Tensor().backward()
            self.assertTrue((coord.own/'ABORT').exists())

    def test_real_torch_mode_and_optimizer_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx=mp.get_context('spawn'); queue=ctx.Queue()
            processes=[ctx.Process(target=real_worker,args=(tmp,r,queue)) for r in (0,1)]
            try:
                for p in processes: p.start()
                self.assertEqual(sorted(queue.get(timeout=30) for _ in processes),[(0,3,True),(1,3,True)])
                for p in processes:
                    p.join(5); self.assertEqual(p.exitcode,0)
            finally:
                for p in processes:
                    if p.is_alive(): p.terminate(); p.join(5)
                queue.close()


if __name__=='__main__': unittest.main()

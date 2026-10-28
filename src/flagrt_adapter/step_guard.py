"""Fail-closed pre-update gates for the pinned single-host, two-rank eager leg.

Uses a fresh shared local directory, not the gradient communicator. This is not
transactional optimizer rollback: failures after update release require restart.
"""
import json
import math
from pathlib import Path
import time


class PeerStepFailed(RuntimeError):
    pass


class StepCoordinator:
    def __init__(self, root, rank, world_size=2, timeout=30.0, *, run_id):
        if world_size != 2 or rank not in (0, 1):
            raise ValueError('Only two local ranks are supported')
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError('Timeout must be finite and in (0,120]')
        if not isinstance(run_id, str) or not run_id or run_id == 'none':
            raise ValueError('A unique launcher run ID is required')
        self.run_id = run_id
        self.root = Path(root)
        self.rank, self.world_size, self.timeout = rank, world_size, timeout
        self.root.mkdir(parents=True, exist_ok=True)
        # Each rank claims its directory once; stale runs cannot silently pass.
        self.own = self.root / f'rank{rank}'
        self.own.mkdir()
        with (self.own / 'run-id').open('x') as f:
            f.write(run_id)
        self.waits = []

    def abort(self, reason):
        # Existence alone means abort. Exclusive creation is safe for both ranks.
        try:
            with (self.own / 'ABORT').open('x') as f:
                f.write(str(reason)[:256])
        except FileExistsError:
            pass

    def check(self):
        for rank in range(self.world_size):
            if (self.root / f'rank{rank}' / 'ABORT').exists():
                raise PeerStepFailed(f'Abort from rank {rank}; no further update allowed')

    def ready(self, phase, step):
        if phase not in ('backward', 'update') or not isinstance(step, int) or step < 0:
            raise ValueError('Invalid phase or step')
        self.check()
        name = f'{phase}-{step}'
        # A marker carries no payload: atomic exclusive creation is publication.
        with (self.own / name).open('x'):
            pass
        started = time.monotonic()
        while True:
            self.check()
            if all((self.root / f'rank{r}' / name).is_file() for r in range(self.world_size)):
                if any((self.root / f'rank{r}' / 'run-id').read_text() != self.run_id
                       for r in range(self.world_size)):
                    self.abort('stale_peer')
                    raise PeerStepFailed('Peer marker belongs to another run')
                self.check()
                self.waits.append(dict(phase=phase, step=step, seconds=time.monotonic()-started))
                return
            if time.monotonic()-started >= self.timeout:
                self.abort('peer_timeout')
                raise PeerStepFailed(f'Timeout waiting for peer at {name}')
            time.sleep(.01)


class TrainingStepGuard:
    """Scoped hooks only for Tensor.backward + AdamW.step in the pinned entry."""
    def __init__(self, torch, synchronize, coordinator):
        self.torch, self.synchronize, self.coordinator = torch, synchronize, coordinator
        self.step = 0
        self.phase = 'start'
        self.completed = False
        self.in_backward = False
        self.optimizers = []

    def __enter__(self):
        self.old_backward = self.torch.Tensor.backward
        self.old_init = self.torch.optim.AdamW.__init__

        def backward(tensor, *args, **kwargs):
            # Tensor.backward redispatches through __torch_function__; count the
            # outer logical call only, without disabling the adapter mode.
            if self.in_backward:
                return self.old_backward(tensor, *args, **kwargs)
            try:
                if self.phase != 'start':
                    raise PeerStepFailed('Expected one backward per optimizer step')
                self.coordinator.check()
                self.in_backward = True
                try:
                    value = self.old_backward(tensor, *args, **kwargs)
                finally:
                    self.in_backward = False
                self.synchronize()
                self.coordinator.ready('backward', self.step)
                self.phase = 'backward_ready'
                return value
            except BaseException as exc:
                self.coordinator.abort(type(exc).__name__)
                raise

        def step(original, *args, **kwargs):
            try:
                if self.phase != 'backward_ready':
                    raise PeerStepFailed('Optimizer requires successful backward gate')
                # Wait for queued gradient communication before claiming readiness.
                self.synchronize()
                self.coordinator.ready('update', self.step)
                self.coordinator.check()
                value = original(*args, **kwargs)
                self.synchronize()
                self.step += 1
                self.phase = 'start'
                return value
            except BaseException as exc:
                self.coordinator.abort(type(exc).__name__)
                raise

        def initialize(optimizer, *args, **kwargs):
            self.old_init(optimizer, *args, **kwargs)
            # Optimizer.__init__ installs profiler wrappers on class.step.
            # Wrap the final bound instance method instead of competing with it.
            original = optimizer.step
            had_instance = 'step' in optimizer.__dict__
            prior_instance = optimizer.__dict__.get('step')
            def guarded_step(*a, **kw): return step(original, *a, **kw)
            optimizer.step = guarded_step
            self.optimizers.append((optimizer, guarded_step, had_instance, prior_instance))

        self.wrapped_backward, self.wrapped_init = backward, initialize
        self.torch.Tensor.backward = backward
        self.torch.optim.AdamW.__init__ = initialize
        return self

    def __exit__(self, kind, exc, tb):
        if exc is not None:
            self.coordinator.abort(kind.__name__)
        incomplete = exc is None and self.phase != 'start'
        if incomplete:
            self.coordinator.abort('incomplete_step')
        restored = (self.torch.Tensor.backward is self.wrapped_backward and
                    self.torch.optim.AdamW.__init__ is self.wrapped_init)
        self.torch.Tensor.backward = self.old_backward
        self.torch.optim.AdamW.__init__ = self.old_init
        for optimizer, wrapped, had_instance, prior in self.optimizers:
            restored = restored and optimizer.step is wrapped
            if had_instance:
                optimizer.step = prior
            else:
                del optimizer.step
        if not restored:
            self.coordinator.abort('hook_conflict')
        self.completed = exc is None and not incomplete and restored
        report = dict(status='PASS' if self.completed else 'FAIL', rank=self.coordinator.rank,
                      steps=self.step, phase=self.phase, hooks_restored=restored,
                      waits=self.coordinator.waits, scope='single-host pre-update gate; no rollback')
        with (self.coordinator.own / 'report.json').open('x') as f:
            json.dump(report, f, indent=2)
        if exc is None and (incomplete or not restored):
            raise PeerStepFailed('Incomplete step or guard hook conflict')
        return False

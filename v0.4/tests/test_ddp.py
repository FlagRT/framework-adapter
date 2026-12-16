"""A local two-rank CPU test. No accelerator, external rendezvous or persistent state."""
from datetime import timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel as DDP

import flagrt_adapter as fa


def worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=2, rank=rank,
                            timeout=timedelta(seconds=15))
    try:
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(3, 4), nn.SiLU(), nn.Linear(4, 1))
        reference = nn.Sequential(nn.Linear(3, 4), nn.SiLU(), nn.Linear(4, 1))
        reference.load_state_dict(model.state_dict())
        batches = [torch.ones(2, 3)*k for k in (1, 2)]
        reference(torch.cat(batches)).mean().backward()
        with fa.attach(model, config=fa.cpu_control(include_weights=True)) as run:
            wrapped = DDP(model)
            wrapped(batches[rank]).mean().backward()
            for p, ref in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad, ref.grad)
        assert run.report()["ops"]["silu"]["target"] == 1
        assert run.report()["ops"]["linear"]["target"] == 2
        assert all("forward" not in vars(layer) for layer in model)
        with unittest.TestCase().assertRaisesRegex(ValueError, "before standard DDP"):
            with fa.attach(wrapped):
                pass
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_gloo_available(), "requires PyTorch Gloo")
class DDPTest(unittest.TestCase):
    def test_two_local_ranks(self):
        interface = "lo0" if sys.platform == "darwin" else "lo"
        with TemporaryDirectory() as tmp, patch.dict(os.environ, GLOO_SOCKET_IFNAME=interface):
            url = (Path(tmp).resolve() / "rendezvous").as_uri()
            torch.multiprocessing.spawn(worker, (url,), nprocs=2, join=True)

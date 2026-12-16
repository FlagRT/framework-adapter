from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import flagrt_adapter as fa
from flagrt_adapter.audit import Workload


def cfg(**overrides):
    base = fa.cpu_control()
    return replace(base, rules=(replace(base.rules[0], **overrides),))


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.SiLU()
        self.x = torch.randn(2, 3, requires_grad=True)

    def test_hot_path_and_restore(self):
        model = self.model
        with fa.attach(model, config=cfg()) as s:
            with (patch("flagrt_adapter.rules.import_module", side_effect=AssertionError),
                  patch("inspect.Signature.bind", side_effect=AssertionError),
                  patch("torch._C._dispatch_dump_table", side_effect=AssertionError),
                  patch("torch.isfinite", side_effect=AssertionError),
                  patch("torch.Tensor.item", side_effect=AssertionError),
                  patch("torch.cuda.synchronize", side_effect=AssertionError)):
                model(input=self.x)
                model(torch.randn(7, 4, 32))
        self.assertNotIn("forward", vars(model))
        self.assertEqual(s.report()["ops"]["silu"]["target"], 2)

    def test_disable_and_default(self):
        for config, setting, reason in [(cfg(), "0", "disabled"), (None, "1", "no_capability")]:
            with patch.dict(os.environ, FLAGRT_ADAPTER_ENABLED=setting):
                with fa.attach(self.model, config=config) as s:
                    out = self.model(self.x)
            torch.testing.assert_close(out, self.model(self.x))
            self.assertEqual(s.report()["ops"]["silu"]["native"], {reason: 1})

    def test_opt_in_is_a_preference_not_permission(self):
        for config, reason in [
            (cfg(verified=False), "unverified"),
            (cfg(backward=False), "no_backward"),
            (replace(cfg(), image="unknown"), "no_capability"),
            (cfg(blocked_widths=(3,)), "blacklist"),
            (cfg(dtypes=(torch.float64,)), "dtype"),
            (cfg(max_elements=5), "shape"),
        ]:
            rule = replace(config.rules[0], prefer_native=True)
            request = replace(config, rules=(rule,), opt_in=("silu",))
            with self.subTest(reason=reason), fa.attach(self.model, config=request) as s:
                torch.testing.assert_close(self.model(self.x), nn.functional.silu(self.x))
            self.assertEqual(s.report()["summary"], {
                "calls": 1, "native": 1, "target": 0, "errors": 0, "native_reasons": {reason: 1}})

    def test_preference_scoped_per_family_and_switch(self):
        model = nn.Sequential(nn.SiLU(), nn.Sigmoid())
        base = fa.cpu_control()
        config = replace(base, opt_in=("sigmoid",),
                         rules=tuple(replace(r, prefer_native=True) for r in base.rules))
        with fa.attach(model, config=config) as s:
            model(self.x)
        self.assertEqual(s.report()["policy"], {"silu": "prefer_native", "sigmoid": "opt_in"})
        with patch.dict(os.environ, FLAGRT_ADAPTER_OPT_IN="silu"):
            with fa.attach(model, config=config) as s:
                os.environ["FLAGRT_ADAPTER_OPT_IN"] = "sigmoid"
                model(self.x)
            self.assertEqual(s.report()["policy"], {"silu": "opt_in", "sigmoid": "prefer_native"})
            self.assertEqual(s.report()["summary"], {
                "calls": 2, "native": 1, "target": 1, "errors": 0,
                "native_reasons": {"prefer_native": 1}})
            with fa.attach(model, enabled=False, config=config) as s:
                model(self.x)
            self.assertEqual(s.report()["summary"]["native_reasons"], {"disabled": 2})
        with (patch.dict(os.environ, FLAGRT_ADAPTER_OPT_IN="*"),
              self.assertRaisesRegex(ValueError, "opt_in"), fa.attach(model, config=config)):
            self.fail()
        self.assertNotIn("forward", vars(model[0]))

    def test_unapproved_provider_is_not_imported(self):
        config = replace(cfg(prefer_native=True), provider="flag_gems")
        with (patch("flagrt_adapter.rules.metadata.version", return_value=str(torch.__version__)),
              patch("flagrt_adapter.rules.import_module", side_effect=AssertionError)):
            with fa.attach(self.model, config=config) as s:
                self.model(self.x)
            self.assertEqual(s.report()["policy"]["silu"], "prefer_native")

    def test_rules(self):
        for config, x, reason in [
            (replace(cfg(), image="other"), self.x, "no_capability"),
            (cfg(backward=False), self.x, "no_backward"),
            (cfg(prefer_native=True), self.x, "prefer_native"),
            (cfg(blocked_widths=(3,)), self.x, "blacklist"),
            (cfg(width=(1, 2)), self.x, "width"),
            (cfg(max_elements=5), self.x, "shape"),
            (cfg(ranks=(3,)), self.x, "shape"),
            (cfg(dtypes=(torch.float64,)), self.x, "dtype"),
            (cfg(), self.x.T, "layout"),
        ]:
            with self.subTest(reason=reason), fa.attach(self.model, config=config) as s:
                torch.testing.assert_close(self.model(x), nn.functional.silu(x))
                self.assertEqual(s.report()["ops"]["silu"]["native"], {reason: 1})
        with fa.attach(self.model, config=cfg(contiguous_copy=True)) as s:
            self.model(self.x.T).sum().backward()
        self.assertEqual(s.report()["ops"]["silu"]["target"], 1)

    def test_inference_grad_and_autocast(self):
        with fa.attach(self.model, config=cfg(backward=False), phase="inference") as s:
            self.model(self.x)
            with torch.inference_mode():
                self.model(self.x)
        self.assertEqual(s.report()["ops"]["silu"],
                         {"native": {"grad_enabled": 1}, "target": 1, "errors": 0})
        with fa.attach(self.model, config=cfg(autocast=False)) as s, torch.autocast("cpu"):
            self.model(self.x)
        self.assertEqual(s.report()["ops"]["silu"]["native"], {"autocast": 1})

    def test_checkpoint_grad_and_hooks(self):
        for reentrant in (False, True):
            model = nn.Sequential(nn.Linear(3, 4), nn.SiLU(), nn.Linear(4, 2))
            before = tuple(map(id, model.parameters()))
            seen = []
            model[1].register_forward_hook(lambda *args: seen.append(1))
            model[1].register_full_backward_hook(lambda *args: seen.append(2))
            with torch.autocast("cpu"):
                expected = torch.autograd.grad(model(self.x).sum(), self.x)[0]
            seen.clear()
            self.x.grad = None
            with fa.attach(model, config=cfg()) as s:
                with torch.autocast("cpu"):
                    result = checkpoint(model, self.x, use_reentrant=reentrant)
                result.sum().backward()
            torch.testing.assert_close(self.x.grad, expected)
            self.assertIn(2, seen)
            self.assertEqual(before, tuple(map(id, model.parameters())))
            self.assertEqual(s.report()["ops"]["silu"]["target"], 2)

    def test_error_is_not_retried_even_when_swallowed(self):
        broken = unittest.mock.Mock(side_effect=ValueError("kernel error"))
        with (patch("flagrt_adapter.binding.resolve", return_value={
                "silu": (broken, cfg().rules[0], None)}),
              patch.object(nn.SiLU, "forward", side_effect=AssertionError),
              self.assertRaisesRegex(RuntimeError, "caught inside")):
            with fa.attach(self.model, config=cfg()) as s:
                with self.assertRaisesRegex(ValueError, "kernel error"):
                    self.model(self.x)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    self.model(self.x)
        self.assertEqual(broken.call_count, 1)
        self.assertTrue(s.report()["failed"])
        self.assertNotIn("forward", vars(self.model))

    def test_nonmodule_and_inplace(self):
        other = nn.SiLU(inplace=True)
        with fa.attach(other, config=cfg()) as s:
            nn.functional.silu(self.x)
            a = self.x.detach().clone()
            self.assertIs(other(a), a)
        self.assertEqual(s.report()["ops"]["silu"]["native"], {"inplace": 1})

    def test_conflict_is_transactional(self):
        model = nn.Sequential(self.model, nn.SiLU())
        model[1].forward = lambda x: x
        with self.assertRaises(RuntimeError), fa.attach(model, config=cfg()):
            self.fail()
        self.assertNotIn("forward", vars(self.model))
        with fa.attach(self.model, config=cfg()):
            with self.assertRaises(RuntimeError), fa.attach(self.model, config=cfg()):
                self.fail()

    def test_threads(self):
        with fa.attach(self.model, config=cfg()) as s, ThreadPoolExecutor(3) as pool:
            list(pool.map(self.model, [self.x] * 80))
        self.assertEqual(s.report()["ops"]["silu"]["target"], 80)

    def test_runtime_context(self):
        rt = unittest.mock.Mock()
        rt.current.return_value = SimpleNamespace(name="ascend", device_type="npu")
        with fa.attach(self.model, runtime=rt, config=cfg()) as s:
            self.model(self.x)
        rt.current.assert_called_once_with()
        self.assertEqual(s.report()["ops"]["silu"]["native"], {"control_cpu_only": 1})
        self.assertFalse(rt.synchronize.called)

    def test_external_provider_resolved_once_and_missing(self):
        config = replace(cfg(), provider="flag_gems")
        model = nn.Sequential(nn.SiLU(), nn.SiLU())
        with (patch("flagrt_adapter.rules.metadata.version", return_value=torch.__version__),
              patch("flagrt_adapter.rules.import_module",
                    return_value=SimpleNamespace(silu=torch.nn.functional.silu)) as load):
            with fa.attach(model, config=config) as s:
                model(self.x)
                model(self.x)
            load.assert_called_once_with("flag_gems")
            self.assertEqual(s.report()["ops"]["silu"]["target"], 4)
            load.side_effect = ModuleNotFoundError("missing optional dependency")
            with fa.attach(model, config=config) as s:
                model(self.x)
            self.assertEqual(s.report()["ops"]["silu"]["native"], {"provider_unavailable": 2})

    def test_sharding_is_not_rebound(self):
        self.model._is_fsdp_managed_module = True
        with self.assertRaises(ValueError), fa.attach(self.model, config=cfg()):
            self.fail()
        self.assertNotIn("forward", vars(self.model))

    def test_embedding_linear_control_preserves_parameters_and_gradients(self):
        model = nn.Sequential(nn.Embedding(7, 4, padding_idx=0), nn.Linear(4, 3),
                              nn.SiLU(), nn.Linear(3, 2, bias=False))
        ids = torch.tensor([[0, 1, 1], [2, 3, 0]])
        params = tuple(model.parameters())
        expected = model(ids)
        grads = torch.autograd.grad(expected.sum(), params)
        with fa.attach(model, config=fa.cpu_control(include_weights=True)) as s:
            result = model(ids)
            result.sum().backward()
        torch.testing.assert_close(result, expected)
        self.assertEqual(s.report()["summary"]["target"], 4)
        self.assertEqual(s.report()["ops"]["linear"]["target"], 2)
        for original, p, grad in zip(params, model.parameters(), grads):
            self.assertIs(original, p)
            torch.testing.assert_close(p.grad, grad)
        torch.testing.assert_close(model[0].weight.grad[0], torch.zeros(4))
        self.assertFalse(any("forward" in vars(m) for m in model.modules()))
        with (fa.attach(model, config=fa.cpu_control(include_weights=True),
                        phase="inference") as s, torch.inference_mode()):
            torch.testing.assert_close(model(ids.int()), expected)
        self.assertEqual(s.report()["summary"]["target"], 4)

    def test_weighted_defaults_and_unsupported_options(self):
        layer = nn.Embedding(8, 4, max_norm=1.0)
        with fa.attach(layer, config=fa.cpu_control()) as s:
            self.assertNotIn("forward", vars(layer))
        self.assertEqual(s.report()["summary"]["calls"], 0)
        with fa.attach(layer, config=fa.cpu_control(include_weights=True)) as s:
            layer(torch.tensor([2]))
        self.assertEqual(s.report()["summary"]["native_reasons"], {"embedding_options": 1})
        provider = replace(fa.cpu_control(include_weights=True), provider="flag_gems",
                           opt_in=("linear", "embedding"))
        with (patch("flagrt_adapter.rules.metadata.version", return_value=str(torch.__version__)),
              patch("flagrt_adapter.rules.import_module", side_effect=AssertionError),
              fa.attach(nn.Sequential(layer, nn.Linear(4, 3)), config=provider) as s):
            self.assertEqual(s.report()["policy"], dict(embedding="provider_not_adapted",
                                                         linear="provider_not_adapted"))

    def test_qwen_norm_binding_dense_upstream_and_restore(self):
        # Exercise the provider ABI without requiring Transformers or vendor libraries.
        class Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(8), requires_grad=False)
                self.variance_epsilon = 1e-6

            def forward(self, hidden_states):
                return nn.functional.rms_norm(hidden_states, (8,), self.weight, self.variance_epsilon)

        model = Norm()
        rule = replace(cfg().rules[0], op="rms_norm", prefer_native=True)
        conf = replace(cfg(), rules=(rule,), qwen3_rms_norm=True,
                       provider="flag_gems", opt_in=("rms_norm",))
        seen = []

        def provider(x, shape, w, eps):
            y = nn.functional.rms_norm(x, shape, w, eps)
            if y.requires_grad:
                y.register_hook(lambda dy: seen.append(dy.is_contiguous()))
            return y

        lib = SimpleNamespace(Qwen3RMSNorm=Norm, rms_norm=provider)
        x = torch.randn(2, 4, 3, 8, requires_grad=True)
        dy = torch.randn(2, 3, 4, 8).transpose(1, 2)
        expected = torch.autograd.grad(model(x), x, dy)[0]
        with (patch("flagrt_adapter.rules.metadata.version", return_value=str(torch.__version__)),
              patch("flagrt_adapter.rules.import_module", return_value=lib) as resolve):
            with fa.attach(model, config=conf) as s:
                resolve.side_effect = AssertionError
                model(hidden_states=x).backward(dy)
                model(torch.randn(3, 9, 8))
            resolve.side_effect = None
            self.assertEqual(resolve.call_count, 2)
            self.assertEqual(s.report()["ops"]["rms_norm"]["target"], 2)
            self.assertEqual(seen, [True])
            torch.testing.assert_close(x.grad, expected)
            self.assertNotIn("forward", vars(model))
            model.weight.requires_grad_(True)
            with fa.attach(model, config=conf) as s:
                model(x).sum().backward()
            self.assertEqual(s.report()["summary"]["native_reasons"], {"norm_parameters": 1})
            self.assertIsNotNone(model.weight.grad)

    def test_audit_only(self):
        audit = Workload("a"*64, "a"*64, {"": (((2, 3), torch.float32),)})
        with fa.attach(self.model, config=cfg(), mode="audit", workload=audit):
            self.model(self.x)
        with self.assertRaises(ValueError), fa.attach(self.model, mode="audit"):
            self.fail()
        for x, error in [(torch.ones(3, 3), ValueError),
                         (torch.full((2, 3), float("inf")), FloatingPointError)]:
            with (self.assertRaises(error),
                  fa.attach(self.model, config=cfg(), mode="audit", workload=audit)):
                self.model(x)
        self.assertNotIn("forward", vars(self.model))

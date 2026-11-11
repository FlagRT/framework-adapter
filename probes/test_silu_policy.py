"""CPU-only policy tests; no torch import or accelerator execution."""
from dataclasses import replace
import unittest
from silu_policy import Capability, Environment, InputSpec, SiluPolicy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment("910C", "2.10.0+cpu", "2.10.0", "locked-test-revision",
                               "test-image", "test-triton", "test-build")
        self.spec = InputSpec("npu", "torch.float32", (1, 32, 3072), True)
        self.capability = Capability(self.env, "silu", self.spec.dtype, self.spec.shape,
                                     ("forward", "backward"), "test-only-evidence", "passed")
        self.policy = SiluPolicy(self.env, ((1, 32, 3072),), experimental=True,
                                 capabilities=(self.capability,))

    def test_admitted_experimental_case(self):
        self.assertIsNone(self.policy.reason(self.env, self.spec))

    def test_default_closed(self):
        self.assertEqual(replace(self.policy, experimental=False).reason(self.env, self.spec),
                         "experimental_disabled")

    def test_environment_fields(self):
        for field in self.env.__dict__:
            with self.subTest(field=field):
                self.assertEqual(self.policy.reason(replace(self.env, **{field: "other"}), self.spec),
                                 "environment_mismatch")

    def test_input_rejections(self):
        for changes, reason in [({"device": "cpu"}, "device"),
                                ({"dtype": "torch.bfloat16"}, "dtype"),
                                ({"shape": (2, 32, 3072)}, "shape"),
                                ({"shape": ()}, "empty_or_scalar"),
                                ({"shape": (0, 32, 3072)}, "empty_or_scalar"),
                                ({"contiguous": False}, "layout"),
                                ({"strided": False}, "layout"),
                                ({"exact_tensor": False}, "tensor_subclass"),
                                ({"inplace": True}, "inplace"),
                                ({"autocast": True}, "autocast")]:
            with self.subTest(changes=changes):
                self.assertEqual(self.policy.reason(self.env, replace(self.spec, **changes)), reason)

    def test_empty_allowlist(self):
        self.assertEqual(replace(self.policy, shapes=()).reason(self.env, self.spec), "shape")

    def test_incomplete_identity_even_when_expected_matches(self):
        for field in self.env.__dict__:
            env = replace(self.env, **{field: ""})
            self.assertEqual(replace(self.policy, expected=env).reason(env, self.spec),
                             "environment_unverified")

    def test_missing_or_stale_evidence(self):
        for changes in ({"status": "unknown"}, {"revision": 0}, {"evidence": ""},
                        {"stages": ("forward",)}, {"operator": "gelu"},
                        {"shape": (2, 3)}, {"dtype": "torch.float16"}):
            with self.subTest(changes=changes):
                policy = replace(self.policy, capabilities=(replace(self.capability, **changes),))
                self.assertEqual(policy.reason(self.env, self.spec), "capability_unverified")
        self.assertEqual(replace(self.policy, capabilities=()).reason(self.env, self.spec),
                         "capability_unverified")

    def test_negative_evidence_overrides_pass(self):
        for status in ("failed", "revoked"):
            policy = replace(self.policy, capabilities=(self.capability,
                             replace(self.capability, status=status)))
            self.assertEqual(policy.reason(self.env, self.spec), "capability_denied")

    def test_unknown_markers_are_not_identity(self):
        for marker in ("unknown", "unavailable", " unverified ", "UNKNOWN"):
            env = replace(self.env, compiler_build=marker)
            self.assertEqual(replace(self.policy, expected=env).reason(env, self.spec),
                             "environment_unverified")

    def test_known_v3_failure_cannot_be_overridden_by_positive_record(self):
        env = replace(self.env, image_id="sha256:e13a15d0d02b86e9cd7b1656df3c6b52838c258f270b6b894a91c2b074da5f15")
        policy = replace(self.policy, expected=env,
                         capabilities=(replace(self.capability, environment=env),))
        self.assertEqual(policy.reason(env, self.spec), "known_compile_failure")

    def test_kunlun_requires_its_own_evidence(self):
        env = replace(self.env, chip="P800", backend="kunlunxin", device_type="cuda",
                      backend_version="vendor-test-build")
        spec = replace(self.spec, device="cuda")
        policy = replace(self.policy, expected=env)
        self.assertEqual(policy.reason(env, spec), "capability_unverified")
        record = replace(self.capability, environment=env)
        policy = replace(policy, capabilities=(record,))
        self.assertIsNone(policy.reason(env, spec))
        self.assertEqual(policy.reason(env, self.spec), "device")

    def test_cuda_interface_does_not_admit_unknown_vendor(self):
        for backend, device in (("ascend", "cuda"), ("kunlunxin", "npu"),
                                ("nvidia", "cuda"), ("unknown", "cuda")):
            env = replace(self.env, backend=backend, device_type=device)
            policy = replace(self.policy, expected=env,
                             capabilities=(replace(self.capability, environment=env),))
            self.assertEqual(policy.reason(env, replace(self.spec, device=device)),
                             "environment_unverified")

    def test_ppu_requires_separate_review(self):
        env = replace(self.env, chip="PPU-ZW810E", backend="ppu", device_type="cuda",
                      backend_version="ppu-sdk-test")
        spec = replace(self.spec, device="cuda")
        policy = replace(self.policy, expected=env)
        self.assertTrue(env.complete())
        self.assertEqual(policy.reason(env, spec), "capability_unverified")
        policy = replace(policy, capabilities=(replace(self.capability, environment=env),))
        self.assertIsNone(policy.reason(env, spec))

    def test_ppu_cannot_reuse_xpu_review(self):
        xpu = replace(self.env, chip="P800", backend="kunlunxin", device_type="cuda")
        ppu = replace(xpu, chip="PPU-ZW810E", backend="ppu")
        policy = replace(self.policy, expected=ppu,
                         capabilities=(replace(self.capability, environment=xpu),))
        self.assertEqual(policy.reason(ppu, replace(self.spec, device="cuda")),
                         "capability_unverified")

    def test_ppu_cuda_pair_and_unknown_build_are_closed(self):
        for changes in ({"device_type": "npu"}, {"compiler_build": "unknown"},
                        {"gems_revision": ""}):
            env = replace(self.env, chip="PPU-ZW810E", backend="ppu", device_type="cuda")
            env = replace(env, **changes)
            self.assertFalse(env.complete())

    def test_ppu_changed_environment_invalidates_review(self):
        env = replace(self.env, chip="PPU-ZW810E", backend="ppu", device_type="cuda")
        record = replace(self.capability, environment=env)
        policy = replace(self.policy, expected=env, capabilities=(record,))
        self.assertEqual(policy.reason(replace(env, gems_revision="different"),
                                       replace(self.spec, device="cuda")),
                         "environment_mismatch")


if __name__ == "__main__":
    unittest.main()

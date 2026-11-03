"""Synthetic CPU controls for model review, not hardware approval."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import _adapter_package
from flagrt_adapter.policy import Capability, Environment, InputSpec
from flagrt_adapter.config import load_config, policies_from_config
from flagrt_adapter.startup import prepare_policies, TargetBlocked
from flagrt_adapter.workload import measured_workload, fingerprint, load_workload_reviews


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = Environment(*(['synthetic'] * 7))
        self.ops = {'sigmoid': {'shapes': [[16]], 'dtypes': ['torch.float32']}}
        self.context = measured_workload('DeepFM', 'train', {'model': 'hash'},
                                        {'batch': 16, 'lr': .001}, self.ops)
        self.cap = Capability(self.env, 'sigmoid', 'torch.float32', (16,),
                              ('forward', 'backward'), 'synthetic-only', status='passed')
        self.evidence = self.root / 'evidence.txt'; self.evidence.write_text('synthetic CPU')
        self.item = dict(environment=asdict(self.env), workload=asdict(self.context),
                         status='passed', revision=1, evidence='evidence.txt',
                         evidence_sha256=hashlib.sha256(self.evidence.read_bytes()).hexdigest())
        self.review = self.root / 'review.json'
        self.write([self.item])
        self.config = dict(schema=3, enabled=True, require_target=False, records=None,
                           workload_reviews=str(self.review), operators=self.ops)
        self.spec = InputSpec('npu', 'torch.float32', (16,), True)

    def write(self, items):
        self.review.write_text(json.dumps({'schema': 1, 'reviews': items}))

    def policy(self, context=None, caps=None):
        return prepare_policies(self.config, (self.cap,) if caps is None else caps,
                                self.env, workload=context or self.context)[0]['sigmoid']

    def test_pass_requires_both_layers(self):
        self.assertIsNone(self.policy().reason(self.env, self.spec))
        self.assertEqual(self.policy(caps=()).reason(self.env, self.spec), 'capability_unverified')
        self.assertEqual(self.policy(caps=(replace(self.cap, status='revoked'),)).reason(
            self.env, self.spec), 'capability_denied')

    def test_no_model_context_is_unverified(self):
        policy = policies_from_config(self.config, (self.cap,), self.env)['sigmoid']
        self.assertEqual(policy.reason(self.env, self.spec), 'workload_unverified')

    def test_wrong_model_phase_and_settings_fail_closed(self):
        for c in (replace(self.context, model_id='Qwen'), replace(self.context, phase='inference'),
                  replace(self.context, model_sha256='a'*64), replace(self.context, settings_sha256='b'*64)):
            with self.subTest(context=c):
                self.assertEqual(self.policy(c).reason(self.env, self.spec), 'workload_unverified')

    def test_operator_combination_is_exact(self):
        self.config['operators'] = dict(self.ops, tanh=self.ops['sigmoid'])
        self.assertEqual(self.policy().reason(self.env, self.spec), 'workload_configuration_mismatch')

    def test_environment_not_borrowed(self):
        other = replace(self.env, chip='P800', backend='kunlunxin', device_type='cuda')
        policies, report = prepare_policies(self.config, (self.cap,), other, workload=self.context)
        self.assertEqual(report['checks'][0]['reason'], 'workload_unverified')

    def test_denial_wins_regardless_of_revision_order(self):
        for status in ('failed', 'revoked'):
            self.write([self.item, dict(self.item, status=status, revision=99)])
            self.assertEqual(self.policy().reason(self.env, self.spec), 'workload_denied')

    def test_unknown_or_future_approval_is_not_pass(self):
        for changes in ({'status':'unknown'}, {'revision':2}):
            self.write([dict(self.item, **changes)])
            self.assertEqual(self.policy().reason(self.env, self.spec), 'workload_unverified')

    def test_strict_denial_has_startup_report(self):
        self.write([dict(self.item, status='failed')]); self.config['require_target'] = True
        with self.assertRaises(TargetBlocked) as got: self.policy()
        self.assertEqual(got.exception.report['checks'][0]['reason'], 'workload_denied')

    def test_strict_unknown_is_blocked(self):
        self.config['workload_reviews'] = None; self.config['require_target'] = True
        with self.assertRaisesRegex(TargetBlocked, 'workload_unverified'): self.policy()

    def test_disabled_needs_neither_context_nor_review(self):
        self.config.update(enabled=False, workload_reviews='/does/not/exist')
        p = prepare_policies(self.config, (), self.env)[0]['sigmoid']
        self.assertEqual(p.reason(self.env, self.spec), 'experimental_disabled')

    def test_pass_still_checks_each_runtime_input(self):
        policy = self.policy()
        for s, reason in ((replace(self.spec, shape=(32,)), 'shape'),
                          (replace(self.spec, autocast=True), 'autocast'),
                          (replace(self.spec, inplace=True), 'inplace')):
            self.assertEqual(policy.reason(self.env, s), reason)

    def test_review_hash_corruption_stops(self):
        self.evidence.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'): self.policy()

    def test_review_path_escape_or_symlink_stops(self):
        with tempfile.TemporaryDirectory() as other:
            p=Path(other)/'external'; p.write_text('synthetic CPU')
            (self.root/'link').symlink_to(p)
            for name in (str(p), 'link', '../missing'):
                self.write([dict(self.item, evidence=name)])
                with self.assertRaisesRegex(ValueError, 'inside review bundle'): self.policy()

    def test_invalid_review_fields_or_identity_stops(self):
        for item in (dict(self.item, revision=True), dict(self.item, status='PASS'),
                     dict(self.item, extra=1), dict(self.item, workload={}),
                     dict(self.item, workload=dict(asdict(self.context), phase='anything'))):
            self.write([item])
            with self.assertRaises(ValueError): load_workload_reviews(self.review)

    def test_schema_three_and_legacy_separation(self):
        path=self.root/'config.json'
        for changes in ({'schema':2}, {'workload_reviews':False}):
            path.write_text(json.dumps(dict(self.config, **changes)))
            with self.assertRaises(ValueError): load_config(path)
        data=dict(self.config); data.pop('workload_reviews'); path.write_text(json.dumps(data))
        with self.assertRaises(ValueError): load_config(path)
        path.write_text(json.dumps(dict(self.config, workload_reviews='review.json')))
        self.assertEqual(load_config(path)[0]['workload_reviews'], str(self.review.resolve()))

    def test_canonical_identity_and_nonfinite_rejected(self):
        self.assertEqual(fingerprint({'a':1,'b':2}), fingerprint({'b':2,'a':1}))
        with self.assertRaises(ValueError): fingerprint({'lr':float('nan')})
        with self.assertRaises(ValueError): measured_workload('x', 'train', {}, {'x':1}, self.ops)


    def test_changed_environment_rejects_prepared_model_approval(self):
        self.assertEqual(self.policy().reason(replace(self.env, compiler_build='changed'),
                                             self.spec), 'environment_mismatch')

    def test_model_pass_cannot_override_known_failed_image(self):
        from flagrt_adapter.policy import KNOWN_FAILED_IMAGES
        image = next(iter(KNOWN_FAILED_IMAGES))[1]
        env = replace(self.env, image_id=image)
        ops = {'silu': self.ops['sigmoid']}
        context = measured_workload('DeepFM', 'train', {'model':'hash'}, {'batch':16}, ops)
        self.write([dict(self.item, environment=asdict(env), workload=asdict(context))])
        config = dict(self.config, operators=ops)
        cap = replace(self.cap, environment=env, operator='silu')
        _, report = prepare_policies(config, (cap,), env, workload=context)
        self.assertEqual(report['checks'][0]['reason'], 'known_compile_failure')

    def training_report(self, config=None, script='raise AssertionError("must not run")'):
        from flagrt_adapter.training import execute_training
        entry=self.root/'entry.py'; entry.write_text(script)
        return execute_training(entry, config or self.config, (self.cap,), self.env,
                                None, None, self.root/'result.json', workload=self.context)

    def test_strict_model_denial_never_runs_entry(self):
        self.write([dict(self.item, status='failed')])
        with self.assertRaisesRegex(TargetBlocked, 'workload_denied'):
            self.training_report(dict(self.config, require_target=True))
        report=json.loads((self.root/'result.json').read_text())
        self.assertEqual(report['status'], 'BLOCKED'); self.assertEqual(report['counts'], [])
        self.assertEqual(report['startup']['checks'][0]['reason'], 'workload_denied')

    def test_corrupt_review_never_runs_or_falls_back(self):
        self.evidence.write_text('corrupted')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'): self.training_report()
        report=json.loads((self.root/'result.json').read_text())
        self.assertEqual(report['status'], 'FAIL'); self.assertEqual(report['counts'], [])

    def test_approved_strict_model_without_hits_is_blocked(self):
        with self.assertRaisesRegex(TargetBlocked, 'not observed'):
            self.training_report(dict(self.config, require_target=True), 'pass')
        self.assertEqual(json.loads((self.root/'result.json').read_text())['status'], 'BLOCKED')

    def test_disabled_training_without_review_or_provider(self):
        report=self.training_report(dict(self.config, enabled=False, workload_reviews='/missing'),
                                    'import torch\ny=torch.sigmoid(torch.ones(16))')
        self.assertEqual(report['status'], 'PASS'); self.assertEqual(report['acceptance'], 'scope-only')
        self.assertTrue(report['counts'])
        self.assertTrue(all(row['backend']=='native' and row['reason']=='experimental_disabled'
                            for row in report['counts']))


if __name__ == '__main__': unittest.main()

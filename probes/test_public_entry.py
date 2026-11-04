"""CPU-only identity/admission controls. Synthetic weights are NOT model evidence."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import _adapter_package
from flagrt_adapter import Environment, Capability
from flagrt_adapter.public_entry import measure_public_workload, resolve_public_model
from flagrt_adapter.startup import prepare_policies, TargetBlocked


class PublicEntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.proto = self.root / 'prototype'
        directory = self.proto / 'runtime/proto'; directory.mkdir(parents=True)
        self.entry = directory / 'proto_train_leg.py'; self.entry.write_text('pass\n')
        self.helper = directory / 'model_path.py'
        self.helper.write_text('def require_model(raw, source):\n    return raw\n')
        for name, path in [('ENTRY_SHA', self.entry), ('MODEL_PATH_SHA', self.helper)]:
            patcher = patch('flagrt_adapter.public_entry.' + name,
                            hashlib.sha256(path.read_bytes()).hexdigest())
            patcher.start(); self.addCleanup(patcher.stop)
        self.model = self.root / 'model'; self.model.mkdir()
        (self.model/'config.json').write_text('{"model_type":"synthetic"}')
        (self.model/'model.safetensors').write_bytes(b'synthetic weights, not real model')
        self.env = dict(DC_BACKEND='ascend', DC_DIST_BT='hccl', WORLD_SIZE='2',
                        LOCAL_WORLD_SIZE='2', GROUP_RANK='0', MAX_STEPS='3', BATCH='1', SEQ='32')
        self.ops = {'silu':dict(shapes=[[1,32,3072]], dtypes=['torch.float32'])}
        self.versions = {'torch':'synthetic', 'transformers':'synthetic'}
        self.execution = {'deterministic_algorithms':True}

    def measure(self):
        return measure_public_workload(self.proto,self.model,self.env,self.ops,
                                       self.versions,self.execution)

    def test_repeated_measurement_and_rank_independence(self):
        first, detail = self.measure()
        self.env['RANK']='1'
        self.assertEqual(first,self.measure()[0])
        self.assertIn('model.safetensors',detail['model_files'])
        self.assertEqual(detail['settings']['rank_seeds'],[1234,1235])

    def test_weights_config_and_tokenizer_change_identity(self):
        for name, value in [('model.safetensors',b'changed'),
                            ('tokenizer.json',b'{}'), ('tokenizer_config.json',b'{"x":1}')]:
            before=self.measure()[0]
            (self.model/name).write_bytes(value)
            self.assertNotEqual(before.model_sha256,self.measure()[0].model_sha256)

    def test_training_bounds_lr_runtime_versions_and_precision_change_identity(self):
        for key, value in [('BATCH','2'),('SEQ','16'),('MAX_STEPS','4'),('LR','.01')]:
            before=self.measure()[0]; self.env[key]=value
            self.assertNotEqual(before.settings_sha256,self.measure()[0].settings_sha256)
        before=self.measure()[0]; self.versions['transformers']='new'
        self.assertNotEqual(before.settings_sha256,self.measure()[0].settings_sha256)
        before=self.measure()[0]; self.execution['matmul_allow_tf32']=True
        self.assertNotEqual(before.settings_sha256,self.measure()[0].settings_sha256)
        before=self.measure()[0]; (self.proto/'runtime/backend.py').write_text('changed=1')
        self.assertNotEqual(before.settings_sha256,self.measure()[0].settings_sha256)

    def test_model_relocation_does_not_change_identity(self):
        import shutil
        before=self.measure()[0]
        new=self.root/'relocated'; shutil.copytree(self.model,new); self.model=new
        self.assertEqual(before,self.measure()[0])

    def test_changed_entry_or_resolver_rejected(self):
        for path in (self.entry,self.helper):
            original=path.read_bytes(); path.write_bytes(original+b'\n')
            with self.assertRaisesRegex(ValueError,'changed'): self.measure()
            path.write_bytes(original)

    def test_remote_code_and_missing_weights_rejected(self):
        (self.model/'tokenizer_config.json').write_text('{"auto_map":{"AutoTokenizer":"evil"}}')
        with self.assertRaisesRegex(ValueError,'Custom/remote'): self.measure()
        (self.model/'tokenizer_config.json').unlink()
        (self.model/'model.safetensors').unlink()
        with self.assertRaisesRegex(ValueError,'weights'): self.measure()

    def test_invalid_execution_rejected(self):
        for key,value in [('DC_BACKEND','kunlun'),('DC_DIST_BT','gloo'),('WORLD_SIZE','1'),
                          ('GROUP_RANK','1'),('SEQ','1'),('MAX_STEPS','0'),('LR','nan')]:
            old=self.env.copy(); self.env[key]=value
            with self.assertRaises(ValueError): self.measure()
            self.env=old
        with self.assertRaisesRegex(ValueError,'Explicit DC_MODEL'):
            resolve_public_model(self.proto,None)

    def test_hf_file_symlink_bytes_measured_and_broken_link_rejected(self):
        weights=self.model/'model.safetensors'; data=weights.read_bytes(); weights.unlink()
        blob=self.root/'blob'; blob.write_bytes(data); weights.symlink_to(blob)
        before=self.measure()[0]; blob.write_bytes(b'new bytes')
        self.assertNotEqual(before.model_sha256,self.measure()[0].model_sha256)
        blob.unlink()
        with self.assertRaisesRegex(ValueError,'Broken'): self.measure()

    def test_measured_identity_drives_off_on_and_mismatch(self):
        workload,_=self.measure()
        actual=Environment(*(['synthetic']*7))
        cap=Capability(actual,'silu','torch.float32',(1,32,3072),
                       ('forward','backward'),'CPU synthetic only',status='passed')
        evidence=self.root/'evidence.txt'; evidence.write_text('CPU synthetic only')
        review=self.root/'review.json'
        review.write_text(json.dumps(dict(schema=1,reviews=[dict(environment=asdict(actual),
            workload=asdict(workload),status='passed',revision=1,evidence=evidence.name,
            evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())])))
        config=dict(schema=3,enabled=True,operators=self.ops,records=None,
                    workload_reviews=str(review),require_target=True)
        _,report=prepare_policies(config,(cap,),actual,workload=workload)
        self.assertEqual(report['checks'][0]['decision'],'target')
        config.update(enabled=False,require_target=False)
        _,report=prepare_policies(config,(),actual,workload=workload)
        self.assertEqual(report['checks'][0]['reason'],'experimental_disabled')
        config['enabled']=True; self.env['SEQ']='16'
        changed,_=self.measure()
        _,report=prepare_policies(config,(cap,),actual,workload=changed)
        self.assertEqual(report['checks'][0]['reason'],'workload_unverified')
        config['require_target']=True
        with self.assertRaises(TargetBlocked):
            prepare_policies(config,(cap,),actual,workload=changed)

    def test_cli_rejects_legacy_config_before_runtime_import(self):
        import contextlib
        import io
        from flagrt_adapter import train_cli
        path=self.root/'config.json'
        path.write_text(json.dumps(dict(schema=2,enabled=True,operators=self.ops,records=None)))
        error=io.StringIO()
        with patch.dict('os.environ',{'DC_ROOT':str(self.proto)}), \
             patch('sys.argv',['train','--config',str(path)]), \
             patch.object(train_cli,'PUBLIC_ENTRY_SHA',hashlib.sha256(self.entry.read_bytes()).hexdigest()), \
             contextlib.redirect_stderr(error):
            with self.assertRaises(SystemExit) as got: train_cli.main()
        self.assertEqual(got.exception.code,2)
        self.assertIn('requires schema 3',error.getvalue())


if __name__=='__main__': unittest.main()

"""torchrun worker wrapper for the pinned, unchanged device-context training leg."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter
from flagrt_adapter.step_guard import StepCoordinator, TrainingStepGuard

from flagrt_adapter.config import load_config
from flagrt_adapter import Environment
from flagrt_adapter.startup import provider_precheck, package_identity
from flagrt_adapter.public_entry import (ENTRY_SHA as PUBLIC_ENTRY_SHA,
    resolve_public_model, measure_public_workload)

ENTRY_SHA='ecc84d076a2b6d3716d6d48052c09fdf5fb43f94df6a97e22ace015db2e481b4'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    args=p.parse_args()
    config,records=load_config(args.config)
    root=Path(os.environ['DC_ROOT']).resolve()
    entry=root/'runtime/proto/proto_train_leg.py'
    entry_sha=hashlib.sha256(entry.read_bytes()).hexdigest()
    measured_entry=entry_sha==PUBLIC_ENTRY_SHA
    if entry_sha not in (ENTRY_SHA, PUBLIC_ENTRY_SHA):
        p.error('Training entry changed; review it before updating the pinned hash')
    if measured_entry and config['schema'] not in (3, 4):
        p.error('Current public entry requires schema 3/4 model review; legacy config is not approval')
    if int(os.environ.get('WORLD_SIZE','0'))!=2 or os.environ.get('DC_BACKEND')!='ascend':
        p.error('Current integration is qualified only for two-rank ascend training')
    if int(os.environ.get('LOCAL_WORLD_SIZE','0'))!=2 or int(os.environ.get('GROUP_RANK','0'))!=0:
        p.error('Step guard supports one host with two local ranks only')
    rank=int(os.environ['RANK'])
    local_rank=int(os.environ['LOCAL_RANK'])
    output=Path(os.environ['DC_OUT_DIR'])
    output.mkdir(parents=True,exist_ok=True)
    report_path=output/f'adapter_rank{rank}.json'
    if report_path.exists() or (output/f'train_leg_result_rank{rank}.json').exists():
        p.error('Use a fresh output directory')
    model=None
    if measured_entry:
        entry,model=resolve_public_model(root,os.environ.get('DC_MODEL'))
        # Resolve once. A later refs/main change must not select another model.
        os.environ['DC_MODEL']=str(model)
        os.environ.setdefault('DC_DIST_BT','hccl')
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.path.insert(0,str(root))
    import runtime
    import torch
    runtime.use('ascend')
    runtime.set_device(local_rank)
    if runtime.device_count()!=2:
        p.error('Map exactly two coordinated devices')
    # Fixed across all three configurations, not a model/operator code change.
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    workload=None
    if measured_entry:
        from dataclasses import asdict
        execution={'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                   'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                   'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}
        versions={name:metadata.version(name) for name in
                  ('torch','torch-npu','transformers','tokenizers','safetensors')}
        workload,measurement=measure_public_workload(root,model,os.environ,
            config['operators'],versions,execution)
        measurement['workload']=asdict(workload)
        with (output/f'workload_rank{rank}.json').open('x') as f:
            json.dump(measurement,f,indent=2)
    gems=None
    revision=triton_version=compiler='unavailable'
    from flagrt_adapter.environment import measure_compiler_build
    if config['enabled'] or os.environ.get('FLAGRT_CANN_SHMEM_WHEEL'):
        compiler=measure_compiler_build(os.environ.get('FLAGRT_CANN_SHMEM_WHEEL'))
    provider_reason=provider_precheck(config,os.environ.get('FLAGRT_VERIFIED_IMAGE_ID',''),
                                      compiler_build=compiler)
    identity=None
    if config['enabled'] and provider_reason is None:
        import flag_gems as gems
        import triton
        revision,identity=package_identity(gems.__file__)
        identity.update(gems_file=str(gems.__file__),triton_file=str(triton.__file__))
        triton_version=triton.__version__
    actual=Environment(torch.npu.get_device_name(local_rank),torch.__version__,metadata.version('torch-npu'),
        revision,os.environ.get('FLAGRT_VERIFIED_IMAGE_ID',''),triton_version,compiler)
    hits=Counter()
    class Handler(logging.Handler):
        def emit(self,record):
            message=record.getMessage()
            if message in {f'GEMS {op} {stage}' for op in ('SILU','SIGMOID','TANH','RELU','EMBEDDING') for stage in ('FORWARD','BACKWARD')}:
                hits[message]+=1
    handler=Handler(); logger=logging.getLogger('flag_gems')
    logger.setLevel(logging.DEBUG); logger.addHandler(handler)
    from flagrt_adapter.training import execute_training
    def validate():
        upstream=json.loads((output/f'train_leg_result_rank{rank}.json').read_text())
        if upstream['verdict']!='TRAIN_LEG_PASS':
            raise RuntimeError('Upstream training verdict failed; see its result')
        return {'verdict':upstream['verdict'],'path':f'train_leg_result_rank{rank}.json'}
    try:
        coordinator=StepCoordinator(output/'step-control',rank,run_id=os.environ.get('TORCHELASTIC_RUN_ID',''))
        with TrainingStepGuard(torch,lambda: runtime.synchronize(local_rank),coordinator):
            execute_training(entry,config,records,actual,runtime,gems,report_path,
                             provider_reason=provider_reason,validate=validate,identity=identity,
                             workload=workload)
        print(f'ADAPTER_TRAIN_PASS rank={rank}',flush=True)
    finally:
        logger.removeHandler(handler)
        with (output/f'kernel_hits_rank{rank}.json').open('x') as f:
            json.dump(dict(hits),f,indent=2)


if __name__=='__main__':
    main()

"""Runnable three-route CPU callback demo, no accelerator or model approval."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from flagrt_adapter import Environment
from flagrt_adapter.callback import CONTRACT_VERSION, run_training_callback
from flagrt_adapter.startup import TargetBlocked
from flagrt_adapter.workload import measured_workload


def main():
    environment=Environment(*(['cpu-control']*7),backend='cpu-control',device_type='cpu')
    operators={'silu':dict(shapes=[[2,4]],dtypes=['torch.float32'])}
    workload=measured_workload('cpu-callback-demo','train',
        {'architecture_source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        {'seed':7,'steps':3,'optimizer':'SGD','lr':.01,'input':'ones(2,4)',
         'label':'ones(2,1)','contract':CONTRACT_VERSION},operators)
    results=[]
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary)
        for mode in ('off','unknown','strict'):
            progress={'calls':0,'steps':0}
            def train():
                progress['calls']+=1
                torch.manual_seed(7)
                model=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.SiLU(),torch.nn.Linear(4,1))
                optimizer=torch.optim.SGD(model.parameters(),lr=.01)
                for _ in range(3):
                    optimizer.zero_grad()
                    loss=(model(torch.ones(2,4))-torch.ones(2,1)).square().mean()
                    loss.backward(); optimizer.step(); progress['steps']+=1
                return float(loss.detach())
            def validate(loss):
                return dict(passed=progress['steps']==3 and bool(torch.isfinite(torch.tensor(loss))),
                            steps=progress['steps'],loss=loss)
            config=root/(mode+'.json')
            config.write_text(json.dumps(dict(schema=3,enabled=mode!='off',operators=operators,
                records=None,workload_reviews=None,require_target=mode=='strict')))
            report_path=root/(mode+'-result.json')
            try:
                run_training_callback(contract_version=CONTRACT_VERSION,config_path=config,
                    workload=workload,actual=environment,runtime=SimpleNamespace(),gems=None,
                    train=train,validate=validate,report_path=report_path)
            except TargetBlocked:
                assert mode=='strict'
            report=json.loads(report_path.read_text())
            assert progress==({'calls':0,'steps':0} if mode=='strict' else {'calls':1,'steps':3})
            assert report['status']==('BLOCKED' if mode=='strict' else 'PASS')
            assert all(row['backend']=='native' for row in report['counts'])
            results.append(dict(mode=mode,**progress,status=report['status']))
    print(json.dumps(dict(scope='CPU callback smoke',results=results),indent=2))


if __name__=='__main__': main()

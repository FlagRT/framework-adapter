"""Run an existing training script under a scoped adapter; do not rewrite the model."""
import json
from pathlib import Path
import runpy
import traceback
from .bridge import ElementwiseAdapter
from .config import policies_from_config


def execute_training(entry, config, records, actual, runtime, gems, report_path):
    report_path=Path(report_path)
    if report_path.exists():
        raise ValueError('Refusing to overwrite adapter report')
    scope=ElementwiseAdapter(policies_from_config(config,records,actual),actual,runtime,gems)
    report={'status':'FAIL','entry':str(entry),'enabled':config['enabled'],
            'operators':list(config['operators']),'environment':actual.__dict__}
    try:
        with scope:
            runpy.run_path(str(entry),run_name='__main__')
        report['status']='PASS'
    except BaseException:
        report['error']=traceback.format_exc()
        raise
    finally:
        report['counts']=[dict(operator=k[0],backend=k[1],stage=k[2],reason=k[3],count=v)
                          for k,v in sorted(scope.operator_counts.items())]
        report['events_tail']=list(scope.events)
        report['scope_failed']=scope.failed
        with report_path.open('x') as f:
            json.dump(report,f,indent=2)
    return report

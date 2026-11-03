"""Run an existing training script under a scoped adapter; do not rewrite the model."""
import json
from pathlib import Path
import runpy
import traceback
from .bridge import ElementwiseAdapter
from .startup import prepare_policies, TargetBlocked


def execute_training(entry, config, records, actual, runtime, gems, report_path,
                     *, provider_reason=None, validate=None, identity=None, workload=None):
    report_path=Path(report_path)
    if report_path.exists():
        raise ValueError('Refusing to overwrite adapter report')
    scope=None
    report={'status':'FAIL','entry':str(entry),'enabled':config['enabled'],
            'operators':list(config['operators']),'environment':actual.__dict__,
            'provider_identity':identity, 'acceptance':'external' if validate else 'scope-only'}
    try:
        policies, report['startup'] = prepare_policies(config, records, actual, provider_reason, workload=workload)
        scope=ElementwiseAdapter(policies,actual,runtime,gems)
        with scope:
            runpy.run_path(str(entry),run_name='__main__')
        if config.get('require_target'):
            for op in policies:
                for stage in ('forward','backward'):
                    if not scope.operator_counts[(op,'flaggems',stage,'completed')]:
                        raise TargetBlocked(f'Required target not observed: {op}/{stage}')
        if validate:
            report['upstream'] = validate()
        report['status']='PASS'
    except TargetBlocked as exc:
        report['status']='BLOCKED'
        if exc.report is not None:
            report['startup'] = exc.report
        report['error']=traceback.format_exc()
        raise
    except BaseException:
        report['error']=traceback.format_exc()
        raise
    finally:
        report['counts']=[dict(operator=k[0],backend=k[1],stage=k[2],reason=k[3],count=v)
                          for k,v in sorted(scope.operator_counts.items())] if scope else []
        report['events_tail']=list(scope.events) if scope else []
        report['scope_failed']=scope.failed if scope else False
        with report_path.open('x') as f:
            json.dump(report,f,indent=2)
    return report

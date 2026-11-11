"""Versioned, in-process training callback integration (joint-review draft).

The trusted launcher measures the workload from the exact immutable inputs it
will execute. This API owns admission/scope/reporting, never model loading,
device selection, process groups or optimizer recovery.
"""
import inspect
import json
from pathlib import Path

from .config import load_config
from .workload import Workload

CONTRACT_VERSION = 'flagrt.training-callback/v1-draft'


def run_training_callback(*, contract_version, config_path, workload, actual,
                          runtime, gems, train, validate, report_path,
                          provider_reason=None, provider_identity=None):
    """Call train() once after admission; validate(result) must return passed=True.

    train includes model creation and ALL forward/backward/optimizer steps.
    validate runs after scope restoration and returns a finite JSON object with
    a literal boolean `passed`. Errors propagate; no retries or native replay.
    Workload includes the launcher's source/manifest, parameters and model bytes.
    A malformed contract/config fails before entering the training callback.
    """
    if contract_version != CONTRACT_VERSION:
        raise ValueError('Unsupported training callback contract')
    if not callable(train) or not callable(validate):
        raise TypeError('train and validate must be callable')
    for function in (train, validate):
        for candidate in (function, getattr(function, '__call__', None)):
            if (inspect.iscoroutinefunction(candidate) or inspect.isgeneratorfunction(candidate)
                    or inspect.isasyncgenfunction(candidate)):
                raise TypeError('Synchronous, non-generator callbacks required')
    if not isinstance(workload, Workload) or not workload.valid() or workload.phase != 'train':
        raise ValueError('Measured training workload required')
    config, records = load_config(config_path)
    if config['schema'] not in (3, 4):
        raise ValueError('Training callback requires schema 3 or 4')
    # Preflight only: the launcher owns a unique, private report path per worker.
    report_path = Path(report_path)
    if report_path.exists() or not report_path.parent.is_dir():
        raise ValueError('Report requires an existing parent and a new filename')
    result = []

    def run():
        value = train()
        if inspect.isawaitable(value) or inspect.isgenerator(value) or inspect.isasyncgen(value):
            if inspect.iscoroutine(value) or inspect.isgenerator(value):
                value.close()
            raise TypeError('Training callback returned deferred execution')
        result.append(value)

    def check():
        verdict = validate(result[0])
        if not isinstance(verdict, dict) or type(verdict.get('passed')) is not bool:
            raise ValueError('Validation must return a JSON object with boolean passed')
        # Freeze the validation result, reject Tensor/nonfinite output.
        verdict = json.loads(json.dumps(verdict, allow_nan=False))
        if not verdict['passed']:
            raise RuntimeError('External training validation failed')
        return verdict

    from .training import _execute_training
    return _execute_training(run, 'callback:'+workload.model_id, config, records,
        actual, runtime, gems, report_path, provider_reason=provider_reason,
        validate=check, identity=provider_identity, workload=workload,
        contract=CONTRACT_VERSION)

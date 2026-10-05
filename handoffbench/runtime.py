"""Auditable requests and best-effort local idle-sleep prevention."""
import contextlib
import datetime
import os
import platform
import subprocess
import time
import uuid
import warnings


class RequestFailure(RuntimeError):
    def __init__(self, cause, attempts):
        super().__init__(str(cause))
        self.attempts = attempts
        self.cause = cause


def transient(exc):
    code = (getattr(exc, 'response', None) or {}).get('Error', {}).get('Code', '')
    return type(exc).__name__ in ('ReadTimeoutError', 'ConnectTimeoutError', 'EndpointConnectionError', 'ConnectionClosedError') or code in (
        'ThrottlingException', 'ServiceUnavailableException', 'InternalServerException',
        'ModelTimeoutException', 'RequestTimeout', 'RequestExpired') or (
        code == 'InvalidSignatureException' and 'Signature expired' in str(exc))


def request(provider, model, messages, max_tokens, stage, max_attempts=1):
    if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
        raise ValueError('max_attempts must be an integer from 1 to 3')
    attempts = []
    for number in range(1, max_attempts + 1):
        start, mono = time.time(), time.monotonic()
        record = dict(attempt_id=str(uuid.uuid4()), attempt=number, stage=stage,
                      started_at=datetime.datetime.fromtimestamp(start, datetime.timezone.utc).isoformat())
        error = None
        try:
            result = provider.complete(model, messages, max_tokens)
            record.update(status='success', stop_reason=result.get('finish_reason'),
                          response_id=result.get('response_id'), usage=result.get('usage'))
        except Exception as exc:
            error = exc
            record.update(status='error', error=type(exc).__name__ + ': ' + str(exc), retryable=transient(exc))
        end = time.time()
        record.update(ended_at=datetime.datetime.fromtimestamp(end, datetime.timezone.utc).isoformat(),
                      wall_seconds=end-start, elapsed_seconds=time.monotonic()-mono)
        # A clock/suspend discrepancy is a diagnostic, not proof of suspension.
        record['clock_or_suspend_gap_seconds'] = record['wall_seconds'] - record['elapsed_seconds']
        record['possible_suspend_or_clock_change'] = abs(record['clock_or_suspend_gap_seconds']) > 5
        attempts.append(record)
        if error is None:
            return dict(result, attempts=attempts)
        if not transient(error) or number == max_attempts:
            raise RequestFailure(error, attempts) from error
        time.sleep(min(2 ** (number - 1), 4))


def output_failure(response):
    if response.get('finish_reason') in ('max_tokens', 'length'):
        return 'output_truncated'
    if not response.get('text', '').strip():
        return 'empty_output'
    return None


@contextlib.contextmanager
def awake(enabled=True):
    """Prevent idle sleep on macOS; cannot prevent lid-closed sleep."""
    process = None
    if enabled and platform.system() == 'Darwin':
        warnings.warn('Preventing idle sleep during this run. Keep the lid open; lid-closed sleep is not prevented.')
        try:
            process = subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())])
        except OSError as exc:
            warnings.warn('Could not prevent idle sleep: ' + str(exc))
    try:
        yield
    finally:
        if process is not None:
            process.terminate()
            process.wait()


def environment_metadata():
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for name in ('boto3', 'botocore', 'PyYAML'):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    return {'platform': platform.system(), 'packages': packages, 'request_telemetry_version': '1.0'}

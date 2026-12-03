"""Existing project credentials are imported in memory; never serialized.

Only SiliconFlow is allowed. No historical benchmark gateway is used.
"""
from __future__ import annotations

import importlib.util
import fcntl
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .core import ROOT, append, digest, parse_json, read_jsonl, save


class APIHTTPError(RuntimeError):
    def __init__(self, status, retry_after=0):
        super().__init__(f'API HTTP {status}')
        self.status = status
        self.retry_after = retry_after


def committed_tokens(events):
    """Known actual usage + full reservation for failed/in-flight requests."""
    pending = {(e['call_id'], e['fingerprint']): e['reserved_tokens']
               for e in events if e['event'] == 'reserve'}
    actual = 0
    for e in events:
        if e['event'] != 'complete':
            continue
        key = (e['call_id'], e['fingerprint'])
        usage = e.get('usage', {}).get('total_tokens')
        if key in pending and isinstance(usage, int) and usage >= 0:
            pending.pop(key)
            actual += usage
    return actual + sum(pending.values())


def connection():
    key = os.getenv('RSI_API_KEY')
    base = os.getenv('RSI_API_BASE', 'https://api.siliconflow.cn/v1')
    if not key:
        file = Path('/home/admin2024/repos/xzy_ReportGenerate/webapp/config.py')
        spec = importlib.util.spec_from_file_location('rsi_existing_config', file)
        config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config)
        key = config.REPORT_LLM_API_KEY
        base = os.getenv('RSI_API_BASE', config.REPORT_LLM_API_URL)
    if urlsplit(base).hostname != 'api.siliconflow.cn':
        raise ValueError('This experiment allows only api.siliconflow.cn')
    return base.rstrip('/') + '/chat/completions', key


class Client:
    def __init__(self, run_dir, max_calls=260, max_tokens=1800000, budget_scope=None, min_request_interval=0):
        self.run_dir = Path(run_dir)
        self.ledger = self.run_dir / 'api_ledger.jsonl'
        self.lock = threading.RLock()
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.budget_scope = Path(budget_scope) if budget_scope is not None else ROOT / 'runs'
        self.scope_max_calls = max_calls if budget_scope is not None else 260
        self.scope_max_tokens = max_tokens if budget_scope is not None else 1800000
        self.min_request_interval = min_request_interval
        if self.run_dir.resolve().parent != self.budget_scope.resolve():
            raise ValueError('API ledger directory must be one level inside its budget scope')
        self.endpoint, self.key = connection()
        self.events = read_jsonl(self.ledger)
        self.calls = sum(e['event'] == 'reserve' for e in self.events)
        self.reserved = committed_tokens(self.events)
        self.rate_blocked = False
        self.rate_failures = 0

    def call(self, role, model, prompt, max_tokens=4096):
        fingerprint = digest({'role': role, 'model': model, 'prompt': prompt,
                              'max_tokens': max_tokens, 'temperature': 0})
        cache = self.run_dir / 'api_cache' / (fingerprint + '.json')
        with self.lock:
            if cache.exists():
                return json.loads(cache.read_text())['text']
            if self.rate_blocked:
                raise RuntimeError('Rate-limit circuit open; stop this stage and resume after cooldown')
        estimate = len(prompt) + max_tokens  # conservative for these Chinese prompts
        for attempt in range(2):
            if self.min_request_interval:
                self.budget_scope.mkdir(parents=True, exist_ok=True)
                with (self.budget_scope/'.request_pacing.lock').open('a') as pacing_lock:
                    fcntl.flock(pacing_lock, fcntl.LOCK_EX)
                    clock_path = self.budget_scope/'request_clock.json'
                    previous = json.loads(clock_path.read_text())['last_started'] if clock_path.exists() else 0
                    delay = previous + self.min_request_interval - time.time()
                    if delay > 0:
                        time.sleep(min(delay, self.min_request_interval))
                    save(clock_path, {'last_started': time.time(), 'min_interval_seconds': self.min_request_interval})
            with self.lock:
                # Cross-process cap includes calibration, retries and all run dirs.
                budget_lock = self.budget_scope / '.api_budget.lock'
                budget_lock.parent.mkdir(parents=True, exist_ok=True)
                with budget_lock.open('a') as lock_file:
                    fcntl.flock(lock_file, fcntl.LOCK_EX)
                    all_ledgers = [read_jsonl(ledger) for ledger in self.budget_scope.glob('*/api_ledger.jsonl')]
                    events = [e for ledger in all_ledgers for e in ledger if e['event'] == 'reserve']
                    own = read_jsonl(self.ledger)
                    self.calls = sum(e['event'] == 'reserve' for e in own)
                    self.reserved = committed_tokens(own)
                    if (self.calls >= self.max_calls or self.reserved + estimate > self.max_tokens
                            or len(events) >= self.scope_max_calls
                            or sum(committed_tokens(ledger) for ledger in all_ledgers) + estimate > self.scope_max_tokens):
                        raise RuntimeError('Hard API budget reached')
                    self.calls += 1
                    self.reserved += estimate
                    call_id = self.calls
                    append(self.ledger, {'event': 'reserve', 'call_id': call_id, 'role': role,
                                        'model': model, 'fingerprint': fingerprint,
                                        'reserved_tokens': estimate, 'time': time.time()})
            started = time.monotonic()
            try:
                response = requests.post(self.endpoint, headers={
                    'Authorization': 'Bearer ' + self.key}, json={
                    'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                    'temperature': 0, 'max_tokens': max_tokens, 'enable_thinking': False},
                    timeout=150, allow_redirects=False)
                if response.status_code >= 300:
                    # Never log request headers or raw error bodies.
                    try:
                        retry_after = float(response.headers.get('Retry-After', '0'))
                    except ValueError:
                        retry_after = 0
                    raise APIHTTPError(response.status_code, retry_after)
                obj = response.json()
                choice = obj['choices'][0]
                text = choice['message']['content']
                if not isinstance(text, str) or not text.strip() or choice.get('finish_reason') == 'length':
                    raise ValueError('Empty or truncated model response')
                event = {'event': 'complete', 'call_id': call_id, 'role': role,
                         'requested_model': model, 'served_model': obj.get('model'),
                         'usage': obj.get('usage', {}), 'seconds': time.monotonic() - started,
                         'finish_reason': choice.get('finish_reason'), 'fingerprint': fingerprint}
                with self.lock:
                    self.rate_failures = 0
                    append(self.ledger, event)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps({'text': text, 'event': event}, ensure_ascii=False))
                return text
            except Exception as exc:
                with self.lock:
                    append(self.ledger, {'event': 'failure', 'call_id': call_id,
                                        'error_type': type(exc).__name__,
                                        'http_status': getattr(exc, 'status', None)})
                    if isinstance(exc, APIHTTPError) and exc.status == 429:
                        self.rate_failures += 1
                        self.rate_blocked = self.rate_failures >= 2
                if attempt == 1:
                    raise
                if isinstance(exc, APIHTTPError) and exc.status == 429:
                    time.sleep(min(60, max(30, exc.retry_after)))
                else:
                    time.sleep(1)

    def object(self, *args, **kwargs):
        return parse_json(self.call(*args, **kwargs))

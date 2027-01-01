"""Windows-only independent NPU observation; never equate HTTP closure with idle."""

import argparse
import datetime
import http.client
import json
import pathlib
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def request(port, body=None, *, path='/health'):
    client = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
    try:
        if body is None:
            client.request('GET', path)
        else:
            client.request('POST', '/v1/chat/completions', json.dumps(body),
                           {'Content-Type': 'application/json'})
        response = client.getresponse()
        data = response.read().decode()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {data}')
        return json.loads(data)
    finally:
        client.close()


def neural_activity(sample):
    if sample['event'] != 'sample':
        return None
    counters = sample['counters']
    if any(c['status'] != 0 for c in counters):
        raise RuntimeError('Invalid counter status')
    return max((c['value'] for c in counters if 'neural' in c['instance'].lower()), default=None)


def wait_for_decode(client, counters, request_utc):
    client.settimeout(15)
    with http.client.HTTPResponse(client) as response:
        response.begin()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {response.read().decode()}')
        deadline = time.monotonic() + 15
        saw_output = False
        seen = 0
        while time.monotonic() < deadline:
            line = response.readline()
            if not line or line.strip() == b'data: [DONE]':
                raise RuntimeError('Stream ended before planned decode abort')
            if not line.startswith(b'data: '):
                continue
            chunk = json.loads(line[6:])
            if chunk.get('error') or chunk['choices'][0].get('finish_reason'):
                raise RuntimeError(f'Stream finished before planned decode abort: {chunk}')
            delta = chunk['choices'][0]['delta']
            if delta.get('reasoning_content'):
                raise RuntimeError('Unexpected reasoning with thinking disabled')
            saw_output = saw_output or bool(delta.get('content'))
            if not saw_output:
                continue
            for sample in read_samples(counters, seen):
                seen += 1
                activity = neural_activity(sample)
                if activity is not None and activity > 1 and sample_time(sample) >= request_utc:
                    return sample['utc']
        raise RuntimeError('No busy NPU sample while streaming decode output')


def read_samples(path, offset):
    for line in path.read_text(encoding='utf-8').splitlines()[offset:]:
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            break  # Writer may be midway through the newest line.


def sample_time(sample):
    return datetime.datetime.fromisoformat(sample['utc'].replace('Z', '+00:00'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--port', type=int, default=18080)
    parser.add_argument('--model', default='minicpm5-2b-npu',
                        help='installed model ID (default: %(default)s)')
    parser.add_argument('--abort-phase', choices=('decode', 'prefill'), default='decode',
                        help='decode gives the one-second counters time to sample activity')
    parser.add_argument('--output-dir', type=pathlib.Path,
                        help='results directory (default: a new system temporary directory)')
    args = parser.parse_args()
    request(args.port)
    models = request(args.port, path='/v1/models')['data']
    model = next((model for model in models if model['id'] == args.model), None)
    if model is None:
        parser.error(f'model is not served: {args.model}')
    if model['thinking_required']:
        parser.error(f'model requires thinking and cannot run this smoke test: {args.model}')
    thinking_off = {'enable_thinking': False}
    root = pathlib.Path(__file__).resolve().parent.parent
    if args.output_dir is None:
        evidence = pathlib.Path(tempfile.mkdtemp(prefix='echo-device-live-'))
    else:
        evidence = args.output_dir
        evidence.mkdir(parents=True, exist_ok=True)
    print(f'Results directory: {evidence}', file=sys.stderr, flush=True)
    events = []

    def event(name, **fields):
        record = {'event': name, 'utc': now(), **fields}
        events.append(record)
        (evidence / 'events.json').write_text(json.dumps(events, indent=2), encoding='utf-8')
        print(json.dumps(record), flush=True)

    output = evidence / 'counters.jsonl'
    recorder = subprocess.Popen(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                                 '-File', str(root / 'scripts' / 'record-device.ps1'),
                                 '-Output', str(output), '-ServerPid', str(args.pid)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    readiness = queue.Queue()
    threading.Thread(target=lambda: readiness.put(recorder.stdout.readline().strip()), daemon=True).start()
    try:
        if readiness.get(timeout=30) != 'READY':
            raise RuntimeError('Counter recorder failed to become ready')
        if args.abort_phase == 'prefill':
            prompt = ('Read these entries, then reply ready.\n' +
                      '\n'.join(f'Entry {i}: blue river green meadow.' for i in range(60)))
        else:
            prompt = ('Print the integers 1 through 300 in order, one per line. '
                      'Start with 1 immediately. Do not abbreviate or use ellipses.')
        body = {'model': args.model, 'stream': True, 'temperature': 0,
                'chat_template_kwargs': thinking_off,
                'max_tokens': 256 if args.abort_phase == 'prefill' else 512,
                'messages': [{'role': 'user', 'content': prompt}]}
        payload = json.dumps(body).encode()
        wire = (f'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{args.port}\r\n'
                f'Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n'
                'Connection: close\r\n\r\n').encode() + payload
        with socket.create_connection(('127.0.0.1', args.port), timeout=10) as client:
            client.sendall(wire)
            event('request_sent', model=args.model, phase=args.abort_phase,
                  promptCharacters=len(prompt), serverPid=args.pid)
            request_time = datetime.datetime.fromisoformat(events[-1]['utc'])
            busy_sample = None
            if args.abort_phase == 'decode':
                busy_sample = wait_for_decode(client, output, request_time)
            else:
                client.settimeout(3)
                try:
                    data = client.recv(1, socket.MSG_PEEK)
                except socket.timeout:
                    data = None
                if data is not None:
                    raise RuntimeError('Output/EOF before planned abort; not pre-output evidence')
            client.shutdown(socket.SHUT_RDWR)
            event('socket_abort', busySampleUtc=busy_sample)

        seen = 0
        busy = False
        zeros = []
        deadline = time.monotonic() + 150
        abort_time = datetime.datetime.fromisoformat(events[-1]['utc'])
        while time.monotonic() < deadline:
            if recorder.poll() is not None:
                raise RuntimeError('Counter recorder ended before idle verification')
            for sample in read_samples(output, seen):
                seen += 1
                if sample['event'] != 'sample':
                    continue
                value = neural_activity(sample)
                if value is None:
                    zeros = []
                    continue
                stamp = sample_time(sample)
                busy = busy or (stamp >= request_time and value > 1)
                if stamp >= abort_time and value == 0 and busy:
                    zeros.append(sample['utc'])
                else:
                    zeros = []
                if len(zeros) >= 3:
                    break
            if len(zeros) >= 3:
                break
            time.sleep(0.1)
        if len(zeros) < 3:
            raise RuntimeError('No verified busy-to-sustained-zero transition within deadline')
        idle = datetime.datetime.fromisoformat(zeros[0].replace('Z', '+00:00'))
        event('device_idle_observed', firstZeroUtc=zeros[0], consecutiveZeroSamples=len(zeros),
              abortToFirstZeroSeconds=(idle - abort_time).total_seconds(),
              scope='One-second server-PID neural counters; cooperative stop, not instant interruption')
        event('recovery_begin')
        recovery = {'model': args.model, 'max_tokens': 128, 'chat_template_kwargs': thinking_off,
                    'temperature': 0, 'messages': [{'role': 'user', 'content':
                                                    'What is the capital of France?'}]}
        answer = request(args.port, recovery)
        (evidence / 'recovery.json').write_text(json.dumps(answer, indent=2), encoding='utf-8')
        choice = answer['choices'][0]
        message = choice['message']
        if (answer['model'] != args.model or choice['finish_reason'] != 'stop'
                or not re.search(r'\bParis\b', message.get('content') or '', re.IGNORECASE)
                or message.get('reasoning_content')):
            raise RuntimeError(f'Expected a completed recovery answer containing Paris: {choice}')
        event('recovery_pass', answer=message['content'])
    except Exception as error:
        event('failed', error=str(error))
        raise
    finally:
        recorder.terminate()
        try:
            recorder.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            recorder.kill()
            recorder.communicate()


if __name__ == '__main__':
    main()
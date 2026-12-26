"""Windows-only independent NPU observation; never equate HTTP closure with idle."""

import argparse
import datetime
import http.client
import json
import pathlib
import queue
import socket
import subprocess
import threading
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def request(port, body=None):
    client = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
    try:
        if body is None:
            client.request('GET', '/health')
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--port', type=int, default=18080)
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    evidence = root / 'data' / 'verification' / ('device-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    evidence.mkdir(parents=True, exist_ok=False)
    events = []

    def event(name, **fields):
        record = {'event': name, 'utc': now(), **fields}
        events.append(record)
        (evidence / 'events.json').write_text(json.dumps(events, indent=2), encoding='utf-8')
        print(json.dumps(record), flush=True)

    request(args.port)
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
        # Full prompt is retained; no truncation or hidden thinking prompt suffix.
        body = {'model': 'qwen3-4b-npu', 'stream': True, 'max_tokens': 256,
                'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
                'messages': [{'role': 'user', 'content':
                              'Read these entries, then reply ready.\n' +
                              '\n'.join(f'Entry {i}: blue river green meadow.' for i in range(60))}]}
        payload = json.dumps(body).encode()
        wire = (f'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{args.port}\r\n'
                f'Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n'
                'Connection: close\r\n\r\n').encode() + payload
        with socket.create_connection(('127.0.0.1', args.port), timeout=10) as client:
            client.sendall(wire)
            event('request_sent', promptCharacters=len(body['messages'][0]['content']), serverPid=args.pid)
            client.settimeout(3)
            try:
                data = client.recv(1, socket.MSG_PEEK)
            except socket.timeout:
                data = None
            if data is not None:
                raise RuntimeError('Output/EOF before planned abort; not pre-output evidence')
            client.shutdown(socket.SHUT_RDWR)
            event('socket_abort')

        seen = 0
        busy = False
        zeros = []
        deadline = time.monotonic() + 150
        abort_time = datetime.datetime.fromisoformat(events[-1]['utc'])
        while time.monotonic() < deadline:
            if recorder.poll() is not None:
                raise RuntimeError('Counter recorder ended before idle verification')
            lines = output.read_text(encoding='utf-8').splitlines()
            for line in lines[seen:]:
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    break  # Writer may be midway through the newest line.
                seen += 1
                if sample['event'] != 'sample':
                    continue
                counters = sample['counters']
                neural = [c for c in counters if 'neural' in c['instance'].lower()]
                if not neural:
                    zeros = []
                    continue
                if any(c['status'] != 0 for c in counters):
                    raise RuntimeError('Invalid counter status')
                value = max(c['value'] for c in neural)
                busy = busy or value > 1
                stamp = datetime.datetime.fromisoformat(sample['utc'].replace('Z', '+00:00'))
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
        answer = request(args.port, {'model': 'qwen3-4b-npu', 'max_tokens': 32,
                                    'messages': [{'role': 'user', 'content':
                                                  'What is 1+1? Reply with only the final number.'}]})
        (evidence / 'recovery.json').write_text(json.dumps(answer, indent=2), encoding='utf-8')
        if answer['choices'][0]['message']['content'].strip() != '2':
            raise RuntimeError('Recovery answer was not 2')
        event('recovery_pass', answer='2')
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
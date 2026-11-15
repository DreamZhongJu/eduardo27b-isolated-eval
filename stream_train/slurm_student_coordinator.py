"""Use the existing continuation over a task-owned Slurm reverse tunnel."""
import json
import urllib.request
from stream_train import remote_student_coordinator as coordinator


def ssh_command():
    command = ['ssh', '-S', 'none', '-i', '/home/m20265227048/.ssh/id_ed25519_gdzhou_student_254859',
               '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
               '-o', 'StrictHostKeyChecking=yes', '-o', 'ExitOnForwardFailure=yes',
               '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
               '-o', 'ProxyCommand=setsid nc -X connect -x 127.0.0.1:17891 %h %p',
               '-N', '-T']
    for local, remote in ((18860, 28860), (18861, 28861), (18862, 28862)):
        command += ['-L', '127.0.0.1:%d:127.0.0.1:%d' % (local, remote)]
    return command + ['gdzhou@192.168.126.81']


def main():
    coordinator.ssh_command = ssh_command
    original_control = coordinator.Control
    nonce = coordinator.read_token('/data/m20265227048/artifacts/v100-bzhang-student/gdzhou-run-nonce')

    class SlurmControl(original_control):
        def health(self, ready=False):
            data = super().health(ready=ready)
            if data.get('slurm_job_id') != '254859' or data.get('run_nonce') != nonce:
                raise coordinator.RemoteError('Slurm task identity mismatch')
            return data

    coordinator.Control = SlurmControl
    old_wait_ready = coordinator.wait_ready

    def wait_ready_with_synthetic(control, tunnel, heartbeat, timeout=600):
        old_wait_ready(control, tunnel, heartbeat, timeout)
        body = json.dumps({'model': 'student-8b',
                           'messages': [{'role': 'user', 'content': 'What is 2 + 3?'}],
                           'temperature': 0, 'max_tokens': 32}).encode()
        request = urllib.request.Request('http://127.0.0.1:18761/v1/chat/completions',
            data=body, headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=180) as response:
            result = json.load(response)
        choices = result.get('choices') or []
        if not choices or not (choices[0].get('message') or {}).get('content'):
            raise coordinator.RemoteError('synthetic student smoke produced no answer')
        print('虚构题学生链路通过，准备单来源试点。', flush=True)

    coordinator.wait_ready = wait_ready_with_synthetic
    original = coordinator.proxy.Dispatcher
    token = coordinator.read_token('/data/m20265227048/artifacts/v100-bzhang-student/gdzhou-control.token')

    def dispatcher(address, upstreams, validator=None):
        return original(address, upstreams, validator=validator, upstream_token=token)

    coordinator.proxy.Dispatcher = dispatcher
    return coordinator.main()


if __name__ == '__main__':
    raise SystemExit(main())

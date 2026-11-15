"""Use the existing continuation over a task-owned Slurm reverse tunnel."""
from stream_train import remote_student_coordinator as coordinator


def ssh_command():
    command = ['ssh', '-S', '/tmp/m20265227048-jhli-cluster/control.sock',
               '-o', 'ControlMaster=no', '-o', 'BatchMode=yes',
               '-o', 'ExitOnForwardFailure=yes', '-N', '-T']
    for local, remote in ((18860, 28860), (18861, 28861), (18862, 28862)):
        command += ['-L', '127.0.0.1:%d:127.0.0.1:%d' % (local, remote)]
    return command + ['jhli@192.168.126.81']


def main():
    coordinator.ssh_command = ssh_command
    original = coordinator.proxy.Dispatcher
    token = coordinator.read_token('/data/m20265227048/artifacts/v100-bzhang-student/cluster-control.token')

    def dispatcher(address, upstreams, validator=None):
        return original(address, upstreams, validator=validator, upstream_token=token)

    coordinator.proxy.Dispatcher = dispatcher
    return coordinator.main()


if __name__ == '__main__':
    raise SystemExit(main())

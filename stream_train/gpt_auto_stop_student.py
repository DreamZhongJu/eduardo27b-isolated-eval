"""Apply the existing dedicated-service auto-stop guard to GPT continuation.

Keeps all original idle, database, model, PID and pidfd checks. Only the
recognised consumer entrypoint is extended to the continuation wrapper.
"""
import ctypes
import os
import select
import signal
from pathlib import Path
from stream_train import auto_stop_student as guard


def continuation_consumer(args, db_path):
    module = 'stream_train.gpt_continuation'
    matched = any(args[i:i+3] == ['-m', module, '_student_worker']
                  for i in range(len(args)-2))
    if not matched or args.count('student') != 1:
        return False
    value = guard.one_option(args, '--db')
    return os.path.isabs(value) and os.path.realpath(value) == str(db_path)


_original_validate = guard.validate_consumer
_original_pids = guard.consumer_pids


def _syscall(number, *args):
    # These syscall numbers are specific to Linux x86-64. Never fall back to
    # PID-based kill on unsupported hosts or when a syscall is blocked.
    if os.uname().sysname != 'Linux' or os.uname().machine not in ('x86_64', 'amd64'):
        raise guard.GuardError('当前系统不支持已核验的 pidfd 系统调用')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *[ctypes.c_long(x) for x in args])
    if result < 0:
        raise guard.GuardError('pidfd 系统调用不可用或被拒绝')
    return result


def open_pidfd(pid):
    if not isinstance(pid, int) or pid <= 1:
        raise guard.GuardError('进程编号不安全')
    # pidfd_open(pid, 0), Linux >= 5.3. PID identity is rechecked by guard
    # after opening, before a signal is sent to this pinned process.
    fd = _syscall(434, pid, 0)
    try:
        os.set_inheritable(fd, False)
    except OSError:
        os.close(fd)
        raise guard.GuardError('无法安全设置 pidfd') from None
    return fd


def stop_and_wait(fd, timeout=30):
    try:
        # pidfd_send_signal(fd, SIGTERM, NULL, 0), Linux >= 5.1.
        _syscall(424, fd, int(signal.SIGTERM), 0, 0)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        return bool(poller.poll(int(timeout * 1000)))
    except (guard.GuardError, OSError, ValueError):
        return False


def validate_consumer(pid, db_path, started=None):
    args, stamp = guard.proc_info(pid)
    if not continuation_consumer(args, db_path):
        return _original_validate(pid, db_path, started)
    if started is not None and stamp != started:
        raise guard.GuardError('学生消费者进程身份已变化')
    return stamp


def consumer_pids(db_path):
    found = _original_pids(db_path)
    try:
        processes = list(Path('/proc').iterdir())
    except OSError:
        raise guard.GuardError('无法扫描续跑消费者') from None
    for p in processes:
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.geteuid():
                continue
            args = [x.decode('utf-8','surrogateescape') for x in
                    (p/'cmdline').read_bytes().split(b'\0') if x]
            if continuation_consumer(args, db_path):
                found.add(int(p.name))
        except FileNotFoundError:
            continue
        except (PermissionError, OSError, guard.GuardError):
            raise guard.GuardError('无法安全核查续跑消费者') from None
    return found


def main():
    guard.validate_consumer = validate_consumer
    guard.consumer_pids = consumer_pids
    guard.open_pidfd = open_pidfd
    guard.stop_and_wait = stop_and_wait
    return guard.main()


if __name__ == '__main__':
    raise SystemExit(main())

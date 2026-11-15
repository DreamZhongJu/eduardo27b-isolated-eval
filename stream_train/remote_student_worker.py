"""Drainable student consumer using the existing durable Store and pipeline."""
import argparse
import concurrent.futures
import os
import signal
import sys
import threading
from stream_train import __main__ as app
from stream_train import gpt_continuation as continuation


def consume(store,cfg,workers,stop):
    errors=[]
    def worker():
        try:
            while not stop.is_set():
                if not app.run_one(store,cfg,None,['student']):
                    stop.wait(2)
        except BaseException as exc:
            errors.append(type(exc).__name__)
            stop.set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker) for _ in range(workers)]
        for f in futures:f.result()
    if errors:
        print('学生消费者异常类型:',errors[0],file=sys.stderr,flush=True)
        return 1
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',required=True);p.add_argument('--config',required=True)
    p.add_argument('--workers',type=int,default=16)
    a=p.parse_args()
    if not 1<=a.workers<=64:p.error('workers out of range')
    os.umask(0o077)
    continuation.validate_working(['--db',a.db,'--config',a.config])
    cfg=app.config(a.config)
    store=continuation.SelfReviewFirstStore(a.db)
    stop=threading.Event()
    def request_stop(signum,frame):stop.set()
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    print('学生消费者已启动；停止时等待在途作答落盘。',flush=True)
    return consume(store,cfg,a.workers,stop)

if __name__=='__main__':raise SystemExit(main())

#!/usr/bin/env python3
"""Read-only Chinese status table for the migrated BF16 queue."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import unicodedata


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in str(s))


def table(headers, rows):
    widths=[max(width(str(row[i])) for row in [headers]+rows) for i in range(len(headers))]
    bar='+' + '+'.join('-'*(x+2) for x in widths) + '+'
    print(bar)
    for n,row in enumerate([headers]+rows):
        print('| '+' | '.join(str(v)+' '*max(0,widths[i]-width(str(v))) for i,v in enumerate(row))+' |')
        if n==0:print(bar)
    print(bar)


def process_counts(work):
    found={'控制器':0,'学生服务':0,'学生消费者':0,'Agnes监督器':0,'Agnes执行进程':0}
    root=Path('/proc')
    controllers=set(); wrappers=[]
    for p in root.iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid != os.geteuid():continue
            args=[x.decode('utf-8','surrogateescape') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
        except OSError:continue
        if not args:continue
        if any(x.endswith('/a100_run.py') for x in args) and str(work) in args:
            found['控制器']+=1; controllers.add(p.name)
        if any(x.endswith('/a100_service_child.py') for x in args):
            try:
                i=args.index('--parent-pid'); wrappers.append(args[i+1])
            except (ValueError, IndexError):pass
        if str(work/'working.sqlite') not in args:continue
        if 'stream_train.remote_student_worker' in args:found['学生消费者']+=1
        if 'stream_train.gpt_continuation' in args and 'supervise' in args:found['Agnes监督器']+=1
        if 'stream_train.gpt_continuation' in args and '_api_worker' in args:found['Agnes执行进程']+=1
    found['学生服务']=sum(parent in controllers for parent in wrappers)
    return found


def latest_window(path):
    try:
        with path.open('rb') as f:
            f.seek(0,2); f.seek(max(0,f.tell()-65536)); data=f.read().decode('utf-8','replace')
        for line in reversed(data.splitlines()):
            try: v=json.loads(line)
            except ValueError:continue
            if 'current' in v and 'maximum' in v:return '%s / %s（最近日志）' % (v['current'],v['maximum'])
    except OSError:pass
    return '暂无记录'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',required=True)
    a=parser.parse_args(); work=Path(a.work).resolve()
    db=work/'working.sqlite'
    if not (work/'IMPORT_READY').is_file() or not db.is_file():
        print('未发现完整的 BF16 导入队列。');return 1
    try:
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=10) as con:
            data={(k,s):n for k,s,n in con.execute('SELECT kind,state,count(*) FROM jobs GROUP BY kind,state')}
            meta={k:json.loads(v) for k,v in con.execute("SELECT key,value FROM metadata WHERE key IN ('bf16_agn_pilot_v1','bf16_student_backend_v1')")}
        receipt=json.loads((work/'migration.json').read_text())
        baseline={(r['kind'],r['state']):r['count'] for r in receipt['source_counts']}
        found=process_counts(work)
        backend=meta.get('bf16_student_backend_v1',{}).get('manifest',{})
        pilot=meta.get('bf16_agn_pilot_v1',{}).get('kind','尚未完成')
        phases={'full_source':'完整来源','student_sample':'单个学生样本','api_task':'单个 API 任务','synthetic_only':'仅虚构题'}
        print('\nA100 BF16 数据接续状态（只读）')
        table(['项目','状态'], [
          ['控制器','运行中' if found['控制器'] else '未发现'],
          ['学生服务进程',found['学生服务']],['学生消费者',found['学生消费者']],
          ['Agnes 监督器 / 执行进程','%d / %d' % (found['Agnes监督器'],found['Agnes执行进程'])],
          ['学生精度',backend.get('precision','未绑定')],['学生卡',','.join(map(str,backend.get('gpu_indices',[]))) or '未绑定'],
          ['试点类型',phases.get(pilot,pilot)],['Agnes 窗口',latest_window(work/'bf16-logs'/'api-window.log')]])
        rows=[]
        for k,label in [('generate','出题'),('review','审核'),('equivalence','答案核对'),('student','学生作答'),('grade','判分')]:
            get=lambda state:data.get((k,state),0)
            rows.append([label,get('pending'),get('started'),get('done'),get('rejected'),get('unknown'),
                         get('done')-baseline.get((k,'done'),0)])
        print('\n任务进度');table(['阶段','待处理','进行中','已完成','已拒绝','未决','本次新增完成'],rows)
        print('单位为任务，不等于题目数；新增完成包含本轮试点。')
        print('旧未决与对应重试保留并可能同时显示，不可把未决与待处理直接相加。')
        print('学生卡为运行绑定，不代表当前显卡实时利用率。')
        return 0
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError):
        print('读取状态失败；未修改任何文件。');return 1

if __name__=='__main__':raise SystemExit(main())

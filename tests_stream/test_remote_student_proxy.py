import http.server
import json
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from stream_train.remote_student_proxy import Dispatcher

class Backend(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,data,content_type='application/json'):
        self.send_response(200);self.send_header('Content-Length',str(len(data)));self.send_header('Content-Type',content_type);self.end_headers();self.wfile.write(data)
    def do_GET(self):
        self.server.auth.append(self.headers.get('Authorization'))
        if self.path=='/v1/models':self.reply(b'{"data":[{"id":"student-8b"}]}')
        else:self.reply(b'vllm:num_requests_running 1\nvllm:num_requests_waiting 0\n','text/plain')
    def do_POST(self):
        self.server.auth.append(self.headers.get('Authorization'))
        data=self.rfile.read(int(self.headers['Content-Length']))
        self.server.received.append(data)
        self.reply(json.dumps({'model':'student-8b','backend':self.server.server_port}).encode())

class RemoteProxyTests(unittest.TestCase):
    def setUp(self):
        self.servers=[];self.threads=[]
        for _ in range(2):
            s=http.server.ThreadingHTTPServer(('127.0.0.1',0),Backend);s.received=[];s.auth=[];self.servers.append(s)
            t=threading.Thread(target=s.serve_forever,daemon=True);t.start();self.threads.append(t)
        self.proxy=Dispatcher(('127.0.0.1',0),[s.server_port for s in self.servers]);self.t=threading.Thread(target=self.proxy.serve_forever,daemon=True);self.t.start()
        self.base='http://127.0.0.1:%d'%self.proxy.server_port
        self.open=urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    def tearDown(self):
        self.proxy.shutdown();self.proxy.server_close();self.t.join()
        for s,t in zip(self.servers,self.threads):s.shutdown();s.server_close();t.join()
    def test_models_both_and_metrics_both(self):
        with self.open(self.base+'/v1/models') as r:self.assertEqual(json.load(r)['data'][0]['id'],'student-8b')
        with self.open(self.base+'/metrics') as r:self.assertEqual(r.read().count(b'vllm:num_requests_running'),2)
        self.assertTrue(all(a is None for s in self.servers for a in s.auth))
    def test_token_sent_to_all_upstreams_for_get_and_post(self):
        self.proxy._upstream_token='synthetic-token'
        with self.open(self.base+'/v1/models') as r:self.assertEqual(r.status,200)
        for _ in range(2):
            req=urllib.request.Request(self.base+'/v1/chat/completions',data=b'{}',method='POST')
            with self.open(req,timeout=5) as r:self.assertEqual(r.status,200)
        self.assertTrue(all(s.auth == ['Bearer synthetic-token']*2 for s in self.servers))
    def test_invalid_token_rejected(self):
        with self.assertRaises(ValueError):
            Dispatcher(('127.0.0.1',0),[s.server_port for s in self.servers],upstream_token='x\nheader: value')
    def test_round_robin_does_not_change_content(self):
        data=b'{"model":"student-8b","seed":123}'
        def call(_):
            req=urllib.request.Request(self.base+'/v1/chat/completions',data=data,method='POST')
            with self.open(req,timeout=5) as r:return json.load(r)['backend']
        with ThreadPoolExecutor(max_workers=16) as pool: got=list(pool.map(call,range(16)))
        self.assertEqual(len(set(got)),2)
        self.assertEqual(sorted(len(s.received) for s in self.servers),[8,8])
        self.assertTrue(all(x==data for s in self.servers for x in s.received))
    def test_failed_identity_never_forwards(self):
        self.proxy.validator=lambda:False
        req=urllib.request.Request(self.base+'/v1/chat/completions',data=b'private',method='POST')
        with self.assertRaises(urllib.error.HTTPError) as e:self.open(req,timeout=5)
        self.assertEqual(e.exception.code,503)
        self.assertEqual(sum(len(s.received) for s in self.servers),0)
    def test_duplicate_upstream_rejected(self):
        with self.assertRaises(ValueError):Dispatcher(('127.0.0.1',0),[self.servers[0].server_port]*2)
    def test_redirect_is_not_followed(self):
        class Redirect(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                self.send_response(302);self.send_header('Location','http://127.0.0.1:%d/stolen'%self.server.target);self.send_header('Content-Length','0');self.end_headers()
        redirect=http.server.ThreadingHTTPServer(('127.0.0.1',0),Redirect);redirect.target=self.servers[1].server_port
        t=threading.Thread(target=redirect.serve_forever,daemon=True);t.start()
        try:
            status,_,_=self.proxy.fetch('http://127.0.0.1:%d'%redirect.server_port,'/v1/chat/completions',b'private')
            self.assertEqual(status,302);self.assertEqual(len(self.servers[1].received),0)
        finally:redirect.shutdown();redirect.server_close();t.join()
    def test_no_replay_after_failure(self):
        self.servers[0].shutdown();self.servers[0].server_close()
        req=urllib.request.Request(self.base+'/v1/chat/completions',data=b'{}',method='POST')
        with self.assertRaises(urllib.error.HTTPError) as e:self.open(req,timeout=5)
        self.assertEqual(e.exception.code,502)
        self.assertEqual(len(self.servers[1].received),0)

if __name__=='__main__':unittest.main()

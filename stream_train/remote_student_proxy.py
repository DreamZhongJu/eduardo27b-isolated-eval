"""Loopback-only, non-retrying dispatcher for two SSH-forwarded vLLM servers."""
import argparse
import http.server
import itertools
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

MAX_BODY = 16 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Dispatcher(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 128

    def __init__(self, address, upstreams, validator=None, upstream_token=None):
        if len(upstreams) != 2 or len(set([address[1]] + list(upstreams))) != 3:
            raise ValueError('listener and upstream ports must be distinct')
        if upstream_token is not None and (not isinstance(upstream_token, str) or not upstream_token or any(c in upstream_token for c in '\r\n')):
            raise ValueError('invalid upstream token')
        super().__init__(address, Handler)
        self.upstreams = tuple('http://127.0.0.1:%d' % p for p in upstreams)
        self.validator = validator
        self._upstream_token = upstream_token
        self.order = itertools.cycle(range(len(self.upstreams)))
        self.mu = threading.Lock()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def pick(self):
        with self.mu:
            return self.upstreams[next(self.order)]

    def fetch(self, base, path, body=None, timeout=1800):
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        if self._upstream_token is not None:
            headers['Authorization'] = 'Bearer ' + self._upstream_token
        request = urllib.request.Request(base + path, data=body,
            headers=headers,
            method='POST' if body is not None else 'GET')
        try:
            with self.opener.open(request, timeout=timeout) as response:
                raw = response.read(MAX_BODY + 1)
                if len(raw) > MAX_BODY:
                    raise ValueError('response too large')
                return response.status, response.headers.get('Content-Type','application/json'), raw
        except urllib.error.HTTPError as e:
            raw = e.read(MAX_BODY + 1)
            if len(raw) > MAX_BODY:
                raise ValueError('response too large')
            return e.code, e.headers.get('Content-Type','application/json'), raw


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        # Requests contain private mathematics problems and answers.
        return

    def respond(self, status, content_type, raw):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def do_GET(self):
        if self.path not in ('/v1/models', '/metrics', '/metrics/'):
            return self.respond(404,'application/json',b'{}')
        try:
            results = [self.server.fetch(base,self.path,timeout=5) for base in self.server.upstreams]
            if any(status != 200 for status,_,_ in results):
                raise ValueError('upstream unavailable')
            if self.path == '/v1/models':
                for _,_,raw in results:
                    value=json.loads(raw)
                    if not any(x.get('id') == 'student-8b' for x in value.get('data',[])):
                        raise ValueError('upstream model mismatch')
                return self.respond(200,'application/json',results[0][2])
            return self.respond(200,'text/plain',b'\n'.join(x[2] for x in results))
        except (OSError, ValueError, TypeError, KeyError, urllib.error.URLError):
            return self.respond(503,'application/json',b'{"error":"student backend unavailable"}')

    def do_POST(self):
        if self.path != '/v1/chat/completions':
            return self.respond(404,'application/json',b'{}')
        try:
            if self.server.validator is not None and self.server.validator() is not True:
                return self.respond(503,'application/json',b'{"error":"student identity unavailable"}')
            length=int(self.headers.get('Content-Length','-1'))
            if length < 0 or length > MAX_BODY:
                return self.respond(400,'application/json',b'{"error":"invalid length"}')
            body=self.rfile.read(length)
            if len(body)!=length:
                raise ValueError('incomplete request')
            # One upstream only. On uncertain transport failure the caller
            # records an unknown outcome and schedules a traceable retry.
            status,content_type,raw=self.server.fetch(self.server.pick(),self.path,body)
            return self.respond(status,content_type,raw)
        except (OSError, ValueError, urllib.error.URLError):
            return self.respond(502,'application/json',b'{"error":"student backend unavailable"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=18761)
    p.add_argument('--upstream-ports',nargs=2,type=int,default=[18861,18862])
    p.add_argument('--upstream-token-file', help='file containing the upstream bearer token')
    args=p.parse_args()
    if any(not 1<=x<=65535 for x in [args.port]+args.upstream_ports) or len(set([args.port]+args.upstream_ports))!=3:p.error('invalid or duplicate ports')
    token=Path(args.upstream_token_file).read_text().strip() if args.upstream_token_file else None
    server=Dispatcher(('127.0.0.1',args.port),args.upstream_ports,upstream_token=token)
    try:server.serve_forever(poll_interval=.5)
    finally:server.server_close()

if __name__=='__main__':main()

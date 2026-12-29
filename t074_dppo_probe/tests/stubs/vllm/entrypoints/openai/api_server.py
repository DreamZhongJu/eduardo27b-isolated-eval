"""Loopback server started by the real serving command line in the end-to-end tests. Holds no model."""
import argparse
import http.server
import json
import os
import pathlib


def build_app(*_args, **_kwargs):
    raise RuntimeError("test stub")


async def init_app_state(*_args, **_kwargs):
    raise RuntimeError("test stub")


def occupy_gpus(mib):
    """Tell the fake nvidia-smi that this process uses its visible GPUs until it exits."""
    state = pathlib.Path(os.environ["T074_FAKE_GPU_STATE"])
    for gpu in os.environ["T074_FAKE_CVD"].split(","):
        (state / f"{gpu}.{os.getpid()}").write_text(f"{mib}\n", encoding="ascii")


class Handler(http.server.BaseHTTPRequestHandler):
    model = ""

    def _reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply({"object": "list", "data": [{"id": self.model, "object": "model"}]})

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--served-model-name")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args, _rest = parser.parse_known_args()
    Handler.model = args.served_model_name
    occupy_gpus(50_000)
    http.server.ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

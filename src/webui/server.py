# -*- coding: utf-8 -*-
"""WebUI 的 http.server 路由装配（从 scripts/webui.py 拆出，issue #1 P4-2）。"""
import json

from http.server import BaseHTTPRequestHandler

from .engine import PASS
from .pages import HTML_PAGE

def build_handler(session, html_page=None):
    page = HTML_PAGE if html_page is None else html_page

    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html):
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                self._send_html(page)
            elif self.path == "/api/state":
                self._send(session.state())
            elif self.path == "/api/search_progress":
                self._send({"progress": session.progress()})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            body = self._body()
            try:
                if self.path == "/api/human_move":
                    mv = int(body.get("move", PASS))
                    self._send(session.human_move(mv))
                elif self.path == "/api/human_pass":
                    self._send(session.human_pass())
                elif self.path == "/api/ai_move":
                    self._send(session.ai_move(
                        simulations=int(body.get("simulations", 50)),
                        mode=body.get("mode")))
                elif self.path == "/api/undo":
                    self._send(session.undo())
                elif self.path == "/api/reset":
                    color = body.get("color")
                    session.reset(human_color={"black": 1, "white": -1}.get(color))
                    self._send(session.state())
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as e:  # noqa: BLE001
                self._send({"error": f"{type(e).__name__}: {e}"}, 500)

        def log_message(self, *a):  # 静默默认访问日志
            pass

    return Handler

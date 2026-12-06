"""A 模块交互打分演示服务：只依赖 Python 标准库，不用装任何包。

运行：
    python demo_server.py
然后浏览器打开：http://127.0.0.1:7862

提供两个接口（网页 demo.html 调用）：
    POST /api/optimize   {raw, focus}  → 诊断 + 三版结果 + 按用户偏好排序的分数
    POST /api/feedback   {key, rating, reason} → 按用户意见再改一轮 + 优化轨迹

作者：成员 A
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import optimizer

HERE = Path(__file__).resolve().parent
# 单用户演示：保存最近一次生成的三版，供 feedback 接口取用
LAST = {"raw": "", "versions": []}


class Handler(BaseHTTPRequestHandler):
    def _send(self, data: dict, code: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html", "/demo.html"):
            html = (HERE / "demo.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception:
            self._send({"error": "请求格式不对"}, 400)
            return

        try:
            if self.path == "/api/optimize":
                raw = (data.get("raw") or "").strip()
                if not raw:
                    self._send({"error": "先写一句你想画的"}, 400)
                    return
                focus = list(data.get("focus") or [])
                insight = optimizer.analyze(raw)
                versions = optimizer.optimize(raw)
                LAST["raw"] = raw
                LAST["versions"] = versions
                self._send({
                    "诊断": insight,
                    "按你的偏好排序": optimizer.rank_for_user(versions, raw, focus),
                    "关注": focus,
                })
                return

            if self.path == "/api/feedback":
                key = data.get("key")
                target = next((v for v in LAST["versions"] if v.get("key") == key), None)
                if target is None:
                    self._send({"error": "请先生成三版"}, 400)
                    return
                try:
                    rating = int(data.get("rating", 3))
                except (TypeError, ValueError):
                    rating = 3
                reason = str(data.get("reason") or "")
                updated = optimizer.feedback_refine(target, LAST["raw"], rating, reason)
                for i, v in enumerate(LAST["versions"]):
                    if v.get("key") == key:
                        LAST["versions"][i] = updated
                self._send({"结果": updated})
                return

            self._send({"error": "not found"}, 404)
        except Exception as exc:
            self._send({"error": f"运行出错：{exc}"}, 500)

    def log_message(self, fmt, *args):
        pass  # 界面上不刷日志


if __name__ == "__main__":
    port = 7862
    print(f"A 模块交互打分演示已启动：http://127.0.0.1:{port}")
    print("按 Ctrl+C 停止")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

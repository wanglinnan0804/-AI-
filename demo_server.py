"""A 模块对话式演示服务：只用 Python 标准库，不用装任何包。

运行：
    python demo_server.py
浏览器打开：http://127.0.0.1:7862

接口（demo.html 调用）：
    POST /api/clarify   {raw}                     → 任务识别 + 追问问题
    POST /api/optimize  {raw, answers}            → 诊断 + 三版结构化提示词
    POST /api/revise    {key, instruction}        → 按用户指令改槽位
    POST /api/undo      {key}                     → 撤销上一轮
    POST /api/compare   {a, b}                    → 两版逐槽位对比
    POST /api/merge     {a, b, choose}            → 按选择拼接两版

作者：成员 A
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import optimizer

HERE = Path(__file__).resolve().parent
LAST = {"raw": "", "profile": None, "versions": []}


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
            if self.path == "/api/clarify":
                raw = (data.get("raw") or "").strip()
                if not raw:
                    self._send({"error": "先写下你想让 AI 做的事"}, 400)
                    return
                profile = optimizer.detect_profile(raw)
                LAST["raw"] = raw
                LAST["profile"] = profile
                self._send({
                    "任务": profile["任务"],
                    "任务来源": profile.get("来源", ""),
                    "槽位": profile["槽位"],
                    "问题": optimizer.clarify(raw, profile),
                })
                return

            if self.path == "/api/optimize":
                raw = (data.get("raw") or "").strip()
                if not raw:
                    self._send({"error": "先写下你想让 AI 做的事"}, 400)
                    return
                profile = data.get("profile") or optimizer.detect_profile(raw)
                answers = data.get("answers") or {}
                LAST["raw"] = raw
                LAST["profile"] = profile
                LAST["versions"] = optimizer.optimize(raw, answers, profile)
                self._send({
                    "诊断": optimizer.analyze(raw, profile),
                    "版本": LAST["versions"],
                })
                return

            if self.path in ("/api/revise", "/api/undo", "/api/redo",
                             "/api/addslot", "/api/resolve", "/api/conflicts"):
                key = data.get("key")
                version = optimizer.get_version(LAST["versions"], key)
                if version is None:
                    self._send({"error": "请先生成三版"}, 400)
                    return
                if self.path == "/api/conflicts":
                    self._send({"冲突": optimizer.conflict_options(version)})
                    return
                if self.path == "/api/undo":
                    updated = optimizer.undo(version)
                elif self.path == "/api/redo":
                    updated = optimizer.redo(version)
                elif self.path == "/api/addslot":
                    updated = optimizer.add_custom_slot(
                        version, str(data.get("name") or ""), str(data.get("value") or ""))
                elif self.path == "/api/resolve":
                    updated = optimizer.resolve_conflict(
                        version, str(data.get("desc") or ""), str(data.get("keep") or "A"))
                else:
                    updated = optimizer.revise(
                        version, str(data.get("instruction") or ""),
                        LAST["raw"], LAST["profile"])
                for i, v in enumerate(LAST["versions"]):
                    if v.get("key") == key:
                        LAST["versions"][i] = updated
                self._send({"版本": updated})
                return

            if self.path in ("/api/compare", "/api/merge"):
                a = optimizer.get_version(LAST["versions"], data.get("a"))
                b = optimizer.get_version(LAST["versions"], data.get("b"))
                if a is None or b is None:
                    self._send({"error": "请先生成三版"}, 400)
                    return
                if self.path == "/api/compare":
                    self._send({"对比": optimizer.compare(a, b)})
                else:
                    self._send({"版本": optimizer.merge(a, b, data.get("choose") or {})})
                return

            self._send({"error": "not found"}, 404)
        except Exception as exc:
            self._send({"error": f"运行出错：{exc}"}, 500)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    port = 7862
    print(f"A 模块对话式演示已启动：http://127.0.0.1:{port}")
    print("按 Ctrl+C 停止")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

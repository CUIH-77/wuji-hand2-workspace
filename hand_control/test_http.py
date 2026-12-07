"""Test local-origin and preview-mode boundaries without running an engine or SDK."""
import http.client
import json
import threading
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from . import app
from .app import Panel, make_handler


class FaultPersistenceTests(unittest.TestCase):
    def test_fault_snapshot_survives_restart_and_events_append(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, "EVENT_DIR", Path(directory)):
            self.assertIsNone(app.load_last_fault())
            record = {"timestamp": "2026-12-07T08:40:07+00:00", "faults": [{"code": 7}]}
            app.save_fault(record)
            self.assertEqual(app.load_last_fault(), record)
            app.save_fault(record)
            self.assertEqual(len((Path(directory) / "events.jsonl").read_text().splitlines()), 2)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.panel = Panel()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.port = self.server.server_port
        self.server.RequestHandlerClass = make_handler(self.panel, "test-token", self.port)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, method, path, payload=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        base = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}",
                "X-Control-Token": "test-token"}
        base.update(headers or {})
        body = json.dumps(payload) if payload is not None else None
        connection.request(method, path, body=body, headers=base)
        response = connection.getresponse()
        result = response.status, response.read()
        connection.close()
        return result

    def test_page_and_initial_preview_state(self):
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn('data-pose="pinch"', html.decode())
        status, state = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(state)["allow_real"])

    def test_foreign_origin_cannot_send_commands(self):
        code, _ = self.request("POST", "/api/action", {"action": "pose", "pose": "open", "client": "test"},
                               {"Origin": "https://example.org"})
        self.assertEqual(code, 403)
        self.assertTrue(self.panel.commands.empty())

    def test_wrong_host_cannot_read_page(self):
        code, _ = self.request("GET", "/", headers={"Host": "example.org"})
        self.assertEqual(code, 403)

    def test_missing_control_token_cannot_stop_or_actuate(self):
        code, _ = self.request("POST", "/api/action", {"action": "stop", "client": "test"},
                               {"X-Control-Token": ""})
        self.assertEqual(code, 403)
        self.assertFalse(self.panel.stop_requested.is_set())

    def test_preview_mode_rejects_both_arm_and_limit_writes(self):
        for action in ("arm", "limits"):
            code, _ = self.request("POST", "/api/action", {"action": action, "client": "test"})
            self.assertEqual(code, 403)
        self.assertTrue(self.panel.commands.empty())

    def test_stop_bypasses_full_command_queue(self):
        for _ in range(16):
            self.panel.commands.put_nowait({"action": "pose", "pose": "open", "client": "test"})
        code, _ = self.request("POST", "/api/action", {"action": "stop", "client": "test"})
        self.assertEqual(code, 202)
        self.assertTrue(self.panel.stop_requested.is_set())

    def test_invalid_pose_not_queued_and_heartbeat_not_queued(self):
        code, _ = self.request("POST", "/api/action", {"action": "pose", "pose": "bad", "client": "test"})
        self.assertEqual(code, 400)
        code, _ = self.request("POST", "/api/action", {"action": "heartbeat", "client": "test"})
        self.assertEqual(code, 202)
        self.assertTrue(self.panel.commands.empty())
        self.assertGreater(self.panel.heartbeat_time("test"), 0)


if __name__ == "__main__":
    unittest.main()

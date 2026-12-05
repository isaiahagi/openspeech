"""The playground's request handling, exercised over a real loopback socket."""

import argparse
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest import mock

from playground import server


class HTTPTestCase(unittest.TestCase):
    host = "127.0.0.1"
    allow_host: tuple = ()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.engine = server.Engine(argparse.Namespace(
            checkpoint_root=root, default_checkpoint_path=root / "latest.pt", min_free_mib=0, threads=1,
            idle_unload_minutes=5, host=self.host, allow_host=list(self.allow_host)))
        quiet = mock.patch.object(server, "print", create=True)
        quiet.start()
        self.addCleanup(quiet.stop)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.engine))
        thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        connection = HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, dict(response.headers), response.read()
        finally:
            connection.close()

    def post(self, path: str, body: bytes, **headers):
        status, _, data = self.request("POST", path, body, {"Content-Type": "application/json", **headers})
        return status, json.loads(data)


class RequestBodyTests(HTTPTestCase):
    def test_invalid_content_length_is_a_bad_request(self):
        for value in ("abc", "-1"):
            with self.subTest(value=value):
                status, payload = self.post("/api/synthesize", b"", **{"Content-Length": value})
                self.assertEqual((status, payload["error"]), (400, "Invalid Content-Length"))

    def test_json_that_is_not_an_object_is_a_bad_request(self):
        for body in (b"[]", b"3", b'"text"', b"null", b"{"):
            with self.subTest(body=body):
                self.assertEqual(self.post("/api/synthesize", body)[0], 400)

    def test_null_or_numeric_text_is_not_read_aloud(self):
        with mock.patch.object(self.engine, "synthesize") as synthesize:
            for body in (b'{"text": null}', b'{"text": 12}', b'{"text": ["a"]}'):
                with self.subTest(body=body):
                    status, payload = self.post("/api/synthesize", body)
                    self.assertEqual((status, payload["error"]), (400, "'text' must be a string"))
        synthesize.assert_not_called()

class HostHeaderTests(HTTPTestCase):
    allow_host = ("Demo.Example",)

    def test_a_rebound_domain_cannot_reach_the_server(self):
        for method in ("GET", "POST"):
            with self.subTest(method=method):
                status, _, _ = self.request(method, "/api/status", b"{}" if method == "POST" else None,
                                            {"Host": "attacker.example:7860"})
                self.assertEqual(status, 403)

    def test_loopback_names_and_allowed_hosts_work(self):
        for host in ("127.0.0.1:7860", "localhost", "[::1]:7860", "demo.example"):
            with self.subTest(host=host):
                self.assertEqual(self.request("GET", "/api/status", headers={"Host": host})[0], 200)

    def test_a_server_bound_for_a_container_accepts_any_name(self):
        self.assertTrue(server.host_allowed("space.example", "0.0.0.0", []))
        self.assertFalse(server.host_allowed("[not-an-address", "127.0.0.1", []))

class ServerErrorTests(HTTPTestCase):
    def test_unexpected_synthesis_errors_are_logged_with_a_traceback(self):
        console = StringIO()
        with mock.patch.object(self.engine, "synthesize", side_effect=KeyError("boom")), \
                redirect_stderr(console):
            status, payload = self.post("/api/synthesize", b'{"text": "hi"}')
        self.assertEqual((status, payload["error"]), (500, "KeyError: 'boom'"))
        self.assertIn("Traceback", console.getvalue())

    def test_a_failing_listing_returns_json_instead_of_dropping_the_connection(self):
        with mock.patch.object(self.engine, "checkpoints", side_effect=PermissionError("denied")), \
                redirect_stderr(StringIO()):
            status, _, data = self.request("GET", "/api/checkpoints")
        self.assertEqual((status, json.loads(data)["error"]), (500, "PermissionError: denied"))

class StaticFileTests(HTTPTestCase):
    def test_pages_are_served_with_restrictive_headers(self):
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"OpenSpeech Playground", body)
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual((headers["Referrer-Policy"], headers["X-Content-Type-Options"]), ("no-referrer", "nosniff"))
        # The policy forbids inline code, so the page must not rely on any.
        self.assertNotRegex(body.decode(), r"<script>|<style|\son\w+=|\sstyle=")

    def test_the_default_favicon_path_serves_the_brand_icon(self):
        status, headers, body = self.request("GET", "/favicon.ico")
        self.assertEqual((status, headers["Content-Type"]), (200, "image/x-icon"))
        self.assertEqual(body, (server.BRAND / "favicon.ico").read_bytes())

    def test_only_listed_folders_and_types_are_served(self):
        for path in ("/static/../server.py", "/static/%2e%2e", "/static/..", "/brand/../README.md",
                     "/playground/server.py"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)


if __name__ == "__main__":
    unittest.main()

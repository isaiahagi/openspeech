"""The playground's request handling, exercised over a real loopback socket."""

import argparse
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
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


if __name__ == "__main__":
    unittest.main()

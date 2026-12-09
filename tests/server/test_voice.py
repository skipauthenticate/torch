"""Exercise the optional speech API through real loopback connections. No models are needed."""
import http.client
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from torch_server.http import Server  # noqa: E402


class SpeechService(BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply(200, "application/json", b'{"status":"ok"}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((self.path, self.headers, body))
        if body == b"hold":
            self.server.waiting.set()
            if self.connection.recv(1) == b"":
                self.server.cancelled.set()
            return
        if body == b"stream":
            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"2\r\nab\r\n")
            self.server.release.wait(4)
            self.wfile.write(b"2\r\ncd\r\n0\r\n\r\n")
            return
        if body == b"invalid":
            self.reply(422, "application/json", b'{"error":"invalid audio"}')
        else:
            self.reply(200, "audio/wav", b"\x00\x80\xff")

    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Voice(unittest.TestCase):
    def listen(self, server):
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def setUp(self):
        self.speech = ThreadingHTTPServer(("127.0.0.1", 0), SpeechService)
        self.speech.received = []
        self.speech.waiting, self.speech.cancelled = threading.Event(), threading.Event()
        self.speech.release = threading.Event()
        self.torch = Server(("127.0.0.1", 0), None, SimpleNamespace(context=1024), "chat", api_key="test",
                            voice_port=self.listen(self.speech))
        self.port = self.listen(self.torch)

    def request(self, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            c.request("GET" if body is None else "POST", path, body,
                      {"Authorization": "Bearer test", "Content-Type": "application/json"} | headers)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def test_audio_and_health(self):
        self.assertEqual(self.request("/v1/audio/health"), (200, b'{"status":"ok"}'))
        path = "/v1/audio/speech"
        self.assertEqual(self.request(path, b'{"input":"Hi"}'), (200, b"\x00\x80\xff"))
        path = "/v1/audio/transcriptions"
        media = "multipart/form-data; boundary=atlas"
        self.assertEqual(self.request(path, b"upload", **{"Content-Type": media})[0], 200)
        received_path, headers, body = self.speech.received[-1]
        self.assertEqual((received_path, headers["Content-Type"], body), (path, media, b"upload"))
        self.assertNotIn("Authorization", headers)
        self.assertEqual(self.request(path, b"invalid", **{"Content-Type": "audio/wav"}),
                         (422, b'{"error":"invalid audio"}'))

    def test_limits_and_service_failure(self):
        path = "/v1/audio/speech"
        self.assertEqual(self.request(path, b"{}", Authorization="")[0], 401)
        self.assertEqual(self.request(path, b"{}", Origin="https://other.example")[0], 403)
        self.torch.max_body = 1
        self.assertEqual(self.request(path, b"{}")[0], 413)
        self.assertFalse(self.speech.received)
        self.speech.shutdown()
        self.speech.server_close()
        self.assertEqual(self.request("/v1/audio/health")[0], 502)
        self.assertEqual(self.request("/v1/models")[0], 200)
        self.torch.voice_port = None
        self.assertEqual(self.request("/v1/audio/health")[0], 404)

    def test_disconnect_while_waiting_for_speech(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            c.request("POST", "/v1/audio/speech", b"hold",
                      {"Authorization": "Bearer test", "Content-Type": "application/json"})
            self.assertTrue(self.speech.waiting.wait(2))
        finally:
            c.close()
        self.assertTrue(self.speech.cancelled.wait(2))

    def test_first_pcm_chunk_arrives_before_the_last(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            c.request("POST", "/v1/audio/speech", b"stream",
                      {"Authorization": "Bearer test", "Content-Type": "application/json"})
            with c.getresponse() as r:
                self.assertEqual(r.getheader("Content-Type"), "audio/pcm")
                self.assertEqual(r.read(2), b"ab")
                self.speech.release.set()
                self.assertEqual(r.read(), b"cd")
        finally:
            self.speech.release.set()
            c.close()

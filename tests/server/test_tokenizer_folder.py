"""The server's exported tokenizer folder: gone when the server ends, on SIGTERM too, and swept at the next start when
the server was killed outright. No engine or model: a stand-in for `torch inspect --export-tokenizer`."""
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
from torch_server.__main__ import TOKENIZER_PREFIX, exported_tokenizer, sweep_tokenizers  # noqa: E402

FAKE_TORCH = '#!/bin/sh\nprintf "{}" > "$3/tokenizer.json"\n'  # torch inspect --export-tokenizer DIR MODEL
CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
from torch_server.__main__ import exported_tokenizer
with exported_tokenizer(sys.argv[2], "model.gguf", sys.argv[3]) as d:
    print(d, flush=True)
    time.sleep(60)
"""


class TokenizerFolder(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.torch = self.root / "torch"
        self.torch.write_text(FAKE_TORCH)
        self.torch.chmod(0o755)

    def tearDown(self):
        for p in sorted(self.root.rglob("*"), reverse=True):
            p.unlink() if p.is_file() or p.is_symlink() else p.rmdir()
        self.root.rmdir()

    def folders(self):
        return sorted(p.name for p in self.root.glob(TOKENIZER_PREFIX + "*"))

    def test_gone_after_the_server(self):
        with exported_tokenizer(str(self.torch), "model.gguf", self.root) as d:
            self.assertTrue((d / "tokenizer.json").is_file())
            self.assertTrue(d.name.startswith(f"{TOKENIZER_PREFIX}{os.getpid()}-"))
        self.assertEqual(self.folders(), [])

    def test_gone_on_sigterm(self):
        child = subprocess.Popen([sys.executable, "-c", CHILD, str(ROOT / "server"), str(self.torch), str(self.root)],
                                 stdout=subprocess.PIPE, text=True)
        d = Path(child.stdout.readline().strip())
        self.assertTrue((d / "tokenizer.json").is_file())
        child.send_signal(signal.SIGTERM)
        self.assertEqual(child.wait(10), -signal.SIGTERM)  # it still ends as SIGTERM ends it
        child.stdout.close()
        self.assertEqual(self.folders(), [])

    def test_killed_servers_swept(self):
        child = subprocess.Popen([sys.executable, "-c", CHILD, str(ROOT / "server"), str(self.torch), str(self.root)],
                                 stdout=subprocess.PIPE, text=True)
        killed = Path(child.stdout.readline().strip())
        child.kill()
        child.wait(10)
        child.stdout.close()
        self.assertTrue(killed.is_dir())  # SIGKILL leaves it
        live = self.root / f"{TOKENIZER_PREFIX}{os.getppid()}-x"  # a running process's (the test runner's parent)
        old = self.root / f"{TOKENIZER_PREFIX}abc123"  # an older server's name, without a process id: kept
        live.mkdir()
        old.mkdir()
        sweep_tokenizers(self.root)
        self.assertEqual(self.folders(), sorted([live.name, old.name]))


if __name__ == "__main__":
    unittest.main()

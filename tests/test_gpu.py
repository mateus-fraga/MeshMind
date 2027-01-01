"""One AI model on the video card at a time, between processes too."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from meshmind import gpu  # noqa: E402
from meshmind.mcp_server import MeshMindMCPServer  # noqa: E402
from meshmind.neural import NeuralRequest, create_default_registry  # noqa: E402

SLEEP = "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(60)"


class TestOneModelAtATime(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.dict(os.environ, {"MESHMIND_GPU_LOCK": str(self.dir / "gpu.lock"), "PYTHONPATH": str(SRC)})
        patch.start()
        self.addCleanup(patch.stop)

    def model(self, name: str = "Kimodo") -> subprocess.Popen:
        ready = self.dir / "ready"
        process = subprocess.Popen(
            [sys.executable, "-m", "meshmind", "gpu", "run", "--name", name, "--", sys.executable, "-c", SLEEP, str(ready)],
            start_new_session=os.name != "nt",
        )
        self.addCleanup(self.stop, process)
        until = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < until:
            time.sleep(0.05)
        self.assertTrue(ready.exists())
        return process

    def stop(self, process: subprocess.Popen) -> None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
        else:
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
        process.wait()

    def smi(self, apps: list[list[str]], card: tuple[str, ...] = ("RTX 5060", "8192", "7000")) -> None:
        answer = lambda query: apps if "compute" in query else [list(card)]  # noqa: E731
        patch = mock.patch.object(gpu, "_smi", side_effect=answer)
        patch.start()
        self.addCleanup(patch.stop)

    def generate(self):  # noqa: ANN201
        template = f'["{Path(sys.executable).as_posix()}", "-c", "open(r\'{self.dir}/ran\', \'w\')", "{{output}}"]'
        with mock.patch.dict(os.environ, {"MESHMIND_PARTCRAFTER_CMD": template}):
            registry = create_default_registry()
        picture = self.dir / "a.png"
        picture.write_bytes(b"x")
        request = NeuralRequest(
            backend_id="partcrafter", image_path=picture, output_path=self.dir / "o.glb", background_remover="none"
        )
        with mock.patch("meshmind.neural.subprocess_adapter.is_cut_out", return_value=False):
            return registry.generate(request)

    def test_second_model_is_refused_until_the_first_ends(self) -> None:
        first = self.model()
        self.assertEqual(gpu.status()["running"]["model"], "Kimodo")
        result = self.generate()
        self.assertFalse(result.ok)
        self.assertIn("'Kimodo'", result.error)
        self.assertTrue(result.metadata["gpu_busy"])
        self.assertFalse((self.dir / "ran").exists())
        done = subprocess.run([sys.executable, "-m", "meshmind", "gpu", "run", "--name", "X", "--wait", "0", "--", sys.executable, "-c", ""], capture_output=True, check=False)
        self.assertEqual(done.returncode, gpu.BUSY_EXIT_CODE)
        self.stop(first)
        for _ in range(50):  # a busy computer takes a moment to let go of the lock
            if gpu.status()["running"] is None:
                break
            time.sleep(0.1)
        self.assertIsNone(gpu.status()["running"])
        self.generate()
        self.assertTrue((self.dir / "ran").exists())

    def test_the_next_model_waits_and_then_runs(self) -> None:
        first, done = self.model("First"), self.dir / "second"
        second = subprocess.Popen(
            [sys.executable, "-m", "meshmind", "gpu", "run", "--name", "Second", "--", sys.executable, "-c",
             "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()", str(done)],
            stderr=subprocess.PIPE, text=True,
        )
        self.assertIn("'First'", second.stderr.readline())
        self.assertFalse(done.exists())
        self.stop(first)
        second.communicate(timeout=20)
        self.assertEqual((second.returncode, done.exists()), (0, True))

    def test_two_at_the_same_time_never_overlap(self) -> None:
        log = self.dir / "log"
        code = "import sys, time; f = open(sys.argv[1], 'a', buffering=1); f.write('in\\n'); time.sleep(0.4); f.write('out\\n')"
        command = [sys.executable, "-m", "meshmind", "gpu", "run", "--name", "X", "--", sys.executable, "-c", code, str(log)]
        for process in [subprocess.Popen(command, stderr=subprocess.DEVNULL) for _ in range(4)]:
            self.assertEqual(process.wait(timeout=60), 0)
        self.assertEqual(log.read_text().split(), ["in", "out"] * 4)

    def test_the_tool_waits_before_answering(self) -> None:
        self.model("First")
        with mock.patch.dict(os.environ, {"MESHMIND_TRIPOSR_CMD": f'["{Path(sys.executable).as_posix()}"]'}):
            server = MeshMindMCPServer()
        (self.dir / "a.png").write_bytes(b"x")
        began = time.monotonic()
        answer = server.call_tool("neural_generate_asset", {
            "backend_id": "triposr", "image_path": str(self.dir / "a.png"), "output_path": str(self.dir / "o.glb"), "wait_seconds": 1,
        })
        self.assertEqual((answer["state"], answer["ok"]), ("waiting", False))
        self.assertGreaterEqual(time.monotonic() - began, 1)

    @unittest.skipIf(os.name == "nt", "signals of Linux and macOS")
    def test_a_model_that_outlives_its_server_keeps_the_card(self) -> None:
        first = self.model()
        os.kill(first.pid, 9)
        first.wait()
        with self.assertRaises(gpu.GpuBusy):
            with gpu.turn("Another"):
                pass

    def test_a_model_of_the_user(self) -> None:
        self.smi([["42", "/usr/local/bin/ollama", "5000"], ["43", "/opt/blender/blender", "900"], ["44", "python3", "80"]])
        result = self.generate()
        self.assertIn("ollama (process 42)", result.error)
        self.assertNotIn("blender", result.error)
        self.assertNotIn("44", result.error)
        self.assertFalse(gpu.status()["free_for_a_model"])
        with mock.patch.dict(os.environ, {"MESHMIND_GPU_CHECK": "off"}), gpu.turn("Mine"):
            pass

    def test_windows_does_not_tell_the_memory(self) -> None:
        self.smi([["42", r"C:\ComfyUI\python.exe", "[N/A]"], ["43", r"C:\Windows\explorer.exe", "[N/A]"]])
        self.assertEqual([m["program"] for m in gpu.other_models()], ["python.exe"])

    def test_little_free_memory_warns(self) -> None:
        self.smi([], ("RTX 5060", "8192", "3000"))
        self.assertIn("2.9 of 8.0 GB", gpu.low_memory(18) or "")
        self.assertIsNone(gpu.low_memory(None))

    def test_queue_that_cannot_be_written(self) -> None:
        (self.dir / "file").touch()
        with mock.patch.dict(os.environ, {"MESHMIND_GPU_LOCK": str(self.dir / "file" / "gpu.lock")}):
            self.assertIn("MESHMIND_GPU_LOCK", gpu.status()["error"])
            with self.assertRaisesRegex(RuntimeError, "MESHMIND_GPU_LOCK"), gpu.turn("X"):
                pass

    def test_junk_in_the_note(self) -> None:
        with gpu.turn("X"):
            (self.dir / "gpu.json").write_text('{"model": "X", "started": "yesterday"}')
            self.assertEqual(gpu.status()["running"], {"model": "X", "seconds": 0})

    def test_the_tool(self) -> None:
        self.smi([])
        answer = MeshMindMCPServer().call_tool("gpu_status", {})
        self.assertTrue(answer["free_for_a_model"])
        self.assertEqual(answer["run_prefix"][-1], "--")


if __name__ == "__main__":
    unittest.main()

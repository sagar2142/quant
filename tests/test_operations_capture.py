"""One job's capture must not swallow another thread's output.

`contextlib.redirect_stdout` assigns the process-wide `sys.stdout`, but the
ingest and the cycle run on the job runner's single worker thread while the
server keeps serving on others. The first version of `_captured` used it
directly, so for the several minutes an ingest takes, uvicorn's logging
vanished from the terminal and surfaced inside the job's output instead.

These tests pin the property that broke, not the implementation that broke it:
a capture is scoped to the thread that asked for it.
"""

from __future__ import annotations

import threading

from apps.api.operations import _captured, _thread_stdout


class TestCaptureIsThreadScoped:
    def test_another_thread_s_output_is_not_swallowed(self) -> None:
        holding, release = threading.Event(), threading.Event()
        leaked: list[str] = []

        def capturing() -> None:
            with _thread_stdout().capture() as buffer:
                holding.set()
                release.wait(5)
            leaked.append(buffer.getvalue())

        worker = threading.Thread(target=capturing)
        worker.start()
        assert holding.wait(5)

        # Printed while the worker holds a capture. It belongs on the real
        # stream, which is what a process-wide redirect would deny it.
        with _thread_stdout().capture() as mine:
            print("outer thread")  # noqa: T201 - printing is the subject
        release.set()
        worker.join(5)

        assert "outer thread" not in leaked[0]
        assert "outer thread" in mine.getvalue()

    def test_the_capturing_thread_still_gets_its_own_output(self) -> None:
        def entry(argv: list[str]) -> int:
            print(f"ran with {argv[0]}")  # noqa: T201 - printing is the subject
            return 0

        result = _captured(["--top"], entry, lambda _stage: None)
        assert result == {"exit_code": 0, "output": ["ran with --top"]}

    def test_stdout_is_restored_after_a_capture(self) -> None:
        with _thread_stdout().capture():
            pass
        # The shim stays installed -- that is the point of installing it once --
        # but it must be transparent again the moment the capture ends, or the
        # next thing this thread prints goes into a buffer nobody reads.
        assert getattr(_thread_stdout()._local, "buffer", None) is None

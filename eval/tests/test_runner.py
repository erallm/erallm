"""0-GPU mock-HTTP tests for `erallm-eval run` server profiles, resume, replay, and prompt_ids."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from erallm_eval import RunConfig, run_benchmark
from erallm_eval.cli import main as cli_main


class _MockServerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.reject_ids_http_400: bool = False
        self.corrupt_prompt_tokens: bool = False
        self.omit_usage_and_finish_reason: bool = False
        self.nondeterministic_on_replay: bool = False
        self.force_length_truncation: bool = False
        self._call_counts: dict[str, int] = {}

    def next_response(self, req_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = req_body.get("prompt")
        if self.reject_ids_http_400 and isinstance(prompt, list):
            return 400, {"error": {"message": "prompt token IDs not supported"}}

        key = json.dumps(prompt)
        call_idx = self._call_counts.get(key, 0) + 1
        self._call_counts[key] = call_idx

        max_tokens = int(req_body.get("max_tokens", 128))
        base_text = f"#### {len(prompt) if isinstance(prompt, list) else len(str(prompt))}"
        if self.nondeterministic_on_replay and call_idx > 1:
            base_text = f"#### {999 + call_idx}"

        if self.omit_usage_and_finish_reason:
            return 200, {
                "id": f"cmpl-{call_idx}",
                "choices": [{"index": 0, "text": base_text, "finish_reason": None}],
            }

        ptok = len(prompt) if isinstance(prompt, list) else 7
        if self.corrupt_prompt_tokens:
            ptok += 1

        ctok = max_tokens if self.force_length_truncation else 12
        finish_reason = "length" if self.force_length_truncation else "stop"

        return 200, {
            "id": f"cmpl-{call_idx}",
            "choices": [{"index": 0, "text": base_text, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "total_tokens": ptok + ctok,
            },
            "timings": {
                "prompt_n": ptok,
                "predicted_n": ctok,
                "predicted_per_second": 120.0,
            },
        }


@contextmanager
def _mock_completions_server(state: _MockServerState) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, obj: dict[str, Any], req_id: str) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", req_id)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-erallm-model"}]}, "req-models")
                return
            self._send_json(404, {"error": "not found"}, "req-404")

        def do_POST(self) -> None:
            if self.path != "/v1/completions":
                self._send_json(404, {"error": "not found"}, "req-404")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            state.requests.append(body)
            state.headers.append({k.lower(): v for k, v in self.headers.items()})
            status, resp = state.next_response(body)
            self._send_json(status, resp, f"req-{len(state.requests)}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _write_pack(path: Path, n: int = 4) -> None:
    rows = [
        {
            "id": f"gsm_{i}",
            "index": i,
            "prompt_ids": [100 + i, 200 + i, 300 + i],
            "rendered": f"Question {i}?",
            "gold": "3",
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("profile", "expected_keys", "forbidden_keys"),
    [
        ("erallm", {"top_k": 0, "min_p": 0.0, "top_p": 1.0, "temperature": 0.0}, {"cache_prompt"}),
        (
            "llama-server",
            {"top_k": 0, "min_p": 0.0, "cache_prompt": False, "top_p": 1.0, "temperature": 0.0},
            set(),
        ),
        ("tabbyapi", {"top_p": 1.0, "temperature": 0.0}, {"cache_prompt", "top_k", "min_p"}),
    ],
)
def test_runner_server_profiles_and_metadata(
    tmp_path: Path,
    profile: Any,
    expected_keys: dict[str, Any],
    forbidden_keys: set[str],
) -> None:
    pack = tmp_path / "pack.jsonl"
    out = tmp_path / f"out_{profile}.jsonl"
    _write_pack(pack, n=2)
    state = _MockServerState()

    with _mock_completions_server(state) as base_url:
        summary = run_benchmark(
            pack,
            out,
            RunConfig(
                base_url=base_url,
                server_profile=profile,
                prompt_mode="ids",
                max_tokens=256,
                temperature=0.0,
                seed=99,
                api_key="test-token",
            ),
        )

    assert summary.model == "mock-erallm-model"
    assert summary.server_profile == profile
    assert summary.max_tokens == 256
    assert summary.completed_items == 2
    assert summary.new_items == 2
    assert summary.resumed_items == 0
    assert summary.trunc_cnt == 0
    assert summary.total_completion_tokens == 24
    assert len(state.requests) == 2

    req0 = state.requests[0]
    assert req0["prompt"] == [100, 200, 300]
    assert req0["max_tokens"] == 256
    assert req0["seed"] == 99
    assert req0["stream"] is False
    for k, v in expected_keys.items():
        assert req0[k] == v
    for k in forbidden_keys:
        assert k not in req0
    assert state.headers[0].get("authorization") == "Bearer test-token"

    # Verify saved JSONL records preserve request_id, timings, and max_tokens
    saved = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(saved) == 2
    assert saved[0]["request_id"] == "req-1"
    assert saved[0]["max_tokens"] == 256
    assert saved[0]["timings"]["predicted_n"] == 12


def test_runner_resume_idempotency_and_replay_check(tmp_path: Path) -> None:
    pack = tmp_path / "pack.jsonl"
    out = tmp_path / "out.jsonl"
    _write_pack(pack, n=4)
    state = _MockServerState()

    with _mock_completions_server(state) as base_url:
        # Phase 1: run first 2 items
        s1 = run_benchmark(pack, out, RunConfig(base_url=base_url, limit=2, max_tokens=128))
        assert s1.new_items == 2 and s1.resumed_items == 0
        assert len(state.requests) == 2

        # Phase 2: resume remaining 2 items
        s2 = run_benchmark(pack, out, RunConfig(base_url=base_url, max_tokens=128))
        assert s2.new_items == 2 and s2.resumed_items == 2 and s2.completed_items == 4
        assert len(state.requests) == 4

        # Phase 3: idempotent re-run sends zero HTTP requests
        s3 = run_benchmark(pack, out, RunConfig(base_url=base_url, max_tokens=128))
        assert s3.new_items == 0 and s3.resumed_items == 4
        assert len(state.requests) == 4

        # Phase 4: --replay-check 2 passes on deterministic server
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli_main(
                [
                    "run",
                    "--pack",
                    str(pack),
                    "--output",
                    str(out),
                    "--base-url",
                    base_url,
                    "--max-tokens",
                    "128",
                    "--replay-check",
                    "2",
                    "--json",
                ]
            )
        assert rc == 0
        data = json.loads(stdout.getvalue())
        assert data["status"] == "ok"
        assert data["replay_check"]["checked"] == 2
        assert data["replay_check"]["passed"] is True
        assert data["replay_check"]["mismatches"] == []
        assert len(state.requests) == 6

        # Phase 5: non-deterministic server fails --replay-check cleanly with exit code 1
        state.nondeterministic_on_replay = True
        stdout_fail = io.StringIO()
        with redirect_stdout(stdout_fail):
            rc_fail = cli_main(
                [
                    "run",
                    "--pack",
                    str(pack),
                    "--output",
                    str(out),
                    "--base-url",
                    base_url,
                    "--max-tokens",
                    "128",
                    "--replay-check",
                    "2",
                    "--json",
                ]
            )
        assert rc_fail == 1
        fail_data = json.loads(stdout_fail.getvalue())
        assert fail_data["status"] == "replay_mismatch"
        assert fail_data["replay_check"]["passed"] is False
        assert len(fail_data["replay_check"]["mismatches"]) == 2
        assert fail_data["replay_check"]["mismatches"][0]["field"] == "text"


def test_runner_strict_prompt_ids_validation_and_fail_closed(tmp_path: Path) -> None:
    pack = tmp_path / "pack.jsonl"
    _write_pack(pack, n=2)

    # 1. Server rejects token-ID prompt with HTTP 400 -> must fail closed (no silent text downgrade)
    state_400 = _MockServerState()
    state_400.reject_ids_http_400 = True
    with _mock_completions_server(state_400) as base_url:
        with pytest.raises(RuntimeError, match="failing closed"):
            run_benchmark(
                pack,
                tmp_path / "out_400.jsonl",
                RunConfig(base_url=base_url, server_profile="tabbyapi", prompt_mode="ids"),
            )
        assert len(state_400.requests) == 1
        assert isinstance(state_400.requests[0]["prompt"], list)

        # Explicit --prompt-mode rendered succeeds
        s_txt = run_benchmark(
            pack,
            tmp_path / "out_rendered.jsonl",
            RunConfig(base_url=base_url, server_profile="tabbyapi", prompt_mode="rendered"),
        )
        assert s_txt.prompt_mode == "rendered"
        assert s_txt.completed_items == 2

    # 2. Server reports mismatched prompt_tokens -> must fail parity check
    state_mismatch = _MockServerState()
    state_mismatch.corrupt_prompt_tokens = True
    with (
        _mock_completions_server(state_mismatch) as base_url,
        pytest.raises(RuntimeError, match="prompt_tokens parity mismatch"),
    ):
        run_benchmark(pack, tmp_path / "out_mm.jsonl", RunConfig(base_url=base_url))

    # 3. Pack missing prompt_ids fails upfront before making any HTTP call
    pack_no_ids = tmp_path / "no_ids.jsonl"
    pack_no_ids.write_text(
        json.dumps({"id": "g1", "rendered": "Q1?", "gold": "1"}) + "\n",
        encoding="utf-8",
    )
    state_idle = _MockServerState()
    with _mock_completions_server(state_idle) as base_url:
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli_main(
                [
                    "run",
                    "--pack",
                    str(pack_no_ids),
                    "--output",
                    str(tmp_path / "out_none.jsonl"),
                    "--base-url",
                    base_url,
                    "--prompt-mode",
                    "ids",
                ]
            )
        assert rc == 1
        assert "missing required 'prompt_ids'" in err.getvalue()
        assert len(state_idle.requests) == 0


def test_runner_truncation_custom_max_tokens_and_na_when_length_absent(tmp_path: Path) -> None:
    pack = tmp_path / "pack.jsonl"
    _write_pack(pack, n=2)

    # Case A: Server omits completion_tokens and finish_reason -> trunc_cnt is None / N/A
    state_na = _MockServerState()
    state_na.omit_usage_and_finish_reason = True
    with _mock_completions_server(state_na) as base_url:
        txt_out = io.StringIO()
        with redirect_stdout(txt_out):
            rc = cli_main(
                [
                    "run",
                    "--pack",
                    str(pack),
                    "--output",
                    str(tmp_path / "out_na.jsonl"),
                    "--base-url",
                    base_url,
                    "--max-tokens",
                    "64",
                ]
            )
        assert rc == 0
        assert "trunc=N/A" in txt_out.getvalue()

    # Case B: Server hits custom max_tokens=64 -> trunc_cnt == 2
    state_trunc = _MockServerState()
    state_trunc.force_length_truncation = True
    with _mock_completions_server(state_trunc) as base_url:
        s_tr = run_benchmark(
            pack,
            tmp_path / "out_trunc.jsonl",
            RunConfig(base_url=base_url, max_tokens=64),
        )
        assert s_tr.trunc_cnt == 2
        assert s_tr.total_completion_tokens == 128

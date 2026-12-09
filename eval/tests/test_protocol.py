"""0-GPU unit tests for `erallm-eval`."""

from __future__ import annotations

import numpy as np
import pytest

from erallm_eval import Evidence, Protocol, Subject, paired_bootstrap_ratio
from erallm_eval.cli import main as cli_main


def test_paired_bootstrap_ratio_detects_improvement() -> None:
    ref = np.array([0.050, 0.052, 0.049, 0.051, 0.053, 0.048], dtype=np.float64)
    cand = ref * 0.95
    delta, lo, hi = paired_bootstrap_ratio(cand, ref, n_boot=500, seed=42)
    assert delta == pytest.approx(-5.0)
    assert lo < 0.0 and hi < 0.0

    subj = Subject(id="erallm-4b", runtime="erallm", is_baseline=False)
    proto = Protocol(id="public-kld-530k", sealed=False, metric="kld")
    ev = Evidence(
        protocol_id=proto.id, subject_id=subj.id, point_estimate=delta, ci_lo=lo, ci_hi=hi
    )
    assert ev.point_estimate < 0.0


def test_cli_version() -> None:
    assert cli_main(["--version"]) == 0

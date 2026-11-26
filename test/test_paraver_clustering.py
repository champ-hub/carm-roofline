"""Regression tests for display-only Paraver point clustering."""

import numpy as np
import pandas as pd
import pytest

from carm_roofline.gui.paraver_clustering import cluster_paraver_trace
from carm_roofline.paraver.loading import ParaverWindowMode


pytestmark = pytest.mark.unit


def _trace() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "thread_id": ["1", "2", "3", "4"],
            "time_s": [0.0, 1.0, 2.0, 3.0],
            "duration_s": [1.0, 2.0, 1.0, 1.0],
            "state_code": [1.0, 1.0, 2.0, 1.0],
            "flops": [100.0, 220.0, 100.0, 0.0],
            "bytes": [100.0, 200.0, 100.0, 100.0],
            "ai": [1.0, 1.1, 1.0, 0.0],
            "perf": [100.0, 110.0, 100.0, 0.0],
            "load_share": [0.25, 0.75, 0.5, 0.0],
            "isa_scalar_pct": [100.0, 0.0, 100.0, 0.0],
            "isa_sse_pct": [0.0, 100.0, 0.0, 0.0],
            "isa_avx2_pct": [0.0, 0.0, 0.0, 0.0],
            "isa_avx512_pct": [0.0, 0.0, 0.0, 0.0],
            "legend_label": ["one", "one", "two", "one"],
            "legend_color": ["red", "red", "blue", "red"],
            "_tooltip": ["old"] * 4,
        }
    )


def test_code_mode_aggregates_and_keeps_other_states_and_zero_points() -> None:
    trace = _trace()
    original = trace.copy(deep=True)
    result = cluster_paraver_trace(trace, ParaverWindowMode.CODE, 0.1)
    assert len(result) == 3
    row = result.iloc[0]
    assert row["flops"] == 320
    assert row["bytes"] == 300
    assert row["duration_s"] == 3
    assert row["ai"] == pytest.approx(320 / 300)
    assert row["perf"] == pytest.approx(320 / 3)
    assert row["isa_scalar_pct"] == pytest.approx(100 * 100 / 320)
    assert row["isa_sse_pct"] == pytest.approx(220 * 100 / 320)
    assert np.isnan(row["load_share"])
    assert np.isnan(row["time_s"])
    assert row["thread_id"] == "2 bursts (multiple threads)"
    assert row["legend_label"] == "one"
    assert result.iloc[1]["state_code"] == 2
    assert result.iloc[2]["ai"] == 0
    assert "_tooltip" not in result
    pd.testing.assert_frame_equal(trace, original)


def test_gradient_combines_states_and_uses_duration_weighted_value() -> None:
    result = cluster_paraver_trace(_trace(), ParaverWindowMode.GRADIENT, 0.1)
    assert len(result) == 2
    assert result.iloc[0]["state_code"] == pytest.approx(1.25)
    assert result.iloc[0]["thread_id"] == "3 bursts (multiple threads)"
    assert pd.isna(result.iloc[0]["legend_label"])


def test_raw_memory_counts_produce_exact_load_share() -> None:
    trace = _trace().iloc[:2].copy()
    trace["mem-loads"] = [1, 9]
    trace["mem-stores"] = [3, 3]
    row = cluster_paraver_trace(trace, ParaverWindowMode.CODE, 0.1).iloc[0]
    assert row["mem-loads"] == 10
    assert row["mem-stores"] == 6
    assert row["load_share"] == pytest.approx(10 / 16)


def test_disabled_distant_and_nonfinite_points_remain_unmodified() -> None:
    trace = _trace().iloc[:2].copy()
    pd.testing.assert_frame_equal(cluster_paraver_trace(trace, ParaverWindowMode.CODE, 0), trace)
    pd.testing.assert_frame_equal(cluster_paraver_trace(trace, ParaverWindowMode.CODE, 0.01), trace)
    trace.loc[1, "ai"] = np.inf
    pd.testing.assert_frame_equal(cluster_paraver_trace(trace, ParaverWindowMode.CODE, 1), trace)


def test_missing_codes_match_but_do_not_mix_with_present_code() -> None:
    trace = _trace().iloc[:3].copy()
    trace["state_code"] = [np.nan, np.nan, 2.0]
    result = cluster_paraver_trace(trace, ParaverWindowMode.CODE, 0.1)
    assert len(result) == 2
    assert pd.isna(result.iloc[0]["state_code"])
    assert result.iloc[1]["state_code"] == 2

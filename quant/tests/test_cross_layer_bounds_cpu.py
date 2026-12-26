"""0-GPU unit tests for `auto_homologous_u_bounds` across 3.3 / 4.2 / 5.1 bpw tiers."""

from __future__ import annotations

import pytest

from erallm_quant import config, mckp


def test_auto_homologous_u_bounds_tracks_u_ref_floor_and_downward_cap() -> None:
    pairs_17, _, _ = mckp.pair_grid_def(config.GRID_17PAIR_GU2TO5_DN2TO6)
    pairs_9, _, _ = mckp.pair_grid_def(config.GRID_9PAIR_GU4TO6_DN4TO6)

    # 3.3bpw on 17-pair (u_ref=2384, n_exp=256): k_floor=3 -> u_floor=2304, [2352, 2512].
    u_fl33, u_lo33, u_hi33 = mckp.auto_homologous_u_bounds(256, pairs_17, 2384, step=32)
    assert (u_fl33, u_lo33, u_hi33) == (2304, 2352, 2512)

    # 4.2bpw on 17-pair (u_ref=3136, n_exp=256): k_floor must rise to 4 (u_floor=3072), NOT 3 (2304).
    u_fl42, u_lo42, u_hi42 = mckp.auto_homologous_u_bounds(256, pairs_17, 3136, step=32)
    assert u_fl42 == 3072
    assert u_lo42 >= 3072
    assert (u_hi42 - u_lo42) % 32 == 0 and u_hi42 > 3136

    # 5.1bpw on 9-pair (u_ref=3584, n_exp=256): spare=512, default max_down_frac=0.015 caps
    # early-layer drop to 32 units (u_min=3552) while preserving full upward headroom (u_hi51=4352).
    u_fl51, u_lo51, u_hi51 = mckp.auto_homologous_u_bounds(256, pairs_9, 3584, step=32)
    assert u_fl51 == 3072
    assert u_lo51 == 3552
    assert u_hi51 == 4352

    # Disabling max_down_frac restores uncapped headroom_frac=0.5 behavior with same u_hi51.
    _, u_lo51_uncapped, u_hi51_uncapped = mckp.auto_homologous_u_bounds(
        256, pairs_9, 3584, step=32, max_down_frac=None
    )
    assert u_lo51_uncapped == 3328
    assert u_hi51_uncapped == 4352

    # Invalid max_down_frac fails closed.
    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_down_frac"):
            mckp.auto_homologous_u_bounds(256, pairs_9, 3584, step=32, max_down_frac=bad)

import polars as pl
import pytest

from qr_pipe.funding import funding_from_d, load_funding

L1, L2 = 0.003, 0.04


def values(d):
    return (
        pl.DataFrame({"d": d})
        .select(funding_from_d(pl.col("d"), L1, L2).alias("f"))["f"]
        .to_list()
    )


def test_inside_band_is_zero():
    assert values([0.0, 0.002, -0.002, L1, -L1]) == [0.0] * 5


def test_above_band_passes_excess():
    assert values([0.005, -0.005, 0.0035]) == pytest.approx(
        [0.005 - L1, -0.005 + L1, 0.0035 - L1]
    )


def test_clipped_at_l2():
    assert values([0.5, -0.5]) == pytest.approx([L2, -L2])


def test_load_funding_parses_file():
    df = load_funding("config/funding/CNYRUBF.json")
    assert df.height > 700
    row = df.filter(pl.col("date") == pl.lit("2025-10-21").str.to_date()).row(0)
    assert df.schema["clearing"].time_zone == "Europe/Moscow"
    named = df.filter(pl.col("date") == pl.lit("2025-10-21").str.to_date()).to_dicts()[0]
    assert named["trading_day"] and named["status"] == "final"
    assert named["swaprate"] == pytest.approx(0.00641)
    assert named["excluded"] == [
        ["2025-10-21T14:00:00+03:00", "2025-10-21T14:05:00+03:00"]
    ]
    assert row is not None

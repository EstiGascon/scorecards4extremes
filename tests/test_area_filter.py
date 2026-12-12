"""filter.area may select a sub-box of the extraction area at scoring time."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import filter as flt  # noqa: E402


def cfg(extracted, area):
    return {"extract_points": {"area": extracted}, "filter": {"area": area}}


def test_area_filter_needed():
    assert flt.area_filter_needed(cfg("nh_extratropics", "europe")) == "europe"
    assert flt.area_filter_needed(cfg(None, "europe")) == "europe"
    assert flt.area_filter_needed(cfg("europe", "europe")) is None
    assert flt.area_filter_needed(cfg("europe", "nh_extratropics")) is None   # wider: cannot widen
    assert flt.area_filter_needed(cfg("nh_extratropics", None)) is None


def test_europe_subset_of_nh_extratropics_rows():
    df = pd.DataFrame({"lat": [50.0, 50.0, 30.0, 10.0], "lon": [10.0, -100.0, 20.0, 10.0]})
    out = flt.apply_area_filter(df, "europe")
    assert list(out.index) == [0, 2]

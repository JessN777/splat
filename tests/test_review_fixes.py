"""Regression tests for the three bugs found on real lab data."""
import json
import zipfile

import numpy as np
import pytest

from labsplat.config import PlaceCfg
from labsplat.depth_scale import pick_offset
from labsplat.recording import parse_depth_units, resolve_recording, resolve_recordings
from tests import synth


# 1. depth_units ---------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    ("millimeters, uint16, 0 = no reading", 0.001),   # what the real intrinsics.json files say
    ("Millimetres", 0.001), ("mm", 0.001), ("mm, uint16", 0.001),
    ("meters", 1.0), ("m", 1.0), ("centimeters", 0.01), ("cm", 0.01),
    (0.001, 0.001), (1000, 0.001), ("0.001", 0.001), (None, 0.001),
])
def test_depth_units_from_file(value, expected):
    assert parse_depth_units(value) == pytest.approx(expected)


@pytest.mark.parametrize("override", ["mm", "millimeters", "0.001", 0.001])
def test_depth_units_override_accepts_words(override):
    assert parse_depth_units("garbage units", override) == pytest.approx(0.001)


def test_depth_units_rejects_unknown():
    with pytest.raises(ValueError):
        parse_depth_units("furlongs")
    with pytest.raises(ValueError):
        parse_depth_units("microns")  # 'm' only matches the exact word "m"


def test_real_style_intrinsics_load(tmp_path):
    synth.write_recording(tmp_path / "walkthrough_20261121_121958", [synth.depth_image(np.zeros((0, 2)), np.zeros(0))])
    meta_p = tmp_path / "walkthrough_20261121_121958" / "intrinsics.json"
    meta = json.loads(meta_p.read_text())
    meta["depth_units"] = "millimeters, uint16, 0 = no reading"
    meta_p.write_text(json.dumps(meta))
    rec = resolve_recording(tmp_path / "walkthrough_20261121_121958", tmp_path / "ws")
    assert rec.depth_scale == pytest.approx(0.001)


# 2. multi-recording zips ---------------------------------------------------------

def _zip_of(tmp_path, names, zname="Nov21.zip"):
    src = tmp_path / "src"
    for n in names:
        synth.write_recording(src / "day" / n, [np.zeros((synth.H, synth.W), np.uint16)])
    z = tmp_path / zname
    with zipfile.ZipFile(z, "w") as zf:
        for f in src.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(src))
    return z


def test_zip_with_many_recordings(tmp_path):
    names = [f"walkthrough_20261121_12{i:04d}" for i in range(20)]
    z = _zip_of(tmp_path, names)
    ws = tmp_path / "ws"
    recs = resolve_recordings(z, ws)
    assert [r.name for r in recs] == sorted(names)
    one = resolve_recording(f"{z}::walkthrough_20261121_120007", ws)
    assert one.name == "walkthrough_20261121_120007"
    assert resolve_recording(f"{z}::120007", ws).name == "walkthrough_20261121_120007"   # unambiguous suffix
    with pytest.raises(ValueError, match="holds 20 recordings"):
        resolve_recording(z, ws)                            # base must pick one
    with pytest.raises(FileNotFoundError, match="available"):
        resolve_recording(f"{z}::nope", ws)
    # after extraction a bare name resolves from the workspace
    assert resolve_recording("walkthrough_20261121_120003", ws).name == "walkthrough_20261121_120003"
    # extracted once, zip untouched
    assert (ws / "Nov21" / ".extracted").exists()


def test_single_recording_zip_still_works(tmp_path):
    z = _zip_of(tmp_path, ["walkthrough_20261119_090000"], "one.zip")
    assert resolve_recording(z, tmp_path / "ws").name == "walkthrough_20261119_090000"


# 3. offset choice ----------------------------------------------------------------

def test_offset_keeps_zero_when_differences_are_noise():
    # real clip 121958: every offset 0.0068-0.0069; old code picked 3
    per = {0: (1.01, 0.00690, 5000), 1: (1.01, 0.00689, 5000), 2: (1.01, 0.00688, 5000),
           3: (1.01, 0.00680, 5000), 4: (1.01, 0.00685, 5000), 5: (1.01, 0.00687, 5000), 6: (1.01, 0.00690, 5000)}
    assert pick_offset(per, margin=0.10) == 0


def test_offset_switches_when_clearly_better():
    per = {0: (1.2, 0.080, 5000), 1: (1.1, 0.050, 5000), 4: (1.0, 0.004, 5000)}
    assert pick_offset(per, margin=0.10) == 4
    # 0 unusable (too few obs) -> best usable offset
    per = {0: (1.0, 0.001, 10), 2: (1.0, 0.0069, 5000), 3: (1.0, 0.0068, 5000)}
    assert pick_offset(per, margin=0.10) == 3


def test_place_offset_margin():
    """PnP-inlier offset choice also keeps 0 unless clearly better."""
    from labsplat.depth_place import pick_offset_by_inliers
    assert pick_offset_by_inliers({0: 3500, 1: 3400, 2: 3600, 3: 3550}, 0.10) == 0   # 2.9 % better: noise
    assert pick_offset_by_inliers({0: 0, 1: 0, 2: 3559, 3: 0}, 0.10) == 2            # clearly better
    assert pick_offset_by_inliers({0: 1000, 4: 1200}, 0.10) == 4

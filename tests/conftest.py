import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    from labsplat.geometry import qvec_to_rotmat
    return qvec_to_rotmat(q)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)

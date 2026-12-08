"""Stage 4 through the real database path: clips run DB -> place -> validation against a stage-3 clip."""
import json

import numpy as np

from labsplat.colmap_io import Database, read_model, write_binary
from labsplat.config import load_config
from labsplat.geometry import Sim3
from labsplat.plyio import read_points_ply
from labsplat.stages.clips import cl_name, kf_name, run_clips
from labsplat.stages.common import latest_registry
from labsplat.stages.place import run_place
from tests import synth
from tests.conftest import random_rotation
from tests.test_base_stage import make_fake_colmap
from tests.test_clips_stage import _frames, make_world


def test_place_stage_with_validation(tmp_path, rng, monkeypatch):
    pts, base_model, base_poses, bobs, clip_poses, cobs, clip_rec, ws, dp = make_world(tmp_path, rng, clip_offset=1)
    A = clip_rec.name
    # pan-only clip P
    C = np.array([0.6, 0.2, -0.4])
    p_poses = [synth.pose_from_center(synth.look_rotation(-0.6 + 0.05 * i), C) for i in range(20)]
    pobs, pdep = _frames(pts, p_poses, rng)
    p_rec = tmp_path / "walkthrough_20260103_080000"
    synth.write_recording(p_rec, pdep, depth_offset=2)
    P = p_rec.name
    # fake mapper registers only clip A (P cannot initialise)
    kf_idx = list(range(0, 120, 12))
    entries = [(kf_name(i), base_poses[i], bobs[i]) for i in kf_idx]
    entries += [(cl_name(A, i), clip_poses[i], cobs[i]) for i in range(30)]
    entries.sort(key=lambda e: e[0])
    mapped = synth.build_model(pts, [e[1] for e in entries], [e[2] for e in entries], [e[0] for e in entries])
    mapped.apply_sim3(Sim3(0.4, random_rotation(rng), rng.normal(size=3)))
    # the fake extractor assigns DB ids over ALL images (incl. P), so remap ids by name order
    names_all = sorted([kf_name(i) for i in kf_idx] + [cl_name(A, i) for i in range(30)] + [cl_name(P, i) for i in range(20)])
    id_of = {n: k + 1 for k, n in enumerate(names_all)}
    from labsplat.colmap_io import Model
    remapped = Model(cameras=mapped.cameras)
    old2new = {}
    for im in mapped.images.values():
        nid = id_of[im.name]
        old2new[im.id] = nid
        im.id = nid
        remapped.images[nid] = im
    for p in mapped.points3D.values():
        p.image_ids = np.array([old2new[int(i)] for i in p.image_ids], np.int64)
        remapped.points3D[p.id] = p
    write_binary(remapped, tmp_path / "fake_mapped" / "0")
    monkeypatch.setenv("FAKE_MAPPER_MODEL", str(tmp_path / "fake_mapped"))
    vocab = tmp_path / "vocab.bin"
    vocab.write_text("x")
    fake = make_fake_colmap(tmp_path)
    cfg = load_config(None, [f"workspace={ws}", f"colmap.bin={fake}", f"colmap.vocab_tree={vocab}"])
    crun = cfg.runs_dir / "clips_20260105_000000"
    run_clips(cfg, [str(clip_rec), str(p_rec)], crun)
    reg = latest_registry(cfg)
    assert reg[A]["status"] == "aligned" and reg[P]["status"] == "failed"

    # fill keypoints + verified matches (what COLMAP's matchers would have produced)
    obs = {kf_name(i): bobs[i] for i in kf_idx}
    obs.update({cl_name(A, i): cobs[i] for i in range(30)})
    obs.update({cl_name(P, i): pobs[i] for i in range(20)})
    db = Database(crun / "database.db", write=True)
    ids = {n: i for n, (i, _) in db.images().items()}
    for n, (pidx, xy) in obs.items():
        db.add_keypoints(ids[n], np.hstack([xy, np.zeros((len(xy), 4))]))
    names = sorted(obs)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ca, ia, ib = np.intersect1d(obs[names[a]][0], obs[names[b]][0], return_indices=True)
            if len(ca) >= 20:
                db.add_two_view_geometry(ids[names[a]], ids[names[b]], np.stack([ia, ib], 1))
    db.commit()
    db.close()

    prun = cfg.runs_dir / "place_20260105_010000"
    run_place(cfg, str(crun), [P], prun, validate_against=A, render=False)
    offs = json.loads((prun / "offsets.json").read_text())
    assert offs[P] == 2 and offs[A] == 1
    rep = json.loads((prun / "place_report.json").read_text())
    assert rep["clips"][P]["status"] == "aligned", rep["clips"][P]
    val = json.loads((prun / "validation.json").read_text())
    assert val["n"] == 30 and val["centre_cm_median"] < 2.0 and val["rot_deg_median"] < 0.5, val
    m = read_model(prun / "clips" / P / "sparse")
    for im in m.images.values():
        R, t = p_poses[int(im.name[:6])]
        assert np.linalg.norm(im.center - (-R.T @ t)) < 0.03
    # dataset in splat frame with depth seeds; registry updated; validation clip untouched
    ns = prun / "clips" / P / "ns_data"
    seeds, _ = read_points_ply(ns / "seed_points.ply")
    assert len(seeds) > 10  # sparse synthetic depth; real depth is dense
    reg = latest_registry(cfg)
    assert reg[P]["status"] == "aligned" and reg[P]["dataset"] == str(ns)
    assert reg[A]["run_dir"] == str(crun)

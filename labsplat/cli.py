"""labsplat CLI: ``labsplat base|clips|place|train|qc|upload|status|wait``.

Every stage creates a fresh run dir under ``<workspace>/runs`` (or resumes one with
``--resume``), and by default re-launches itself detached (``setsid nohup``) so an SSH drop
does not kill it. Use ``--foreground`` to run inline. Progress: ``labsplat status <run>``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .runtime import (detach, new_run_dir, python_argv, resolve_run, set_own_oom_score, wait_for_argv)

SIDE_JOBS = {"qc"}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="labsplat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", help="YAML config (see config.example.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    sub = p.add_subparsers(dest="cmd", required=True)

    def stage(name, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--foreground", action="store_true", help="run inline instead of detaching")
        sp.add_argument("--resume", metavar="RUN_DIR", help="continue an existing run dir (skips finished steps)")
        return sp

    b = stage("base", "stage 1+2: base walkthrough -> metric map -> nerfstudio dataset")
    b.add_argument("recording", nargs="?", help="walkthrough folder, .zip with one recording, or archive.zip::<name> (default: config base_recording)")

    c = stage("clips", "stage 3: align clips with camera motion to the base (SfM, base frames fixed)")
    c.add_argument("clips", nargs="+", help="clip folders, .zip files (every recording inside), or archive.zip::<name>")

    pl = stage("place", "stage 4: depth-based placement of low-parallax clips")
    pl.add_argument("clips", nargs="+", help="clip names (as in the clips run)")
    pl.add_argument("--db-run", default="latest", help="clips run whose database holds the matches")
    pl.add_argument("--validate-against", help="also place this stage-3 clip and compare poses")
    pl.add_argument("--offset", action="append", default=[], metavar="CLIP=K", help="force a depth frame offset")
    pl.add_argument("--no-render", action="store_true", help="skip the base-splat render check")

    t = stage("train", "ns-train splatfacto + ns-export (claims a GPU)")
    t.add_argument("kind", choices=["base", "clip"])
    t.add_argument("targets", nargs="*", default=["latest"],
                   help="base: base run (default latest); clip: clip names (registry) or ns_data dirs")
    t.add_argument("--gpu", type=int, help="only use this GPU index")

    q = stage("qc", "stage 5: metrics + contact sheets + delivery folder (or: qc place <run>)")
    q.add_argument("train_runs", nargs="+", help="train run dirs/names, or `place <place_run>`")
    q.add_argument("--no-base-eval", action="store_true")

    u = stage("upload", "rclone the delivery folder to Drive and verify with rclone check")
    u.add_argument("qc_run", nargs="?", default="latest")
    u.add_argument("--remote", help="rclone destination (default: upload.remote)")

    s = sub.add_parser("status", help="show the STATUS log of a run")
    s.add_argument("run", nargs="?", help="run dir or name (default: newest run)")
    s.add_argument("-n", type=int, default=20)

    w = sub.add_parser("wait", help="block until no process with this exact argv prefix is running")
    w.add_argument("argv", nargs="+", help="e.g. colmap mapper")
    w.add_argument("--poll", type=float, default=30.0)
    return p


def _strip(argv: list[str], flag: str, has_value: bool) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = has_value
            continue
        if has_value and a.startswith(flag + "="):
            continue
        out.append(a)
    return out


def _launch(args, raw_argv: list[str], run_dir: Path) -> int:
    """Detach a child that runs this same command inline on ``run_dir``."""
    argv = _strip(_strip(raw_argv, "--resume", True), "--foreground", False)
    # stage-specific positional/flags are kept; the child gets --resume <run_dir> --foreground
    i = argv.index(args.cmd)
    child = python_argv() + argv[:i + 1] + ["--resume", str(run_dir), "--foreground"] + argv[i + 1:]
    pid = detach(child, run_dir, side_job=args.cmd in SIDE_JOBS)
    print(f"{args.cmd}: detached pid {pid}\n  run dir: {run_dir}\n  follow:  labsplat status {run_dir}")
    return 0


def _run_dir(cfg, args, kind: str) -> Path:
    if args.resume:
        p = Path(args.resume).expanduser()
        if not p.is_absolute() and not p.exists():
            p = cfg.runs_dir / args.resume
        p.mkdir(parents=True, exist_ok=True)
        return p.resolve()
    return new_run_dir(cfg.runs_dir, kind)


def _train_targets(cfg, args) -> list[tuple[Path, str]]:
    from .stages.common import latest_registry
    out = []
    if args.kind == "base":
        for t in args.targets:
            p = Path(t)
            if p.exists() and (p / "transforms.json").exists():
                out.append((p, "train_base"))
            else:
                out.append((resolve_run(cfg.runs_dir, "base", t, "finished") / "ns_data", "train_base"))
        return out
    reg = latest_registry(cfg)
    for t in args.targets:
        p = Path(t)
        if p.exists() and (p / "transforms.json").exists():
            meta = json.loads((p / "labsplat_meta.json").read_text())
            out.append((p, f"train_clip_{meta.get('clip', p.parent.name)}"))
        elif t in reg and reg[t].get("dataset"):
            out.append((Path(reg[t]["dataset"]), f"train_clip_{t}"))
        else:
            raise SystemExit(f"train clip: {t!r} is neither an ns_data dir nor a registered clip with a dataset")
    return out


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(raw)
    cfg = load_config(args.config, args.set)

    if args.cmd == "status":
        if args.run:
            p = Path(args.run)
            p = p if p.exists() else cfg.runs_dir / args.run
        else:
            runs = sorted(cfg.runs_dir.glob("*_*"), key=lambda q: (q / "STATUS").stat().st_mtime
                          if (q / "STATUS").exists() else 0)
            if not runs:
                print("no runs yet")
                return 1
            p = runs[-1]
        lines = (p / "STATUS").read_text().splitlines() if (p / "STATUS").exists() else []
        print(f"# {p}")
        print("\n".join(lines[-args.n:]))
        pid_file = p / "PID"
        if pid_file.exists():
            from .runtime import pid_alive
            pid = int(pid_file.read_text())
            print(f"# pid {pid} {'running' if pid_alive(pid) else 'exited'}")
        return 0
    if args.cmd == "wait":
        wait_for_argv(args.argv, poll_s=args.poll)
        return 0

    if args.cmd == "train" and not args.foreground and not args.resume:
        for ds, kind in _train_targets(cfg, args):
            rd = new_run_dir(cfg.runs_dir, kind)
            sub = [a for a in raw]
            i = sub.index("train")
            # rebuild a single-target child command line
            head = sub[:i]
            child = python_argv() + head + ["train", args.kind, str(ds), "--resume", str(rd), "--foreground"]
            if args.gpu is not None:
                child += ["--gpu", str(args.gpu)]
            pid = detach(child, rd)
            print(f"train {kind}: detached pid {pid}  run dir: {rd}")
        return 0

    kinds = {"base": "base", "clips": "clips", "place": "place", "qc": "qc", "upload": "upload"}
    if args.cmd == "train":
        targets = _train_targets(cfg, args)
        if len(targets) != 1 and args.resume:
            raise SystemExit("--resume takes exactly one training target")
        run_dir = _run_dir(cfg, args, targets[0][1])
    else:
        run_dir = _run_dir(cfg, args, kinds[args.cmd])

    if not args.foreground:
        return _launch(args, raw, run_dir)

    if args.cmd in SIDE_JOBS:
        set_own_oom_score(cfg.qc.side_job_oom_score)

    if args.cmd == "base":
        from .stages.base import run_base
        run_base(cfg, args.recording or cfg.base_recording, run_dir)
    elif args.cmd == "clips":
        from .stages.clips import run_clips
        run_clips(cfg, args.clips, run_dir)
    elif args.cmd == "place":
        from .stages.place import run_place
        offs = {}
        for o in args.offset:
            k, v = o.split("=", 1)
            offs[k] = int(v)
        run_place(cfg, args.db_run, args.clips, run_dir, args.validate_against, offs, render=not args.no_render)
    elif args.cmd == "train":
        from .stages.train import run_train
        for ds, _ in targets:
            run_train(cfg, ds, run_dir, args.gpu)
    elif args.cmd == "qc":
        from .stages import qc
        if args.train_runs[0] == "place":
            if len(args.train_runs) != 2:
                raise SystemExit("usage: labsplat qc place <place_run>")
            qc.run_qc_place(cfg, resolve_run(cfg.runs_dir, "place", args.train_runs[1]), run_dir)
        else:
            qc.run_qc(cfg, args.train_runs, run_dir, base_eval=not args.no_base_eval)
    elif args.cmd == "upload":
        from .stages.upload import run_upload
        run_upload(cfg, args.qc_run, run_dir, args.remote)
    print(f"done: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

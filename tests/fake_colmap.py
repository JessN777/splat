#!/usr/bin/env python3
"""A stand-in `colmap` for pipeline tests. Logs argv; mappers copy pre-made models.

Env:
  FAKE_COLMAP_LOG      file to append argv lines to
  FAKE_GLOBAL_MODELS   dir with model subdirs copied by global_mapper to output_path/
  FAKE_MAPPER_MODEL    model dir copied by `mapper` to output_path
"""
import os
import shutil
import sys

HELP = {
    None: "COLMAP 3.8 -- Structure-from-Motion and Multi-View Stereo\n(Commit fake without CUDA)\n",
    "feature_extractor": "--database_path --image_path --image_list_path --ImageReader.camera_model "
                         "--ImageReader.single_camera --ImageReader.camera_params --SiftExtraction.max_num_features "
                         "--SiftExtraction.use_gpu --SiftExtraction.num_threads",
    "sequential_matcher": "--database_path --SequentialMatching.overlap --SequentialMatching.quadratic_overlap "
                          "--SequentialMatching.loop_detection --SequentialMatching.vocab_tree_path "
                          "--SiftMatching.use_gpu --SiftMatching.num_threads",
    "vocab_tree_matcher": "--database_path --VocabTreeMatching.vocab_tree_path --VocabTreeMatching.num_images "
                          "--SiftMatching.use_gpu",
    "global_mapper": "--database_path --image_path --output_path --GlobalMapper.ba_refine_focal_length "
                     "--GlobalMapper.ba_refine_principal_point --GlobalMapper.ba_refine_extra_params",
    "point_triangulator": "--database_path --image_path --input_path --output_path --refine_intrinsics "
                          "--Mapper.ba_refine_focal_length --Mapper.ba_refine_principal_point "
                          "--Mapper.ba_refine_extra_params",
    "mapper": "--database_path --image_path --input_path --output_path --Mapper.fix_existing_images "
              "--Mapper.ba_refine_focal_length --Mapper.ba_refine_principal_point --Mapper.ba_refine_extra_params "
              "--Mapper.num_threads",
}


def arg(name):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else None


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(HELP[None])
        return
    cmd = argv[0]
    if "-h" in argv:
        print(HELP.get(cmd, ""))
        return
    log = os.environ.get("FAKE_COLMAP_LOG")
    if log:
        with open(log, "a") as fh:
            fh.write(" ".join(argv) + "\n")
    if cmd == "feature_extractor":
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from labsplat.colmap_io import Database
        db = Database(arg("--database_path"), write=True)
        db.create_tables()
        if not db.images():
            params = [float(x) for x in arg("--ImageReader.camera_params").split(",")]
            cid = db.add_camera(arg("--ImageReader.camera_model"), 320, 240, params)
            for n in sorted(os.listdir(arg("--image_path"))):
                db.add_image(n, cid)
        db.commit()
        db.close()
    elif cmd == "global_mapper":
        src = os.environ["FAKE_GLOBAL_MODELS"]
        out = arg("--output_path")
        for d in sorted(os.listdir(src)):
            shutil.copytree(os.path.join(src, d), os.path.join(out, d), dirs_exist_ok=True)
    elif cmd == "point_triangulator":
        shutil.copytree(arg("--input_path"), arg("--output_path"), dirs_exist_ok=True)
    elif cmd == "mapper":
        shutil.copytree(os.environ["FAKE_MAPPER_MODEL"], arg("--output_path"), dirs_exist_ok=True)


if __name__ == "__main__":
    main()

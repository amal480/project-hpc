"""train.md Step 0: held-out split covering all 20 classes -> ~/tta/splits/.

Rule (fixed in train.md): sort the 20 classes by (number of validation videos containing the class, class name),
fewest first; with one rng = RandomState(0), for each class pick candidates[rng.randint(len(candidates))] from the
videos that contain it and are not picked yet (sorted by name). The other 180 videos are the training set.
Also writes the old split (train_eval.py: RandomState(0).choice(val_vids, 20)) to a file, so old results stay
reproducible without re-deriving it. Run once; refuses to overwrite different existing files.

  .venv/bin/python experiments/source_model/make_split.py
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TTA = HERE
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
DATA = os.path.join(TTA, "data")
OUT = os.path.join(TTA, "splits")


def write(path, names):
    text = "".join(n + "\n" for n in names)
    if os.path.exists(path):
        assert open(path).read() == text, f"{path} exists with different content: not overwriting"
        return
    open(path, "w").write(text)


def main():
    classes = [l.split()[1] for l in open(os.path.join(DATA, "annotations", "Class_Index_Detection.txt")) if l.strip()]
    vids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(DATA, "features", "feat_last", "clean",
                                                                            "video_validation_*.npy")))
    assert len(vids) == 200 and len(classes) == 20
    has = {v: set() for v in vids}
    ann = os.path.join(DATA, "annotations", "validation", "annotation")
    for c in classes:                                   # Ambiguous_val.txt is not read: ignored
        for line in open(os.path.join(ann, f"{c}_val.txt")):
            p = line.split()
            if len(p) >= 3 and p[0] in has:
                has[p[0]].add(c)
    count = {c: sum(c in has[v] for v in vids) for c in classes}
    order = sorted(classes, key=lambda c: (count[c], c))
    rng = np.random.RandomState(0)
    picked, log = [], []
    for c in order:
        cand = [v for v in vids if c in has[v] and v not in picked]
        v = cand[rng.randint(len(cand))]
        picked.append(v)
        log.append({"class": c, "videos_with_class": count[c], "candidates": len(cand), "picked": v})
    held = sorted(picked)
    train = [v for v in vids if v not in set(held)]
    cover = set().union(*(has[v] for v in held))
    assert len(held) == 20 and len(train) == 180 and cover == set(classes)
    assert set().union(*(has[v] for v in train)) == set(classes)

    old = sorted(np.random.RandomState(0).choice(vids, min(20, max(1, len(vids) // 10)), replace=False))
    os.makedirs(OUT, exist_ok=True)
    write(os.path.join(OUT, "heldout20.txt"), held)
    write(os.path.join(OUT, "train180.txt"), train)
    write(os.path.join(OUT, "old_heldout20_randomstate0.txt"), old)
    old_cover = set().union(*(has[v] for v in old))
    rep = {"rule": "classes sorted by (n videos, name); RandomState(0); candidates[rng.randint(len)] per class",
           "picks_in_class_order": log,
           "heldout": {v: sorted(has[v]) for v in held},
           "coverage": {"heldout_classes": len(cover), "train_classes": 20,
                        "heldout_videos_per_class": {c: sum(c in has[v] for v in held) for c in classes}},
           "old_split": {"videos": old, "classes_covered": len(old_cover),
                         "missing": sorted(set(classes) - old_cover)}}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(rep, open(os.path.join(HERE, "results", "split_step0.json"), "w"), indent=1)
    for v in held:
        print(f"{v}  {', '.join(sorted(has[v]))}")
    print(f"held-out covers {len(cover)}/20 classes; train180 covers 20/20; old split covered {len(old_cover)}/20 "
          f"(missing {sorted(set(classes) - old_cover)})")


if __name__ == "__main__":
    main()

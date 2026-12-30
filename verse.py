"""Shared VerSe2019 settings and case-level partitions."""
import json
from pathlib import Path

NUM_CLASSES = 26
TRAIN_PATCH = [112, 160, 128]
INFERENCE_PATCH = [64, 160, 224]
DATA_DIR = "./data/fullres/train"
SPLIT_FILE = "./data/verse-split.json"


def read_ids(split_file):
    """Validate case IDs without reshuffling them."""
    groups = json.loads(Path(split_file).read_text(encoding="utf-8-sig"))
    if not isinstance(groups, dict):
        raise ValueError('Expected a JSON object with train, val and test keys')
    seen = set()
    result = {}
    for name in ("train", "val", "test"):
        ids = groups.get(name)
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Expected a nonempty list for {name}")
        result[name] = []
        for case in ids:
            if not isinstance(case, str) or not case:
                raise ValueError(f"Unknown case in {name}: {case!r}")
            if case in seen:
                raise ValueError(f"Repeated case in split: {case}")
            seen.add(case)
            result[name].append(case)
    return result


def read_split(data_dir, split_file):
    groups = read_ids(split_file)
    paths = {p.stem: p for p in Path(data_dir).glob("*.npz")}
    for name, ids in groups.items():
        for case in ids:
            if case not in paths or not paths[case].with_suffix(".pkl").is_file():
                raise ValueError(f"Missing preprocessed files for {case}")
        groups[name] = [str(paths[case]) for case in ids]
    return groups


def check_predictions(names, split_file):
    expected = set(read_ids(split_file)["test"])
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError("Predictions must match the test cases exactly, once each")


def build_model(*, archived_vertebra=False):
    from model.lgsmambanet import LGSMambaNet

    options = dict(cc_K=4, cc_win_sizes=[8, 8, 4, 4]) if archived_vertebra else {}
    return LGSMambaNet(
        in_chans=1, out_chans=NUM_CLASSES,
        depths=[2, 2, 2, 2], feat_size=[48, 96, 192, 384],
        **options,
    )

"""Checks for the mistakes that made the original scores invalid. No dataset or download needed."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from lungsound.data import load_recordings, patient_folds
from lungsound.evaluate import training_items
from lungsound.features import augment, pool_frames
from lungsound.model import AudioTransformerClassifier, collate


def fake_dataset(folder):
    labels = {}
    for p in range(101, 131):
        labels[str(p)] = "COPD" if p < 116 else "Healthy"
    labels["131"] = "Asthma"
    (folder / "labels.txt").write_text("".join(f"{p}\t{d}\r\n" for p, d in labels.items()))
    for p in labels:
        for i in range(3):
            (folder / f"{p}_{i}b1_Al_sc_Meditron.wav").touch()
    return labels


def test_labels_come_from_the_patient_and_rare_classes_are_dropped(tmp_path):
    labels = fake_dataset(tmp_path)
    recordings = load_recordings(tmp_path)
    assert len(recordings) == 90 and all(r.label == labels[r.patient] for r in recordings)
    assert {r.label for r in recordings} == {"COPD", "Healthy"}


def test_no_patient_is_in_both_training_and_test(tmp_path):
    fake_dataset(tmp_path)
    recordings = load_recordings(tmp_path)
    y = np.array([r.label for r in recordings])
    tested = []
    for train, test in patient_folds(recordings):
        used = {recordings[i].patient for i, _ in training_items(train, y)}  # includes augmented copies
        assert not used & {recordings[i].patient for i in test}
        tested.extend(test)
    assert sorted(tested) == list(range(len(recordings)))


def test_only_smaller_classes_are_augmented():
    y = np.array(["COPD"] * 5 + ["Healthy"] * 2)
    items = training_items(np.arange(7), y)
    assert all(y[i] == "Healthy" for i, variant in items if variant)
    assert len(items) == 7 + 2 * 3


def test_model_uses_time_order_and_ignores_padding():
    torch.manual_seed(0)
    model = AudioTransformerClassifier(3).eval()
    a, b = np.random.default_rng(0).normal(size=(2, 12, 768)).astype(np.float32)
    with torch.no_grad():
        alone = model(*collate([a[:6]]))
        padded = model(*collate([a[:6], b]))[:1]
        reversed_ = model(*collate([a[:6][::-1].copy()]))
    assert torch.allclose(alone, padded, atol=1e-5)
    assert not torch.allclose(alone, reversed_, atol=1e-4)


def test_pooling_and_augmentation():
    assert pool_frames(np.arange(10.0)[:, None], 4)[:, 0].tolist() == [1.5, 5.5, 8.5]
    audio = np.sin(np.arange(16_000) / 20).astype(np.float32)
    first, second = (augment(audio, np.random.default_rng(3)) for _ in range(2))
    assert first.dtype == np.float32 and np.array_equal(first, second)

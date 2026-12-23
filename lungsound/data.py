"""ICBHI 2017 recordings, labels and patient-wise folds."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class Recording:
    path: Path
    patient: str
    label: str


def load_recordings(data_dir, min_patients=5):
    """Read every .wav and its patient's diagnosis from labels.txt (patient id, tab, diagnosis).

    File names start with the patient id: 101_1b1_Al_sc_Meditron.wav.
    Diagnoses with fewer than `min_patients` patients are left out: with 5 folds they can't
    be present in both training and test data without repeating a patient.
    """
    data_dir = Path(data_dir)
    lines = (data_dir / "labels.txt").read_text().splitlines()
    diagnosis = dict(line.split() for line in lines if line.strip())
    recordings = []
    for path in sorted(data_dir.glob("*.wav")):
        patient = path.name.split("_")[0]
        recordings.append(Recording(path, patient, diagnosis[patient]))
    patients = Counter(label for _, label in {(r.patient, r.label) for r in recordings})
    return [r for r in recordings if patients[r.label] >= min_patients]


def patient_folds(recordings, n_splits=5, seed=42):
    """(train, test) index arrays. No patient is ever on both sides."""
    labels = np.array([r.label for r in recordings])
    patients = np.array([r.patient for r in recordings])
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(labels, labels, patients))

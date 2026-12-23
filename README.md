# Respiratory disease classification from lung sounds

Classifies lung sound recordings from the ICBHI 2017 dataset with pretrained Wav2Vec 2.0 embeddings and a small transformer encoder. This was my final-year research project at the Informatics Institute of Technology, Sri Lanka, supervised by Dr. Sahan Priyanayana.

The repository holds the original thesis code (`original/`) and a corrected pipeline (`lungsound/`) that tests only on patients the model has never seen.

## Results

5-fold cross-validation split by patient: 917 recordings, 123 patients, 6 classes.

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Always predict COPD | 0.865 | 0.167 | 0.155 |
| Logistic regression on averaged embeddings | 0.606 | 0.357 | 0.249 |
| **Transformer on embedding sequences** | 0.686 | **0.393** | **0.297** |

COPD makes up 86% of the recordings, so accuracy is misleading here: always answering "COPD" gets 0.865. Balanced accuracy and macro-F1 weigh every class equally. On those the transformer beats both baselines, but it is far from clinically useful. It finds 74% of COPD and 57% of pneumonia recordings, and between 17% and 31% of each other class.

![Confusion matrix](results/confusion_matrix.png)

Per-class and per-fold scores are in [`results/metrics.json`](results/metrics.json).

## What was wrong with the original evaluation

The thesis reported 74% accuracy (0.73 macro-F1) and a peak validation accuracy of about 80%. Those figures are not valid, for these reasons:

| Problem in `original/final_model.ipynb` | Correction |
|---|---|
| All 920 original recordings were copied in as COPD, including 127 from other diagnoses | Labels are read from each patient's diagnosis |
| Augmented copies were made before a random split, so versions of one recording were in both training and validation | Split by patient first, then augment training recordings only |
| The report pooled validation predictions from all 100 epochs | One prediction per recording, from a model that never saw that patient |
| Embeddings were averaged over time, so the transformer received a single step | It receives a sequence of about 5 steps per second |

Asthma (1 patient) and LRTI (2 patients) are left out, because they have too few patients to test on unseen ones.

## Run it

Download the [ICBHI 2017 dataset](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge); it is not included here. Put the `.wav` files in one folder with a `labels.txt` holding one `patient_id<TAB>diagnosis` line per patient, for example `101<TAB>URTI`.

```bash
pip install -r requirements.txt
python -m pytest
python -m lungsound.evaluate --data path/to/ICBHI_final_database
```

The first run computes and caches the embeddings. The whole run took 26 minutes on a 2 GB GTX 1050.

## Layout

| Path | Contents |
|---|---|
| `lungsound/data.py` | Recordings, labels and patient-wise folds |
| `lungsound/features.py` | Augmentation and Wav2Vec 2.0 embeddings |
| `lungsound/model.py` | Transformer classifier |
| `lungsound/evaluate.py` | Training, baselines and metrics |
| `tests/` | Checks for label errors, patient leakage and padding |
| `original/` | Thesis notebooks and scripts, unchanged and kept for reference |

## Limitations

- Bronchiectasis, bronchiolitis and pneumonia have only 6 or 7 patients each, so their scores are uncertain.
- Results come from one random seed, with settings fixed in advance and no tuning.
- Wav2Vec 2.0 was pretrained on speech and is not fine-tuned on lung sounds.
- Recordings come from several devices, and the model may be picking up on the device as well as the disease.

This is research code, not a medical device.

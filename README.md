# Brain Tumor MRI Classification

A four-class MRI image classification experiment comparing ResNet18, DenseNet121, and EfficientNet-B0, with Grad-CAM explanations.

> **Reconstruction notice:** The original project source files, datasets, checkpoints and evaluation records are unavailable. The new reconstruction has been trained and tested on the public benchmark described below. This repository is a newly reconstructed implementation based on the project outline. It is not an archive of the original work and does not reproduce or independently verify any previously reported accuracy. New evaluation results must be generated using the documented workflow.

**Research / educational prototype only.** Not a clinical tool; do not use for diagnosis or patient care. Do not upload identifiable patient images.

## Reconstructed experiment — verified results

The following metrics were generated on 26 December 2026 from the newly prepared public benchmark, using two epochs of ImageNet-initialized frozen-backbone transfer learning, seed 42, and a maximum of 400 training images per class. They are **new baseline results**, not the historical results stated on the résumé. Scores are not clinical validation.

| Model | Test images | Accuracy | Macro ROC-AUC | Evidence |
|---|---:|---:|---:|---|
| densenet121 | 1281 | 74.00% | 0.910 | [metrics](results/densenet121/metrics.json) |
| efficientnet_b0 | 1281 | 74.16% | 0.923 | [metrics](results/efficientnet_b0/metrics.json) |
| resnet18 | 1281 | 74.24% | 0.904 | [metrics](results/resnet18/metrics.json) |

All saved checkpoints were loaded and verified through the local prediction API on real test-set images. Confusion matrices, ROC plots, training logs, dataset manifest and full metrics are provided in `results/`. Patient-level independence cannot be established from these public distributions. Results should not be used for healthcare decisions.

Model weights and datasets are intentionally not tracked in Git. Generate them using the documented preparation/training commands; the local reconstruction already has trained checkpoints under `checkpoints/`.

## Features
- Transfer learning with resnet18, densenet121, efficientnet_b0.
- Train, validation and independent test splits; class-wise probability outputs.
- Accuracy, classification report, confusion matrix and one-vs-rest ROC-AUC where defined.
- Grad-CAM heatmap for the selected model's predicted class.
- Lightweight Python WSGI web app and JSON API; SQLite stores only model name, predicted label, confidence and time (no image files).
- Small synthetic-data smoke-test generator. Synthetic results are not evidence of medical performance.

## Setup

Use Python 3.11 or 3.12 with a fresh virtual environment. PyTorch CPU/GPU support depends on your OS.

```bash
python3.12 -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data

Obtain a properly licensed, de-identified image dataset yourself. JPEG/PNG files, split at the **patient** level before training, are expected in the following folder structure:

```text
data/
  train/
    glioma/
    meningioma/
    notumor/
    pituitary/
  val/
    glioma/
    meningioma/
    notumor/
    pituitary/
  test/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

Each split must contain all class directories with at least one image. Class names are case-sensitive.
Choose the class mapping based on the dataset documentation; do not merge incompatible datasets or infer labels from filenames.
For independently collected datasets keep patient identities separate across splits, check duplicate images, and do not tune against the test split. The recommended benchmark limitations are noted below.
Neither the medical image dataset nor model weights are included in the Git repository.

### Recommended public dataset

Sinha, Ujjwal & Swain, Kaliprasanna (2026), **Brain Tumor MRI**, Mendeley Data V1, https://doi.org/10.17632/b4jzyz8wss.1 (CC BY 4.0). The listed dataset has the four required classes and published Training and Testing folders.

Download `archive.zip` from https://data.mendeley.com/datasets/b4jzyz8wss/1, then run:

```bash
python prepare_dataset.py --archive /path/to/archive.zip --output data
```

The script preserves the source test set, creates a seeded stratified validation set from training images, removes exact duplicate grayscale pixel hashes, and writes a source/split manifest. Patient identifiers are not supplied or independently verified, so image-level split results should not be represented as patient-level validation. Review the provenance and privacy metadata before using this dataset.

## Train and evaluate

```bash
python train.py --data data --model resnet18 --epochs 5
python evaluate.py --data data --model resnet18
```

Repeat with the other models: `densenet121`, `efficientnet_b0`.
By default training starts with torchvision ImageNet weights (downloaded once); for offline experiments use `--from-scratch`. Use `--freeze-backbone` for a faster head-only baseline and `--limit-per-class 400` for a reproducible small experiment. These options prioritize speed over model performance. Checkpoints are written under `checkpoints/`.
The best validation-accuracy checkpoint is selected; test evaluation is separate. Evaluation writes a JSON report and figures to `reports/<model>/`.
All reported metrics should identify dataset version, split method and checkpoint, plus class support. Class-wise ROC-AUC is null when a class cannot be evaluated.

After training and evaluating every supported model, verify their real-image API inference with:

```bash
python verify_predictions.py --data data
```

## Try the local interface

```bash
python app.py
```

Open http://127.0.0.1:5000 (or pass `--port 5001` if the port is occupied). The UI and status/history endpoints run using only Python's standard library. Install the ML dependencies and train at least one model to enable inference. Without a checkpoint the application deliberately disables prediction.
It runs on loopback by default; no external account or cloud API key is required.
A Grad-CAM overlay is generated with each successful prediction. The overlay indicates model attention, not a lesion boundary or clinical explanation.

### API

- `GET /api/status` — supported models and available checkpoints/reports.
- `POST /api/predict` — multipart form fields `model`, `image` (JPEG/PNG, up to 8 MB).
- `GET /api/history` — last 15 local prediction summaries.

```bash
curl -F "model=resnet18" -F "image=@image.png" http://127.0.0.1:5000/api/predict
```

## Smoke test (no clinical data)

```bash
python make_smoke_data.py --output smoke_data
python train.py --data smoke_data --model resnet18 --epochs 1 --from-scratch --freeze-backbone --image-size 64 --batch-size 4 --output smoke_checkpoints
python evaluate.py --data smoke_data --model resnet18 --checkpoints smoke_checkpoints --output smoke_reports
python -m unittest discover -s tests -v
python app.py --checkpoints smoke_checkpoints --reports smoke_reports --history smoke_history.sqlite3 --port 5001
```

The smoke app runs on http://127.0.0.1:5001; use a generated test image. Its results are labeled synthetic. These artificial patterns only exercise the software pipeline; do not publish smoke-test metrics as medical accuracy. Training with a genuine dataset is necessary before drawing conclusions.

## Layout
```text
config.py          Class names/configuration
modeling.py        Architectures, checkpoint handling, preprocessing
train.py           Training and validation
evaluate.py        Independent test metrics and plots
app.py             Local WSGI UI and API
history.py         SQLite prediction summaries
templates/         Browser UI
gradcam.py         Grad-CAM interpretation
prepare_dataset.py Public benchmark preparation
make_smoke_data.py Synthetic pipeline test data
tests/             Unit and integration tests
```

## Limitations

No original dataset, patient-level split manifest or checkpoint was supplied. A new public benchmark preparation workflow is provided. Metrics from the earlier project are therefore unverified. Class labels and dataset directory convention are implementation assumptions. Before any research use, validate performance on a separate dataset, document the data license, and investigate calibration, bias and domain shift.

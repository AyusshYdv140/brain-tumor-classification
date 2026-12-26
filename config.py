from pathlib import Path

ROOT = Path(__file__).resolve().parent
TITLE = 'Brain Tumor MRI Classification'
CLASS_NAMES = ('glioma', 'meningioma', 'notumor', 'pituitary')
MODEL_NAMES = ('resnet18', 'densenet121', 'efficientnet_b0')
ENABLE_GRADCAM = True
CHECKPOINTS = ROOT / "checkpoints"
REPORTS = ROOT / "reports"
IMAGE_SIZE = 224
MAX_IMAGE_BYTES = 8 * 1024 * 1024

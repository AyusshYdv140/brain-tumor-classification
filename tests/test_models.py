import unittest
try:
    import torch
    from modeling import build_model
    from config import MODEL_NAMES, CLASS_NAMES, ENABLE_GRADCAM
except ModuleNotFoundError:
    torch = None

@unittest.skipIf(torch is None, "Install model dependencies first")
class ModelTests(unittest.TestCase):
    def test_all_architectures(self):
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(name).eval()
                x = torch.zeros(1, 3, 64, 64)
                with torch.no_grad():
                    result = model(x)
                self.assertEqual(tuple(result.shape), (1, len(CLASS_NAMES)))

    def test_gradcam_if_enabled(self):
        if not ENABLE_GRADCAM:
            self.skipTest("Grad-CAM belongs to the MRI project")
        from gradcam import gradcam
        from modeling import cam_target
        model = build_model(MODEL_NAMES[0]).eval()
        logits, heat = gradcam(model, torch.randn(1, 3, 64, 64), cam_target(model, MODEL_NAMES[0]))
        self.assertEqual(tuple(logits.shape), (1, len(CLASS_NAMES)))
        self.assertEqual(heat.ndim, 2)
        self.assertTrue((heat >= 0).all() and (heat <= 1).all())

import base64
import io

import numpy as np
import torch
from PIL import Image

def gradcam(model, tensor, layer):
    activations = []
    def capture(_module, _inputs, output):
        activations.append(output)
    hook = layer.register_forward_hook(capture)
    try:
        model.eval()
        # Requires grad even when all feature parameters were frozen.
        with torch.enable_grad():
            x = tensor.detach().requires_grad_(True)
            logits = model(x)
            idx = int(logits.argmax(1).item())
            feature = activations[-1]
            grad = torch.autograd.grad(logits[0, idx], feature)[0]
            weights = grad.mean(dim=(2, 3), keepdim=True)
            heat = (weights * feature).sum(1).relu()[0]
            heat = heat / heat.max().clamp_min(1e-8)
        return logits.detach(), heat.detach().cpu().numpy()
    finally:
        hook.remove()

def overlay_data_url(image, heat):
    image = image.convert("RGB")
    heat = Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255)).resize(image.size, Image.Resampling.BILINEAR)
    intensity = np.asarray(heat, dtype=np.float32) / 255
    color = np.zeros((*intensity.shape, 3), dtype=np.float32)
    color[..., 0] = 255 * intensity
    color[..., 1] = 100 * intensity**2
    original = np.asarray(image, dtype=np.float32)
    alpha = (0.55 * intensity)[..., None]
    blended = Image.fromarray(np.uint8(np.clip(original * (1-alpha) + color * alpha, 0, 255)))
    stream = io.BytesIO()
    blended.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")

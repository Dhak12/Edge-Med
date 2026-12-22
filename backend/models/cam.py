"""Class activation maps for EdgeMed's global-average-pooling classifiers."""
import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image


def forward_cam(model, tensor, architecture):
    """Return original logits and positive spatial evidence for the winning logit.

    In eval mode the linear weights after global average pooling give the
    exact spatial contributions (up to pooling scale and the constant bias).
    Keep activations local to this request, without shared hooks or gradients.
    """
    if architecture == "densenet":
        features = torch.relu(model.features(tensor))
        logits = model.class_layers(features)
        linear = model.class_layers.out
    elif architecture == "resnet":
        features = tensor
        for layer in list(model.children())[:-2]:
            features = layer(features)
        logits = model.fc(model.avgpool(features).flatten(1))
        linear = model.fc[-1]
    elif architecture == "swin":
        features = model.permute(model.norm(model.features(tensor)))
        logits = model.head(model.flatten(model.avgpool(features)))
        linear = model.head
    else:
        raise ValueError("Unsupported CAM architecture")

    weights = linear.weight[logits[0].argmax()]
    return logits, (features[0] * weights[:, None, None]).sum(0).relu()


def overlay(image, cam):
    """Encode a bounded PNG in source coordinates for full-frame resize inputs."""
    values = cam.detach().float().cpu().numpy()
    if not np.isfinite(values).all() or np.ptp(values) <= 1e-8:
        return None

    source = image.convert("RGB")
    source.thumbnail((768, 768))
    strength = Image.fromarray(values / values.max()).resize(
        source.size, Image.Resampling.BILINEAR
    )
    t = np.asarray(strength)[..., None]
    # Yellow to red, leaving areas with no positive contribution unchanged.
    color = np.array([255, 220, 0]) - t * np.array([0, 200, 0])
    pixels = np.asarray(source) * (1 - 0.7 * t) + color * (0.7 * t)
    buffer = BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")

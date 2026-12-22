from base64 import b64decode
from io import BytesIO

import pytest
import torch
from monai.networks.nets import DenseNet121
from PIL import Image
from torch import nn
from torchvision.models import resnet18, swin_t

from models.cam import forward_cam, overlay


@pytest.mark.parametrize("architecture", ["resnet", "swin", "densenet"])
@torch.inference_mode()
def test_cam_preserves_scores(architecture):
    if architecture == "resnet":
        model = resnet18(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 3))
    elif architecture == "swin":
        model = swin_t(weights=None, num_classes=3)
    else:
        model = DenseNet121(spatial_dims=2, in_channels=3, out_channels=3)
    model.eval()
    tensor = torch.rand(1, 3, 64, 64)
    scores, cam = forward_cam(model, tensor, architecture)
    torch.testing.assert_close(scores, model(tensor))
    assert cam.shape == (2, 2)
    assert torch.isfinite(cam).all()


@torch.inference_mode()
def test_cam_tracks_winning_class_and_geometry():
    model = nn.Module()
    model.features = nn.Identity()
    model.class_layers = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    model.class_layers.add_module("out", nn.Linear(2, 2, bias=False))
    model.class_layers.out.weight.copy_(torch.eye(2))
    tensor = torch.tensor([[[[0.1, 0.], [0.1, 0.]], [[0., 1.], [0., 1.]]]])
    _, cam = forward_cam(model, tensor, "densenet")
    torch.testing.assert_close(cam, tensor[0, 1])
    source = Image.new("RGB", (120, 60))
    encoded = overlay(source, cam)
    with Image.open(BytesIO(b64decode(encoded))) as png:
        assert png.size == source.size
        assert png.getpixel((0, 0)) == (0, 0, 0)
        assert png.getpixel((119, 0))[0] > 150
    assert overlay(source, torch.ones(2, 2)) is None

from .cam import forward_cam, overlay

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from monai.networks.nets import DenseNet121
from monai.transforms import Resize

from models.base import ModalityModel


class UltrasoundModel(ModalityModel):
    name = "ultrasound"
    display_name = "Ultrasound"

    # Local checkpoint filename inside backend/checkpoints/
    checkpoint_file = "ultrasound.pth"

    # Must match the class order used to train the checkpoint.
    # Output index: 0=benign, 1=malignant, 2=normal
    class_names = ["Benign", "Malignant", "Healthy"]

    image_size = 224

    def load(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = DenseNet121(
            spatial_dims=2,
            in_channels=3,
            out_channels=3,
        )

        state_dict = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.resize = Resize(
            spatial_size=(self.image_size, self.image_size)
        )

    def predict(self, image: Image.Image) -> dict:
        source = image
        if not self.ready:
            raise RuntimeError("Ultrasound model is not ready")

        # Match the training pipeline: grayscale, float32, [0, 1].
        image = image.convert("L")
        array = np.asarray(image, dtype=np.float32) / 255.0

        # H x W -> 1 x H x W, then repeat to three channels.
        array = np.expand_dims(array, axis=0)
        array = np.repeat(array, 3, axis=0)

        # Resize and create a batched tensor: 1 x 3 x 224 x 224.
        array = self.resize(array)
        tensor = torch.as_tensor(
            np.asarray(array).copy(),
            dtype=torch.float32,
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits, cam = forward_cam(self.model, tensor, "densenet")
            probabilities = torch.softmax(logits, dim=1)[0]

        index = int(probabilities.argmax().item())

        return {
            "heatmap": overlay(source, cam),
            "predicted_class": self.class_names[index],
            "confidence": float(probabilities[index].item()),
        }

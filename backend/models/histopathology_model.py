from .cam import forward_cam, overlay

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import swin_t, Swin_T_Weights

from models.base import ModalityModel


class HistopathologyModel(ModalityModel):
    name = "histopathology"
    display_name = "Histopathology"
    checkpoint_file = "histopathology.pth"
    class_names = ["Healthy", "Benign", "Malignant"]

    def load(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        weights = Swin_T_Weights.DEFAULT

        self.model = swin_t(weights=None)
        self.model.head = nn.Linear(
            self.model.head.in_features, 3
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        if "model_state_dict" not in checkpoint:
            raise ValueError(
                "Checkpoint does not contain model_state_dict"
            )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        self.class_names = ["Normal", "Benign", "Malignant"]

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=weights.transforms().mean,
                std=weights.transforms().std
            )
        ])

    def predict(self, image: Image.Image) -> dict:
        source = image
        if not self.ready:
            raise RuntimeError(
                "Histopathology model is not loaded"
            )

        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(
            self.device
        )

        with torch.inference_mode():
            logits, cam = forward_cam(self.model, tensor, "swin")
            probabilities = torch.softmax(logits, dim=1)[0]

        index = int(probabilities.argmax().item())
        predicted_class = self.class_names[index]

        if predicted_class.lower() == "normal":
            predicted_class = "Healthy"

        return {
            "heatmap": overlay(source, cam),
            "predicted_class": predicted_class,
            "confidence": float(probabilities[index].item())
        }

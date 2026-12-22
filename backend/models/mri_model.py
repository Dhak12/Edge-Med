from .cam import forward_cam, overlay

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

from models.base import ModalityModel


class MRIModel(ModalityModel):
    name = "mri"
    display_name = "MRI"
    checkpoint_file = "mri.pth"

    image_size = 224

    def load(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Match the architecture used by mri/scripts/model.py.
        self.model = resnet18(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(self.model.fc.in_features, 3),
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Unexpected MRI checkpoint format")

        if "model_state_dict" not in checkpoint:
            raise ValueError("Missing model_state_dict in MRI checkpoint")

        if "class_names" not in checkpoint:
            raise ValueError("Missing class_names in MRI checkpoint")

        self.class_names = list(checkpoint["class_names"])

        if len(self.class_names) != 3:
            raise ValueError(
                f"Expected 3 classes; found {self.class_names}"
            )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def predict(self, image: Image.Image) -> dict:
        source = image
        if not self.ready:
            raise RuntimeError("MRI model is not ready")

        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits, cam = forward_cam(self.model, tensor, "resnet")
            probabilities = torch.softmax(logits, dim=1)[0]

        index = int(probabilities.argmax().item())
        label = self.class_names[index]

        # EdgeMed uses "Healthy" for the normal category.
        if label.lower() == "normal":
            label = "Healthy"

        return {
            "heatmap": overlay(source, cam),
            "predicted_class": label,
            "confidence": float(probabilities[index].item()),
        }

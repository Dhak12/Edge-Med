from .cam import forward_cam, overlay
import torch
import numpy as np

from PIL import Image
from monai.networks.nets import DenseNet121

from .base import ModalityModel


class MammographyModel(ModalityModel):
    name = "mammography"
    display_name = "Mammography"
    checkpoint_file = "mammography.pt"

    # IMPORTANT:
    # Confirm this order against the class-to-index mapping
    # used when your friend trained the model.
    class_names = ["benign", "malignant", "normal"]

    def load(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Build the MONAI DenseNet121 architecture.
        self.model = DenseNet121(
            spatial_dims=2,
            in_channels=3,
            out_channels=3,
            pretrained=False,
        )

        # Load the raw state dictionary safely.
        state_dict = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(state_dict, dict):
            raise TypeError(
                "Expected a PyTorch state dictionary in "
                f"{self.checkpoint_file}, but received "
                f"{type(state_dict).__name__}."
            )

        # Strict loading prevents silently ignoring missing or
        # unexpected parameters.
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "The mammography checkpoint does not match the "
                "configured MONAI DenseNet121 architecture. "
                "Verify the architecture used during training "
                "before changing this loader.\n"
                f"Original error: {exc}"
            ) from exc

        self.model.to(self.device)
        self.model.eval()

        # TEMPORARY ASSUMPTION:
        # Change this only after confirming the training image size.
        self.image_size = 224

        print("Mammography model loaded.")
        print(f"Device: {self.device}")
        print(f"Input size: {self.image_size} x {self.image_size}")
        print(f"Classes: {self.class_names}")

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        source = image
        # TEMPORARY PREPROCESSING:
        # This assumes training used grayscale images scaled to [0, 1].
        # Match these operations to the actual training transforms.
        image = image.convert("L").resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )

        array = np.asarray(image, dtype=np.float32) / 255.0

        # (H, W) -> (1, H, W) -> (3, H, W) -> (1, 3, H, W)
        tensor = torch.from_numpy(array)
        tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
        tensor = tensor.unsqueeze(0).to(self.device)

        logits, cam = forward_cam(self.model, tensor, "densenet")

        if logits.ndim != 2 or logits.shape[1] != len(self.class_names):
            raise RuntimeError(
                "Unexpected model output shape: "
                f"{tuple(logits.shape)}"
            )

        probabilities = torch.softmax(logits, dim=1)[0]

        index = int(torch.argmax(probabilities).item())
        raw_class = self.class_names[index]

        display_classes = {
            "benign": "Benign",
            "malignant": "Malignant",
            "normal": "Healthy",
        }

        class_probabilities = {
            display_classes[class_name]: float(
                probabilities[i].item()
            )
            for i, class_name in enumerate(self.class_names)
        }

        print("Raw logits:", logits[0].cpu().tolist())
        print("Class order:", self.class_names)
        print("Probabilities:", probabilities.cpu().tolist())
        print("Input shape:", tuple(tensor.shape))
        print(
            "Input min/max:",
            float(tensor.min().item()),
            float(tensor.max().item()),
        )

        return {
            "heatmap": overlay(source, cam),
            "predicted_class": display_classes[raw_class],
            "confidence": float(probabilities[index].item()),
            "probabilities": class_probabilities,
        }

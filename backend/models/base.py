"""Common interface every modality model implements."""
from pathlib import Path
from PIL import Image

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


class ModalityModel:
    name = ""                 # key used by the API, e.g. "mri"
    display_name = ""
    checkpoint_file = ""      # file name inside backend/checkpoints/
    class_names: list[str] = []   # index -> label. MUST match training order.

    def __init__(self):
        self.ready = False
        self.error = "Not loaded yet"

    @property
    def checkpoint_path(self) -> Path:
        return CHECKPOINT_DIR / self.checkpoint_file

    def try_load(self):
        """Mark ready only if the checkpoint exists AND loading succeeds."""
        if not self.checkpoint_path.exists():
            self.ready, self.error = False, "Checkpoint not found"
            return
        try:
            self.load()
            self.ready, self.error = True, None
        except NotImplementedError:
            self.ready, self.error = False, "Inference code not implemented"
        except Exception as exc:  # bad weights, missing library, etc.
            self.ready, self.error = False, f"Load failed: {exc}"

    # ---- implement these two per modality ----
    def load(self):
        raise NotImplementedError

    def predict(self, image: Image.Image) -> dict:
        """Return {"predicted_class": str, "confidence": float}."""
        raise NotImplementedError

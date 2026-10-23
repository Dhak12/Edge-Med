from models.mammography_model import MammographyModel
from models.ultrasound_model import UltrasoundModel
from models.mri_model import MRIModel
from models.histopathology_model import HistopathologyModel

REGISTRY = {
    m.name: m
    for m in (MammographyModel(), UltrasoundModel(), MRIModel(), HistopathologyModel())
}


def load_all_models():
    """Called once at startup. Readiness comes from a real load attempt."""
    for model in REGISTRY.values():
        model.try_load()


def get_model_status():
    return {
        name: {"display_name": m.display_name, "ready": m.ready, "error": m.error}
        for name, m in REGISTRY.items()
    }

# EdgeMed backend
    python -m venv .venv && .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m pytest -q
    uvicorn main:app --reload      # then open http://127.0.0.1:8000/docs

Put trained weights in `checkpoints/` (mammography.pth, histopathology.pth, mri.pth, ultrasound.pth),
then fill in `load()` and `predict()` in the matching file under `models/`.

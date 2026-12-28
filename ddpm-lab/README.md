# DDPM Lab — PyTorch training and inference

A separate, CPU-friendly diffusion experiment demonstrating noise scheduling, timestep conditioning, training, held-out evaluation, checkpointing and FastAPI inference. This does not modify or make claims about any prior DDPM implementation.

## Run

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install fastapi uvicorn httpx
python train.py --steps 800
python -m unittest discover -v
uvicorn api:app --host 127.0.0.1 --port 8000
```

POST `/sample` with `{"n":64,"seed":42}`. The same seed produces the same samples on the same CPU/software stack. Only load trusted locally generated weights. This is a local demonstration API, not authenticated public serving.

The synthetic target is an eight-component Gaussian mixture in 2D. The MLP predicts added Gaussian noise using sinusoidal timestep conditioning. The sampler follows a 100-step reverse DDPM process. Reports compare held-out noise-prediction MSE against initial and zero-prediction baselines, and report sample radius and finiteness. This is a small educational model, not a claim of image generation quality or research novelty.

CI trains and evaluates the model on CPU, tests checkpoint load and API inference, and uploads a JSON report. Inspect the recorded run for actual outcomes.

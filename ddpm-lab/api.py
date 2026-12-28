"""Serve a trusted locally trained checkpoint via a bounded inference endpoint."""
import os
from pathlib import Path
from functools import lru_cache
import torch
from fastapi import FastAPI
from pydantic import BaseModel,Field
from train import load,Diffusion
app=FastAPI(title="DDPM Lab")
torch.set_num_threads(1)
@lru_cache(maxsize=1)
def model():
    return load(Path(os.getenv("DDPM_CHECKPOINT","artifacts/denoiser.pt")))
class Request(BaseModel):
    n:int=Field(default=64,ge=1,le=256)
    seed:int=Field(default=42,ge=0,le=2**32-1)
@app.get("/health")
def health():
    return {"status":"ok"}
@app.post("/sample")
def sample(body:Request):
    samples=Diffusion().sample(model(),body.n,torch.Generator().manual_seed(body.seed))
    return {"samples":samples.tolist(),"seed":body.seed}

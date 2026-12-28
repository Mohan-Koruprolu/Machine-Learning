import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import torch
from train import train, load, Diffusion, STEPS

class DDPMTest(unittest.TestCase):
    def test_train_and_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.pt"
            report=train(500,42,path)
            self.assertTrue(report["finite_samples"])
            self.assertLess(report["held_out_noise_mse_after"],report["held_out_noise_mse_before"])
            self.assertLess(report["held_out_noise_mse_after"],report["zero_noise_baseline_mse"])
            self.assertTrue(path.exists())
            with patch.dict(os.environ,{"DDPM_CHECKPOINT":str(path)}):
                import api
                api.model.cache_clear()
                client=TestClient(api.app)
                a=client.post("/sample",json={"n":8,"seed":123})
                b=client.post("/sample",json={"n":8,"seed":123})
                self.assertEqual(a.status_code,200,a.text)
                self.assertEqual(a.json(),b.json())
                self.assertEqual(len(a.json()["samples"]),8)
                self.assertEqual(client.post("/sample",json={"n":257}).status_code,422)
                api.model.cache_clear()
    def test_forward_diffusion_shape(self):
        x=torch.ones(3,2)
        result=Diffusion().noisy(x,torch.tensor([0,50,STEPS-1]),torch.zeros_like(x))
        self.assertEqual(tuple(result.shape),(3,2))
        self.assertGreater(result[0,0],result[-1,0])

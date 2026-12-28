"""CPU-friendly DDPM experiment on a two-dimensional Gaussian mixture."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch import nn

STEPS=100
def data(n,gen):
    angles=torch.randint(0,8,(n,),generator=gen)*math.pi/4
    return 2*torch.stack([angles.cos(),angles.sin()],dim=1)+.15*torch.randn(n,2,generator=gen)

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(18,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
        self.register_buffer("frequency",torch.exp(-torch.arange(8)*math.log(10000)/8))
    def forward(self,x,t):
        angle=t.float().unsqueeze(1)*self.frequency
        return self.net(torch.cat([x,angle.sin(),angle.cos()],dim=1))

class Diffusion:
    def __init__(self):
        self.beta=torch.linspace(.0001,.02,STEPS)
        self.alpha=1-self.beta
        self.bar=self.alpha.cumprod(0)
    def noisy(self,x,t,noise):
        a=self.bar[t,None]
        return a.sqrt()*x+(1-a).sqrt()*noise
    @torch.no_grad()
    def sample(self,model,n,gen):
        x=torch.randn(n,2,generator=gen)
        for i in reversed(range(STEPS)):
            t=torch.full((n,),i,dtype=torch.long)
            mean=(x-self.beta[i]/(1-self.bar[i]).sqrt()*model(x,t))/self.alpha[i].sqrt()
            if i:
                var=self.beta[i]*(1-self.bar[i-1])/(1-self.bar[i])
                x=mean+var.sqrt()*torch.randn(n,2,generator=gen)
            else:
                x=mean
        return x

def train(steps,seed,path):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    model=Denoiser()
    diffusion=Diffusion()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    valgen=torch.Generator().manual_seed(seed+100)
    xval=data(1024,valgen)
    tval=torch.randint(STEPS,(1024,),generator=valgen)
    noiseval=torch.randn(1024,2,generator=valgen)
    xtval=diffusion.noisy(xval,tval,noiseval)
    def evaluate():
        with torch.no_grad():
            return nn.functional.mse_loss(model(xtval,tval),noiseval).item()
    before=evaluate()
    for _ in range(steps):
        x=data(256,gen)
        t=torch.randint(STEPS,(256,),generator=gen)
        noise=torch.randn(256,2,generator=gen)
        loss=nn.functional.mse_loss(model(diffusion.noisy(x,t,noise),t),noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
    after=evaluate()
    samples=diffusion.sample(model,1024,torch.Generator().manual_seed(seed+200))
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),path)
    return {"seed":seed,"training_steps":steps,"held_out_noise_mse_before":before,
            "held_out_noise_mse_after":after,"zero_noise_baseline_mse":noiseval.square().mean().item(),
            "sample_mean_radius":samples.norm(dim=1).mean().item(),
            "target_mean_radius":xval.norm(dim=1).mean().item(),
            "finite_samples":bool(torch.isfinite(samples).all()),
            "notes":"Synthetic Gaussian mixture; not image-generation quality or production performance."}

def load(path):
    model=Denoiser()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.eval()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--checkpoint",type=Path,default=Path("artifacts/denoiser.pt"))
    args=p.parse_args()
    if args.steps<1:
        p.error("steps must be positive")
    print(json.dumps(train(args.steps,args.seed,args.checkpoint),indent=2))

"""Check local ACT training with synthetic camera and joint data; writes no checkpoints."""
import torch
import torchvision
from importlib.metadata import version
print("PyTorch",torch.__version__,"CUDA",torch.version.cuda, "GPU",torch.cuda.get_device_name(0), "arch",torch.cuda.get_arch_list(),flush=True)
print("GPU arithmetic",torch.arange(4,device="cuda").sum().item(),flush=True)
import torchcodec
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
inputs = {'observation.state':PolicyFeature(FeatureType.STATE,(9,))}
for cam in ('front','wrist'):
    inputs['observation.images.'+cam]=PolicyFeature(FeatureType.VISUAL,(3,480,640))
cfg=ACTConfig(input_features=inputs,output_features={'action':PolicyFeature(FeatureType.ACTION,(8,))},device='cuda',pretrained_backbone_weights=None,chunk_size=100,n_action_steps=100)
policy=ACTPolicy(cfg).cuda().train()
batch={k:torch.rand(1,*v.shape,device='cuda') for k,v in inputs.items()}
batch['action']=torch.rand(1,100,8,device='cuda')
batch['action_is_pad']=torch.zeros(1,100,dtype=torch.bool,device='cuda')
opt=torch.optim.AdamW(policy.parameters(),lr=1e-5)
loss,_=policy(batch)
assert torch.isfinite(loss)
loss.backward()
opt.step()
torch.cuda.synchronize()
print('LeRobot',version('lerobot'),'TorchCodec',version('torchcodec'),'synthetic ACT forward / backward / AdamW OK, loss',loss.item(),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20))

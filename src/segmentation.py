import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(in_ch,out_ch,3,padding=1), nn.InstanceNorm3d(out_ch), nn.ReLU(inplace=True),
                               nn.Conv3d(out_ch,out_ch,3,padding=1), nn.InstanceNorm3d(out_ch), nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class TinyUNet3D(nn.Module):
    """Small binary 3D U-Net; inputs/outputs are (B,C,Z,Y,X)."""
    def __init__(self, base=16):
        super().__init__()
        self.enc1=ConvBlock(1,base); self.pool=nn.MaxPool3d(2)
        self.enc2=ConvBlock(base,base*2); self.enc3=ConvBlock(base*2,base*4)
        self.up2=nn.ConvTranspose3d(base*4,base*2,2,stride=2); self.dec2=ConvBlock(base*4,base*2)
        self.up1=nn.ConvTranspose3d(base*2,base,2,stride=2); self.dec1=ConvBlock(base*2,base)
        self.head=nn.Conv3d(base,1,1)
    def forward(self,x):
        a=self.enc1(x); b=self.enc2(self.pool(a)); c=self.enc3(self.pool(b))
        d=self.dec2(torch.cat([self.up2(c),b],1)); e=self.dec1(torch.cat([self.up1(d),a],1))
        return self.head(e)

def dice_loss(logits, target, eps=1e-6):
    p=torch.sigmoid(logits)
    axes=(2,3,4)
    inter=(p*target).sum(axes); denom=p.sum(axes)+target.sum(axes)
    return 1-((2*inter+eps)/(denom+eps)).mean()

def dice_score(pred, target, eps=1e-6):
    pred=pred.bool(); target=target.bool()
    return ((2*(pred&target).sum().float()+eps)/(pred.sum()+target.sum()+eps)).item()

import argparse, pathlib, torch, numpy as np
from torch.utils.data import Dataset, DataLoader
from src.io_utils import read_volume, normalize_ct
from src.segmentation import TinyUNet3D, dice_loss

class PairDataset(Dataset):
    def __init__(self, images, masks):
        self.items=sorted(pathlib.Path(images).glob('*.nii*'))
        self.masks=pathlib.Path(masks)
        if not self.items: raise RuntimeError(f'No NIfTI volumes found in {images}')
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        f=self.items[i]; m=self.masks/f.name
        if not m.exists(): raise FileNotFoundError(f'Mask missing: {m}')
        x,_=read_volume(f); y,_=read_volume(m)
        # For starter training, resize each volume to a fixed compact cube.
        x=torch.from_numpy(normalize_ct(x))[None,None]
        y=torch.from_numpy((y>0).astype(np.float32))[None,None]
        x=torch.nn.functional.interpolate(x,size=(64,128,128),mode='trilinear',align_corners=False)
        y=torch.nn.functional.interpolate(y,size=(64,128,128),mode='nearest')
        return x[0],y[0]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--images',required=True); ap.add_argument('--masks',required=True); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--out',default='checkpoints/model.pt'); ap.add_argument('--batch-size',type=int,default=1); args=ap.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'; ds=PairDataset(args.images,args.masks); dl=DataLoader(ds,batch_size=args.batch_size,shuffle=True)
    model=TinyUNet3D().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for ep in range(args.epochs):
        model.train(); total=0
        for x,y in dl:
            x=x.to(device); y=y.to(device); opt.zero_grad(); logits=model(x); loss=dice_loss(logits,y)+torch.nn.functional.binary_cross_entropy_with_logits(logits,y); loss.backward(); opt.step(); total+=loss.item()
        print(f'epoch {ep+1}/{args.epochs} loss={total/len(dl):.4f}')
    out=pathlib.Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); torch.save({'model':model.cpu().state_dict(),'base':16},out); print('Saved:',out)
if __name__=='__main__': main()

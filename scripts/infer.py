import argparse, torch, numpy as np
from src.io_utils import read_volume, normalize_ct, save_mask
from src.segmentation import TinyUNet3D

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--image',required=True); ap.add_argument('--weights',required=True); ap.add_argument('--out',required=True); args=ap.parse_args()
    arr,ref=read_volume(args.image); device='cuda' if torch.cuda.is_available() else 'cpu'
    x=torch.from_numpy(normalize_ct(arr))[None,None].to(device)
    # Fixed-size inference for starter model; interpolate output back to source volume shape.
    x=torch.nn.functional.interpolate(x,size=(64,128,128),mode='trilinear',align_corners=False)
    ckpt=torch.load(args.weights,map_location=device); model=TinyUNet3D(base=ckpt.get('base',16)).to(device); model.load_state_dict(ckpt['model']); model.eval()
    with torch.no_grad(): mask=torch.sigmoid(model(x))>0.5
    mask=torch.nn.functional.interpolate(mask.float(),size=arr.shape,mode='nearest')[0,0].cpu().numpy()
    save_mask(mask,ref,args.out); print('Wrote mask:',args.out)
if __name__=='__main__': main()

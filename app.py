import streamlit as st, pathlib, numpy as np, matplotlib.pyplot as plt
from src.io_utils import read_volume
st.set_page_config(page_title='CT Segmentation Viewer',layout='wide')
st.title('CT volume viewer — three planes')
st.caption('Educational visualization tool. Not for clinical decision-making.')
files=list(pathlib.Path('data/images').glob('*.nii*'))
if not files: st.info('Place NIfTI CT volumes in data/images/ to begin. Optional masks go in data/masks/ with the same filename.'); st.stop()
name=st.selectbox('CT volume',files,format_func=lambda p:p.name); ct,ref=read_volume(name)
mask_path=pathlib.Path('data/masks') / name.name
mask=read_volume(mask_path)[0] if mask_path.exists() else None
ct=np.clip(ct,-1000,400)
# array axis order Z,Y,X; sliders pick slice indices
z=st.slider('Axial (Z)',0,ct.shape[0]-1,ct.shape[0]//2)
y=st.slider('Coronal (Y)',0,ct.shape[1]-1,ct.shape[1]//2)
x=st.slider('Sagittal (X)',0,ct.shape[2]-1,ct.shape[2]//2)
cols=st.columns(3)
for col,title,img,overlay in [(cols[0],'Axial',ct[z,:,:],mask[z,:,:] if mask is not None else None),(cols[1],'Coronal',ct[:,y,:],mask[:,y,:] if mask is not None else None),(cols[2],'Sagittal',ct[:,:,x],mask[:,:,x] if mask is not None else None)]:
    with col:
        st.subheader(title); fig,ax=plt.subplots(); ax.imshow(img,cmap='gray',origin='lower');
        if overlay is not None: ax.imshow(np.ma.masked_where(overlay<=0,overlay),cmap='autumn',alpha=.35,origin='lower')
        ax.axis('off'); st.pyplot(fig); plt.close(fig)

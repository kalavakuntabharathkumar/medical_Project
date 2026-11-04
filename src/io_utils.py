import SimpleITK as sitk
import numpy as np

def read_volume(path):
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)  # Z,Y,X
    return array, image

def normalize_ct(array, low=-1000.0, high=400.0):
    clipped = np.clip(array, low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)

def save_mask(mask, reference_image, path):
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(reference_image)
    sitk.WriteImage(out, str(path))

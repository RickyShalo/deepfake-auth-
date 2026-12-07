"""Fixed, label-independent image quality conditions. Severity zero is the source RGB."""
import hashlib
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage

SEED = 624019
LEVELS = {
    "gaussian_noise": [1, 6, 18],                 # standard deviation in 8-bit units
    "salt_pepper": [.0005, .005, .025],           # fraction of affected pixels
    "gaussian_blur": [.25, 1, 2.5],               # radius, pixels at 256px short edge
    "motion_blur": [3, 7, 15],                    # horizontal integration length
    "brightness_low": [.97, .78, .50],
    "brightness_high": [1.03, 1.22, 1.50],
    "contrast_low": [.97, .75, .45],
    "contrast_high": [1.03, 1.25, 1.60],
    "color_saturation": [.96, .65, .20],
    "rotation": [.5, 4, 12],                     # degrees, sign fixed per source
    "translation": [.003, .025, .08],            # fraction of width and height
    "jpeg": [98, 85, 60],
    "resample": [.94, .65, .35],                 # scale followed by restore to source size
    "dim_capture": [[.97,.25,1],[.82,.75,5],[.60,1.6,12]],
    "message_copy": [[.94,97],[.65,85],[.40,65]],
}


def as_rgb(a):
    return Image.fromarray(np.clip(np.rint(a),0,255).astype(np.uint8),"RGB")


def jpeg(im, quality):
    buf=io.BytesIO()
    im.save(buf,"JPEG",quality=quality,subsampling=2)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def resample(im, scale):
    size=tuple(max(1,round(n*scale)) for n in im.size)
    return im.resize(size,Image.Resampling.BICUBIC).resize(im.size,Image.Resampling.BICUBIC)


def apply(im, source_hash, family, severity):
    if family=="clean":
        return im
    seed=int.from_bytes(hashlib.sha256(f"{SEED}/{source_hash}/{family}".encode()).digest()[:8],"big")
    rng=np.random.default_rng(seed)
    value=LEVELS[family][severity-1]
    scale=min(im.size)/256
    if family=="gaussian_noise":
        return as_rgb(np.asarray(im)+rng.normal(0,value,(*im.size[::-1],3)))
    if family=="salt_pepper":
        a=np.array(im)
        mask=rng.random(im.size[::-1])
        a[mask<value/2]=0
        a[mask>1-value/2]=255
        return Image.fromarray(a)
    if family=="gaussian_blur":
        return im.filter(ImageFilter.GaussianBlur(value*scale))
    if family=="motion_blur":
        length=max(1,2*round((value*scale-1)/2)+1)
        return as_rgb(ndimage.uniform_filter1d(np.asarray(im,dtype=np.float32),size=length,axis=1,mode="reflect"))
    if family.startswith("brightness"):
        return ImageEnhance.Brightness(im).enhance(value)
    if family.startswith("contrast"):
        return ImageEnhance.Contrast(im).enhance(value)
    if family=="color_saturation":
        return ImageEnhance.Color(im).enhance(value)
    if family=="rotation":
        return Image.fromarray(ndimage.rotate(np.asarray(im),value*rng.choice([-1,1]),axes=(0,1),reshape=False,
                                              order=1,mode="reflect",prefilter=False))
    if family=="translation":
        dx,dy=rng.choice([-1,1],size=2)*np.array(im.size)*value
        return Image.fromarray(ndimage.shift(np.asarray(im),(dy,dx,0),order=1,mode="reflect",prefilter=False))
    if family=="jpeg":
        return jpeg(im,value)
    if family=="resample":
        return resample(im,value)
    if family=="dim_capture":
        gain,radius,sigma=value
        softened=ImageEnhance.Brightness(im).enhance(gain).filter(ImageFilter.GaussianBlur(radius*scale))
        return as_rgb(np.asarray(softened)+rng.normal(0,sigma,(*im.size[::-1],3)))
    if family=="message_copy":
        return jpeg(resample(im,value[0]),value[1])
    raise ValueError(family)

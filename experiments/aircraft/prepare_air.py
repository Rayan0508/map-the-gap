from pathlib import Path as _P
import os as _os, sys as _sys
_ROOT = _P(__file__).resolve().parents[2]
_HERE = _P(__file__).resolve().parent
_OUT = _ROOT / "results/aircraft"
_OUT.mkdir(parents=True, exist_ok=True)
_sys.path.insert(0, str(_ROOT / "src"))
_sys.path.insert(0, str(_HERE))
_os.chdir(_OUT)
from pathlib import Path
import hashlib, re, io, csv, tarfile, json
import numpy as np
from PIL import Image
from scipy.fft import dctn

tgz = next((p for p in [_ROOT / "data/raw/fgvc-aircraft-2013b.tar.gz", _ROOT / "data/raw/aircraft.tar.gz", _OUT / "aircraft.tar.gz"] if p.exists()), _ROOT / "data/raw/fgvc-aircraft-2013b.tar.gz")
with tgz.open("rb") as f:
    assert hashlib.file_digest(f,"md5").hexdigest()=="d4acdd33327262359767eeaa97a4f732"
root="fgvc-aircraft-2013b/data/"
labels={}
pixels={}
phashes={}
manifest={}
image_id=[]
x=np.empty((10000,224,224,3),dtype=np.uint8)
def read_photo(file,k):
    with Image.open(file) as im:
        w,h=im.size
        assert min(w,h)>100
        im=im.crop((0,0,w,h-20)).convert("RGB")
        w,h=im.size
        scale=224/min(w,h)
        im=im.resize((max(224,round(w*scale)),max(224,round(h*scale))),Image.Resampling.BICUBIC)
        l,t=(im.width-224)//2,(im.height-224)//2
        crop=im.crop((l,t,l+224,t+224))
        arr=np.asarray(crop)
        tiny=np.asarray(crop.convert("L").resize((32,32),Image.Resampling.LANCZOS))
        coeff=dctn(tiny.astype(float),type=2,norm="ortho")[:8,:8].ravel()
        phashes[k]=int.from_bytes(np.packbits(coeff>np.median(coeff)),"big")
        pixels[k]=hashlib.sha256(arr.tobytes()).hexdigest()
        return arr
with tarfile.open(tgz,"r|gz") as t:
    for part in t:
        name=part.name.removeprefix("./")
        if not part.isfile() or not name.startswith(root):
            continue
        name=name[len(root):]
        if name in {"images_variant_trainval.txt","images_variant_test.txt","variants.txt","images_train.txt","images_val.txt","images_test.txt"}:
            labels[name]=t.extractfile(part).read().decode("ascii").splitlines()
        if re.fullmatch(r"images/[0-9]+\.jpg",name):
            key=Path(name).stem
            assert key not in manifest
            i=len(image_id)
            manifest[key]=i
            image_id.append(key)
            x[i]=read_photo(io.BytesIO(t.extractfile(part).read()),key)
            if (i+1)%1000==0:print("decoded",i+1,flush=True)
names=labels["variants.txt"]
assert len(names)==len(set(names))==100 and len(manifest)==10000
def split(tag):
    raw=[line.split(maxsplit=1) for line in labels["images_variant_"+tag+".txt"]]
    keys=[a for a,_ in raw]
    labs=np.array([names.index(b.strip()) for _,b in raw])
    assert len(set(keys))==len(keys)
    return keys,labs
tr,ytr=split("trainval")
te,yte=split("test")
assert set(tr)==set(labels["images_train.txt"])|set(labels["images_val.txt"])
assert set(te)==set(labels["images_test.txt"])
assert set(tr).isdisjoint(te) and set(tr+te)==set(manifest)
assert (np.bincount(ytr)+np.bincount(yte)==100).all()
assert len(tr)==6667 and len(te)==3333
data=(_ROOT / "data")
data.mkdir(exist_ok=True)
for f,lines in labels.items():
    (data/f).write_text("\n".join(lines)+"\n")
with open("image_manifest.csv","w",newline="") as file:
    w=csv.writer(file)
    w.writerow(["split","row","image_id","class_id","pixels_sha256","phash64"])
    for tag,ids,ys in [("trainval",tr,ytr),("test",te,yte)]:
        for i,k in enumerate(ids):w.writerow([tag,i,k,ys[i],pixels[k],f"{phashes[k]:016x}"])
np.savez(data/"aircraft.npz", xtr=x[[manifest[k] for k in tr]],ytr=ytr,
         xte=x[[manifest[k] for k in te]],yte=yte,names=np.array(names),
         template=np.array("a photo of a {} aircraft."))
print("class counts",len(names),len(tr),len(te), np.bincount(ytr).min(),np.bincount(ytr).max())
print("pixel overlaps",len({pixels[k] for k in tr}&{pixels[k] for k in te}))

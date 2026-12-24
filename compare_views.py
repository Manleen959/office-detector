"""Optional comparison on validation only. The checkpoint never changes."""
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from src.dataset import CLASSES, OfficeDataset, letterbox
from predict import Predictor,restore
from evaluate import iou,HEADER


def averaged(model,x):
    """Average scores and boxes after inverting square symmetries."""
    views=[x.rot90(k,(-2,-1)) for k in range(4)]
    logits,boxes=model(torch.stack(views+[v.flip(-1) for v in views]))
    recovered=[]
    for j,(cx,cy,w,h) in enumerate(boxes):
        if j>=4:
            cx=1-cx
        for _ in range(j%4):
            cx,cy,w,h=1-cy,cx,h,w
        recovered.append(torch.stack((cx,cy,w,h)))
    return logits.mean(0),torch.stack(recovered).mean(0)


@torch.inference_mode()
def measure(checkpoint):
    predictor=Predictor(checkpoint)
    ds=OfficeDataset('val')
    totals=[[],[]]
    for row in ds.rows:
        with Image.open(ds.root/'images'/row['filename']) as image:
            x=TF.normalize(TF.to_tensor(letterbox(image)[0]),*predictor.stats)
            truth=[int(row[k]) for k in HEADER[2:]]
            direct=tuple(t[0] for t in predictor.model(x[None]))
            for i,(scores,box) in enumerate([direct,averaged(predictor.model,x)]):
                good=CLASSES[scores.argmax()]==row['label']
                overlap=iou(restore(box.tolist(),*image.size),truth)
                totals[i].append([good,overlap,good and overlap>=.5])
    for mode,rows in zip(['direct','eight'],totals):
        print(mode, 'class, IoU, detection',torch.tensor(rows).mean(0).tolist())


if __name__=='__main__':
    measure(Path('checkpoints/augmented.pt'))

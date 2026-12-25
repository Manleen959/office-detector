"""Measure the CPU predictions in original pixels on a complete split."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from predict import Predictor, DEFAULT, HEADER
from src.dataset import CLASSES, OfficeDataset


def iou(a,b):
    l,t,r,d = a
    x,y,u,v = b
    area = max(0,min(r,u)-max(l,x))*max(0,min(d,v)-max(t,y))
    return area/((r-l)*(d-t)+(u-x)*(v-y)-area)


def examples(rows, out, root):
    # Compare one stronger and one weaker example for each class.
    fig,axes = plt.subplots(4,2,figsize=(11,14),facecolor="#f3f7f6")
    fig.subplots_adjust(top=.91,bottom=.02,left=.03,right=.97,hspace=.32,wspace=.1)
    fig.text(.045,.96,"What did the detector find?",size=21,color="#12393c",weight="bold")
    fig.text(.045,.93,"Green = labelled box     /     Orange dashed = model prediction",size=13,color="#12393c")
    for j,label in enumerate(CLASSES):
        group=sorted([r for r in rows if r["actual"]==label],
                     key=lambda r:(r["detected"],r["iou"]))
        for ax,row in zip(axes[j],[group[-1],group[0]]):
            with Image.open(root/"images"/row["filename"]) as im:
                ax.imshow(im)
            for key,color,style in [("truth","#77ff9e","-"),("box","#ff9f32","--")]:
                x,y,r,b=row[key]
                ax.add_patch(Rectangle((x,y),r-x,b-y,fill=False,lw=2.6,ec=color,ls=style))
            ax.set_axis_off()
            ax.set_title(f'{row["filename"]}    /    {row["prediction"]}    /    IoU {row["iou"]:.2f}',size=11,color="#12393c")
            row["example"]=1
    fig.savefig(out/"examples.jpg",dpi=145)
    plt.close(fig)


def evaluate(split, checkpoint, root, output):
    ds=OfficeDataset(split,root=root)
    predictor=Predictor(checkpoint)
    output.mkdir(parents=True,exist_ok=True)
    counts=np.zeros((4,4),dtype=int)
    rows=[]
    for ann in ds.rows:
        filename=ann["filename"]
        label=ann["label"]
        guess,box=predictor(root/"images"/filename)
        truth=tuple(int(ann[k]) for k in HEADER[2:])
        overlap=iou(box,truth)
        counts[CLASSES.index(label),CLASSES.index(guess)] += 1
        rows.append(dict(filename=filename,actual=label,prediction=guess,
                         truth=truth,box=box,iou=overlap,
                         detected=int(label==guess and overlap>=.5),example=0))
    examples(rows,output,root)
    with (output/"predictions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(HEADER)
        w.writerows((r["filename"],r["prediction"],*r["box"]) for r in rows)
    with (output/"details.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    n=len(rows)
    report=dict(split=split,photos=n,accuracy=float(counts.trace()/n),
                mean_iou=float(np.mean([r["iou"] for r in rows])),
                detection_accuracy=sum(r["detected"] for r in rows)/n,
                class_order=CLASSES,confusion_true_rows=counts.tolist())
    print(json.dumps(report,indent=2))
    (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("val","test"),default="test")
    p.add_argument("--checkpoint",type=Path,default=DEFAULT)
    p.add_argument("--root",type=Path,default=Path("data"))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    evaluate(args.split,args.checkpoint,args.root,args.output or Path("outputs")/args.split)

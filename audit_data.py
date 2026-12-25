"""Validate the submission archive and generate an optional 40% public subset."""
import csv
from pathlib import Path
from collections import Counter
from PIL import Image
import hashlib
import zipfile

root = Path('data')
rows = list(csv.DictReader((root/'annotations.csv').open()))
parts = list(csv.DictReader((root/'splits.csv').open()))
credits = list(csv.DictReader((root/'credits.csv').open()))
names = {r['filename'] for r in rows}
assert len(names)==len(rows)==len(parts)
assert names=={p.name for p in (root/'images').glob('*')}=={r['filename'] for r in parts}
assert {r['filename'] for r in credits}=={n for n in names if n.startswith('photo_')}
assert len({r['original'] for r in credits})==len(credits)
hashes=set()
for r in rows:
    with Image.open(root/'images'/r['filename']) as im:
        assert max(im.size)==640 and im.format=='JPEG'
        hashes.add(hashlib.sha256(im.tobytes()).digest())
        x,y,u,v=[int(r[k]) for k in ('xmin','ymin','xmax','ymax')]
        assert 0<=x<u<=im.width and 0<=y<v<=im.height
assert len(hashes)==len(names)
print('Unique, readable single-box JPEGs',len(names))
# Optional smaller cohort. Keep each original desk session together.
subset = {n for n in names if not n.startswith('photo_')}
extra = [0,4,8,455,458,719, 9,16,20,36,51,211, 838,842,845,876,891,894, 247,255,287,305,346,606]
subset.update('photo_%04d.jpg'%i for i in extra)
assert subset<=names
val = {'photo_%04d.jpg'%i for i in (458,719,36,51,845,876,287,346)}
if __name__=='__main__':
    import io
    with zipfile.ZipFile('desk-64.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for n in sorted(subset):
            z.write(root/'images'/n)
        for name,table in [('annotations',rows),('credits',credits),('splits',parts)]:
            buf=io.StringIO()
            writer=csv.DictWriter(buf,fieldnames=table[0])
            writer.writeheader()
            for r in table:
                f=r['filename']
                if f not in subset:continue
                if name=='splits':
                    desk1=not f.startswith('photo_') and int(f[-7:-4])<=5
                    r=dict(filename=f,split='test' if desk1 else 'val' if f in val else 'train')
                writer.writerow(r)
            z.writestr('data/'+name+'.csv',buf.getvalue())
        note='Optional subset with 40 phone photos, 18 Open Images and 6 LVIS. Both desk sessions are kept intact. S01 was used in earlier project work, so it is not fresh. This subset has no associated checkpoint. Recalculate stats and retrain before use.\n\n'
        z.writestr('SOURCES.md',note+Path('SOURCES.md').read_text().replace('389 photos','18 photos').replace('19 pre-labelled','6 pre-labelled'))

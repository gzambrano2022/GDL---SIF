import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageChops
from download_training_data import locate

ROOT = Path(__file__).resolve().parents[1]
PROMPT = 'photorealistic photo, natural contact shadow, ambient occlusion, realistic cast shadow, matching scene lighting, seamless integration'
DIRS = dict(source='shadowfree_imgs', target='shadow_imgs', object_mask='object_masks', shadow_mask='shadow_masks')


def read_ids(path):
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def find_image(folder, name):
    for ext in ('', '.jpg', '.png', '.jpeg', '.JPG', '.PNG'):
        path = folder / (name if not ext else Path(name).stem + ext)
        if path.is_file():
            return path
    raise FileNotFoundError(f'{folder}/{name}')


def official_rows(root):
    root = locate(root)
    if root is None:
        raise FileNotFoundError('No se encontró DESOBAv2 extraído.')
    for split in ('train', 'test'):
        for name in read_ids(root / f'{split}.txt'):
            try:
                paths = {k: find_image(root / folder, name) for k, folder in DIRS.items()}
            except FileNotFoundError as e:
                print('Omitido:', e)
                continue
            # Agrupa variantes del mismo objetivo, incluso si sus nombres difieren.
            with Image.open(paths['target']) as im:
                im = im.convert('RGB')
                group = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            yield dict(id=Path(name).stem, group=group, split=split, **paths)


def manifest_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if not row.get('group') or row.get('split') not in ('train', 'test'):
                raise ValueError('CSV requiere group y split (train o test).')
            yield dict(id=row['id'], group=row['group'], split=row['split'],
                       **{k: (path.parent / row[k]).resolve() for k in DIRS})


def binary(im):
    return im.convert('L').point(lambda v: 255 if v > 127 else 0)


def dilate(im, radius):
    return im.filter(ImageFilter.MaxFilter(2 * radius + 1)) if radius else im


def prepare(row, size):
    images = {}
    for key in DIRS:
        with Image.open(row[key]) as im:
            images[key] = binary(im) if key.endswith('mask') else im.convert('RGB')
    source, target, obj, shadow = (images[k] for k in DIRS)
    if len({im.size for im in images.values()}) != 1:
        raise ValueError('Imágenes no alineadas o con dimensiones distintas')
    if not obj.getbbox() or not shadow.getbbox():
        raise ValueError('Máscara vacía')
    # ROI alrededor del objeto y sombra; no se corta la sombra al borde.
    l, t, r, b = ImageChops.lighter(obj, shadow).getbbox()
    w, h = source.size
    side = min(max(w, h), max(64, int(max(r-l, b-t)*1.55)))
    side = max(side, r-l, b-t)
    x = max(0, min((l+r-side)//2, w-side))
    y = max(0, min((t+b-side)//2, h-side))
    # Si la imagen es muy panorámica, preservar la ROI rectangular en vez de recortar el objeto.
    roi = (x, y, min(x+side, w), min(y+side, h))
    def transform(im, mask=False):
        im = im.crop(roi)
        scale = min(size/im.width, size/im.height)
        new = (max(1, round(im.width*scale)), max(1, round(im.height*scale)))
        im = im.resize(new, Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
        if new == (size, size):
            return im
        if mask:
            canvas = Image.new('L', (size,size), 0)
            canvas.paste(im, ((size-new[0])//2, (size-new[1])//2))
            return canvas
        ar = np.asarray(im)
        a, b = size-new[1], size-new[0]
        return Image.fromarray(np.pad(ar, ((a//2,a-a//2),(b//2,b-b//2),(0,0)), mode='edge'))
    source, target = transform(source), transform(target)
    obj, shadow = transform(obj, True), transform(shadow, True)
    shadow = ImageChops.subtract(shadow, obj)
    if not shadow.getbbox():
        raise ValueError('Sombra fuera del objeto vacía')
    # Máscara editable más ancha que la sombra real: conserva el producto.
    mask = ImageChops.subtract(ImageChops.lighter(dilate(shadow, max(4, size//32)),
                                                   dilate(obj, max(3, size//64))), obj)
    if np.mean(np.asarray(mask)>0) > .85:
        raise ValueError('Máscara editable excesiva')
    return dict(source=source, target=target, mask=mask, shadow_mask=shadow, object_mask=obj)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, default=ROOT/'data/training/raw/desobav2')
    p.add_argument('--manifest', type=Path, help='CSV genérico para otro dataset alineado')
    p.add_argument('--output', type=Path, default=ROOT/'data/training/prepared/desobav2')
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--max-train', type=int, default=1000)
    p.add_argument('--max-val', type=int, default=100)
    p.add_argument('--max-test', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.size < 128 or a.size % 8 or min(a.max_train,a.max_val,a.max_test)<1:
        p.error('Resolución múltiplo de 8, >=128; límites positivos.')
    rows = list(manifest_rows(a.manifest) if a.manifest else official_rows(a.raw))
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    test_groups = {r['group'] for r in rows if r['split']=='test'}
    train_groups = sorted({r['group'] for r in rows if r['split']=='train'} - test_groups)
    rng.shuffle(train_groups)
    if len(train_groups)<2 or not test_groups:
        raise ValueError('Se necesitan al menos dos grupos train y uno test.')
    val_groups = set(train_groups[:max(1, round(len(train_groups)*.1))])
    limits = dict(train=a.max_train, val=a.max_val, test=a.max_test)
    counts = dict.fromkeys(limits, 0)
    manifests = {s: [] for s in limits}
    for row in rows:
        if row['split']=='train' and row['group'] in test_groups:
            continue
        split = 'val' if row['split']=='train' and row['group'] in val_groups else row['split']
        if counts[split] >= limits[split]:
            continue
        try:
            imgs = prepare(row, a.size)
        except (ValueError, OSError) as e:
            print('Omitido:', row['id'], e)
            continue
        dest = a.output/split/f'{counts[split]:06d}'
        dest.mkdir(parents=True, exist_ok=True)
        record = dict(id=row['id'], group=row['group'], prompt=PROMPT)
        for key, im in imgs.items():
            path = dest/f'{key}.png'
            im.save(path)
            record[key] = str(path.relative_to(a.output))
        manifests[split].append(record)
        counts[split] += 1
        if counts == limits:
            break
    if not all(counts.values()):
        raise RuntimeError(f'Split vacío: {counts}')
    for split, records in manifests.items():
        (a.output/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (a.output/'dataset_info.json').write_text(json.dumps(dict(counts=counts,size=a.size,seed=a.seed,
       source=str(a.manifest or a.raw), mask='shadow-derived, dilated, object protected'), indent=2))
    print('Preparado:', counts, a.output)


if __name__ == '__main__':
    main()

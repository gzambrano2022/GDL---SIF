import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from train_lora import ROOT, MODEL


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'data/training/prepared/desobav2')
    p.add_argument('--lora',type=Path,default=ROOT/'weights/shadow_lora/best/pytorch_lora_weights.safetensors')
    p.add_argument('--output',type=Path,default=ROOT/'data/training/eval/desobav2')
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--strength',type=float,default=.30)
    p.add_argument('--scale',type=float,default=.8)
    p.add_argument('--steps',type=int,default=25)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--model',default=MODEL)
    a=p.parse_args()
    if a.limit<1 or a.steps<1 or not 0<a.strength<=1: p.error('Parámetros inválidos')
    if not a.lora.is_file(): raise FileNotFoundError(a.lora)
    if not torch.cuda.is_available(): raise RuntimeError('Se requiere CUDA')
    from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
    pipe=StableDiffusionInpaintPipeline.from_pretrained(a.model,torch_dtype=torch.float16,
             safety_checker=None,requires_safety_checker=False)
    pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(str(a.lora.parent),weight_name=a.lora.name,adapter_name='sombras')
    pipe.set_adapters(['sombras'],adapter_weights=[a.scale]); pipe.enable_model_cpu_offload()
    rows=[json.loads(x) for x in (a.data/'test.jsonl').read_text().splitlines() if x.strip()][:a.limit]
    a.output.mkdir(parents=True,exist_ok=True)
    def read(row,key,mode):
        with Image.open(a.data/row[key]) as im: return im.convert(mode)
    def arr(im): return np.asarray(im,dtype=np.float32)/255
    records=[]
    for i,row in enumerate(rows):
        source,target,mask,shadow,obj=(read(row,k,'RGB' if k in ('source','target') else 'L') for k in ('source','target','mask','shadow_mask','object_mask'))
        folder=a.output/f'{i:04d}'; folder.mkdir(exist_ok=True)
        outputs=[]
        for label in ('baseline','lora'):
            if label=='baseline': pipe.disable_lora()
            else: pipe.enable_lora()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
            image=pipe(prompt=row['prompt'],negative_prompt='floating object, distorted, blurry, extra objects',
                       image=source,mask_image=mask,strength=a.strength,guidance_scale=7.,num_inference_steps=a.steps,
                       generator=torch.Generator('cpu').manual_seed(a.seed)).images[0]
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            # Mismo criterio de preservación fuera de máscara para ambas ramas.
            image=Image.composite(image,source,mask)
            diff=arr(image)-arr(target); sm=np.asarray(shadow)>127; ob=np.asarray(obj)>127
            records.append(dict(id=row['id'],mode=label,shadow_mae=float(np.abs(diff[sm]).mean()),
                                shadow_rmse=float(np.sqrt(np.square(diff[sm]).mean())),
                                object_mae_vs_input=float(np.abs((arr(image)-arr(source))[ob]).mean()),
                                full_mae=float(np.abs(diff).mean()),seconds=elapsed,peak_vram_gib=torch.cuda.max_memory_allocated()/1024**3))
            image.save(folder/f'{label}.png'); outputs.append(image)
        for key,im in [('source',source),('target',target),('mask',mask)]: im.save(folder/f'{key}.png')
        tiles=[source,mask.convert('RGB'),*outputs,target]; labels=['Input','Editable mask','Base','LoRA','Target']
        sheet=Image.new('RGB',(tiles[0].width*len(tiles),tiles[0].height+30),'white'); draw=ImageDraw.Draw(sheet)
        for j,(im,label) in enumerate(zip(tiles,labels)):
            x=j*im.width; sheet.paste(im,(x,30)); draw.text((x+8,8),label,fill='black')
        sheet.save(folder/'comparison.jpg')
    if not records: raise RuntimeError('Test vacío.')
    with (a.output/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    keys=['shadow_mae','shadow_rmse','object_mae_vs_input','full_mae','seconds','peak_vram_gib']
    summary={m:{k:float(np.mean([r[k] for r in records if r['mode']==m])) for k in keys} for m in ('baseline','lora')}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()

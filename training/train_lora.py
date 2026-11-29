import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'stable-diffusion-v1-5/stable-diffusion-inpainting'


class ShadowDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.root = Path(root)
        self.rows = [json.loads(x) for x in (self.root/f'{split}.jsonl').read_text().splitlines() if x.strip()]
        self.augment = augment
        if not self.rows:
            raise ValueError(f'Split vacío: {split}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        flip = self.augment and random.random() < .5
        def read(key, rgb):
            with Image.open(self.root/row[key]) as im:
                im = im.convert('RGB' if rgb else 'L')
                if flip:
                    im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                arr = torch.from_numpy(np.array(im, dtype=np.float32))
            return arr.permute(2,0,1)/127.5-1 if rgb else (arr[None]>127).float()
        return dict(source=read('source', True), target=read('target', True), mask=read('mask', False),
                    shadow=read('shadow_mask', False), prompt=row['prompt'])


def noise_loss(batch, vae, text_encoder, tokenizer, unet, scheduler, device, dtype, generator=None, shadow_weight=4.):
    source = batch['source'].to(device=device, dtype=dtype)
    target = batch['target'].to(device=device, dtype=dtype)
    mask = batch['mask'].to(device=device, dtype=dtype)
    with torch.no_grad():
        # El objetivo es la foto con sombra; la condición proviene de la composición sin sombra.
        z = vae.encode(target).latent_dist.sample(generator=generator) * vae.config.scaling_factor
        masked = vae.encode(source*(1-mask)).latent_dist.sample(generator=generator) * vae.config.scaling_factor
        tokens = tokenizer(batch['prompt'], padding='max_length', truncation=True,
                           max_length=tokenizer.model_max_length, return_tensors='pt').input_ids.to(device)
        text = text_encoder(tokens)[0]
        noise = torch.randn(z.shape, device=device, dtype=z.dtype, generator=generator)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (z.shape[0],), device=device, generator=generator)
        noisy = scheduler.add_noise(z, noise, t)
        mask_z = F.interpolate(mask, size=z.shape[-2:], mode='nearest')
        shadow_z = F.adaptive_max_pool2d(batch['shadow'].to(device=device, dtype=torch.float32), z.shape[-2:])
        model_input = torch.cat([noisy, mask_z, masked], dim=1)
        if scheduler.config.prediction_type == 'epsilon':
            expected = noise
        elif scheduler.config.prediction_type == 'v_prediction':
            expected = scheduler.get_velocity(z, noise, t)
        else:
            raise ValueError(scheduler.config.prediction_type)
    prediction = unet(model_input, t, encoder_hidden_states=text).sample
    error = (prediction.float()-expected.float()).square()
    weight = 1. + 1. * mask_z.float() + shadow_weight * shadow_z
    return (error*weight).sum()/(weight.sum()*error.shape[1])


def save_adapter(unet, output):
    from diffusers import StableDiffusionInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    output.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu() for k,v in get_peft_model_state_dict(unet).items()}
    StableDiffusionInpaintPipeline.save_lora_weights(str(output), unet_lora_layers=convert_state_dict_to_diffusers(state),
                                                    safe_serialization=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT/'data/training/prepared/desobav2')
    p.add_argument('--output', type=Path, default=ROOT/'weights/shadow_lora')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--shadow-weight', type=float, default=4.)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--val-batches', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--precision', choices=['auto','fp16','bf16','fp32'], default='auto')
    p.add_argument('--optimizer', choices=['8bit','adamw'], default='8bit')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--init-lora', type=Path, help='Inicia otra corrida desde pesos previos; no restaura optimizador.')
    a = p.parse_args()
    if min(a.steps,a.batch_size,a.accumulation,a.rank,a.eval_every,a.val_batches)<1 or a.lr<=0 or a.shadow_weight<0:
        p.error('Hiperparámetros inválidos.')
    if not torch.cuda.is_available():
        raise RuntimeError('Se requiere GPU CUDA. Activa GPU en Colab.')
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionInpaintPipeline
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft import LoraConfig, set_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer
    from tqdm.auto import tqdm
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device('cuda')
    prec = ('bf16' if torch.cuda.is_bf16_supported() else 'fp16') if a.precision=='auto' else a.precision
    dtype = dict(fp16=torch.float16,bf16=torch.bfloat16,fp32=torch.float32)[prec]
    if prec=='bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU sin BF16; usa --precision fp16.')
    # No se carga el pipeline completo: VAE y CLIP se congelan.
    tokenizer = CLIPTokenizer.from_pretrained(a.model, subfolder='tokenizer')
    text = CLIPTextModel.from_pretrained(a.model, subfolder='text_encoder', torch_dtype=dtype).to(device).eval()
    vae = AutoencoderKL.from_pretrained(a.model, subfolder='vae', torch_dtype=dtype).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(a.model, subfolder='unet', torch_dtype=dtype).to(device)
    scheduler = DDPMScheduler.from_pretrained(a.model, subfolder='scheduler')
    if unet.config.in_channels != 9:
        raise RuntimeError('El modelo no es una U-Net Inpainting de 9 canales.')
    for module in (vae,text,unet):
        module.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=a.rank,lora_alpha=a.rank,init_lora_weights='gaussian',
                                target_modules=['to_q','to_k','to_v','to_out.0']))
    if a.init_lora:
        path = a.init_lora.resolve()
        state, _ = StableDiffusionInpaintPipeline.lora_state_dict(str(path.parent),weight_name=path.name)
        state = {k.removeprefix('unet.'):v for k,v in state.items() if k.startswith('unet.')}
        if not state:
            raise RuntimeError('No hay pesos U-Net en el adaptador.')
        result = set_peft_model_state_dict(unet,convert_unet_state_dict_to_peft(state),adapter_name='default')
        if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
            raise RuntimeError(f'Adaptador incompatible: {result}')
    unet.enable_gradient_checkpointing()
    params = [x for x in unet.parameters() if x.requires_grad]
    for x in params:
        x.data = x.data.float()
    if a.optimizer=='8bit':
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params,lr=a.lr)
    else:
        opt = torch.optim.AdamW(params,lr=a.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=prec=='fp16')
    train = DataLoader(ShadowDataset(a.data,'train',True),batch_size=a.batch_size,shuffle=True,
                       num_workers=a.workers,pin_memory=True,generator=torch.Generator().manual_seed(a.seed))
    val = DataLoader(ShadowDataset(a.data,'val'),batch_size=a.batch_size,shuffle=False,num_workers=0)
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'metrics.csv').exists():
        raise FileExistsError('Usa otra carpeta --output para no sobreescribir la corrida anterior.')
    config = vars(a).copy(); config.update(precision_used=prec,trainable=sum(x.numel() for x in params),
                                          total_unet=sum(x.numel() for x in unet.parameters()),gpu=torch.cuda.get_device_name())
    (a.output/'config.json').write_text(json.dumps(config,indent=2,default=str))
    print(config)
    def validate():
        unet.eval()
        g = torch.Generator(device=device).manual_seed(a.seed+999)
        losses=[]
        with torch.no_grad():
            for i,b in enumerate(val):
                if i>=a.val_batches: break
                with torch.autocast('cuda',dtype=dtype,enabled=prec!='fp32'):
                    v=noise_loss(b,vae,text,tokenizer,unet,scheduler,device,dtype,g,a.shadow_weight)
                losses.append(float(v))
        unet.train()
        return float(np.mean(losses))
    def batches():
        while True:
            yield from train
    iterator=iter(batches())
    initial=validate()
    best=float('inf')
    if not math.isfinite(initial): raise RuntimeError('Loss inicial no finita.')
    torch.cuda.reset_peak_memory_stats()
    with (a.output/'metrics.csv').open('w',newline='') as f:
        log=csv.writer(f); log.writerow(['step','train_loss','val_loss','peak_vram_gib']); log.writerow([0,'',initial,'']); f.flush()
        bar=tqdm(range(1,a.steps+1))
        for step in bar:
            unet.train(); opt.zero_grad(set_to_none=True); losses=[]
            for _ in range(a.accumulation):
                batch=next(iterator)
                with torch.autocast('cuda',dtype=dtype,enabled=prec!='fp32'):
                    loss=noise_loss(batch,vae,text,tokenizer,unet,scheduler,device,dtype,shadow_weight=a.shadow_weight)
                if not torch.isfinite(loss): raise RuntimeError(f'Loss no finita en paso {step}.')
                scaler.scale(loss/a.accumulation).backward(); losses.append(float(loss.detach()))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.)
            scaler.step(opt); scaler.update()
            avg=float(np.mean(losses)); v=''
            if step%a.eval_every==0 or step==a.steps:
                v=validate()
                if not math.isfinite(v): raise RuntimeError('Loss de validación no finita.')
                save_adapter(unet,a.output/'latest')
                if v<best or not (a.output/'best'/'pytorch_lora_weights.safetensors').exists():
                    if v<best: best=v
                    # Best entre checkpoints entrenados; comparar también con step 0.
                    save_adapter(unet,a.output/'best')
                    (a.output/'best'/'validation.json').write_text(json.dumps(dict(step=step,val_loss=v)))
                bar.set_postfix(train=avg,val=v)
            else: bar.set_postfix(train=avg)
            log.writerow([step,avg,v,torch.cuda.max_memory_allocated()/1024**3]); f.flush()
    print('Pesos:',a.output/'best'/'pytorch_lora_weights.safetensors')


if __name__=='__main__':
    main()

import os
import wandb
import torch
import math
import shutil
import argparse
import pandas as pd
import torch.nn.functional as F

from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from monai import transforms
from torch.utils.data import DataLoader
from monai.utils import set_determinism
from torch.amp import GradScaler, autocast
from monai.data.image_reader import NumpyReader
from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler

from mcldm import const
from mcldm import networks
from mcldm import get_dataset_from_pd

# ...
# ...

import warnings
warnings.filterwarnings('ignore')

# ...
# ...

def concat_covariates(_dict):
    VARIABLES = const.CONDITIONING_VARIABLES + [ 'total_intracranial_volume', 'hippocampus_mean_uptake', 'amygdala_mean_uptake', 'apoe4_dose', 'cdr_global' ]
    vals = [ _dict[c] for c in VARIABLES ]
    for _ in range(16 - len(VARIABLES)):
        vals.append(0.0)
    
    t = torch.tensor(vals, dtype=torch.float32)
    _dict['context'] = t.view(2, 8)
    return _dict

# ...
# ...

_original_load = torch.load
def legacy_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_load(*args, **kwargs)
torch.load = legacy_load

# ...
# ...

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_dora', action='store_true')
    parser.add_argument('--use_rslora', action='store_true')
    parser.add_argument('--dataset_csv',  required=True, type=str)
    parser.add_argument('--cache_dir',  required=True, type=str)
    parser.add_argument('--aekl_ckpt',  required=True, type=str)
    parser.add_argument('--diff_ckpt',   default=None, type=str)
    parser.add_argument('--num_workers', default=8,     type=int)
    parser.add_argument('--n_epochs',    default=15,     type=int)
    parser.add_argument('--batch_size',  default=8,    type=int)
    parser.add_argument('--lr',          default=2e-3,  type=float)
    parser.add_argument('--dropout',    required=True,  type=float)
    parser.add_argument('--rank',   required=True,     type=int)
    parser.add_argument('--alpha',   required=True,     type=int)
    args = parser.parse_args()

    approach = 'lora'
    if args.use_dora: approach = 'dora'
    elif args.use_rslora: approach = 'rslora'

    if args.use_rslora:
        raw_new_lr = args.lr / math.sqrt(args.rank)
        args.lr = float(f"{raw_new_lr:.1g}")

    run_name = f"{approach}_r{args.rank}_a{args.alpha}_lr_{args.lr}_ep_{args.n_epochs}"
    output_dir = os.path.join('runs', run_name)
    os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(args.cache_dir):
        shutil.rmtree(args.cache_dir)
    os.makedirs(args.cache_dir, exist_ok=True)

    run = wandb.init(
        project=f'MCLDM_LoRA',
        name=run_name,
        tags=['LDM', 'LoRA', 'Full'],
        settings=wandb.Settings(x_disable_stats=True, x_disable_meta=True),
        config={
            'lr': args.lr,
            'n_epochs': args.n_epochs,
            'approach': approach,
            'rank': args.rank,
            'alpha': args.alpha,
            'dropout': args.dropout,
            'num_covariates': 13
        }
    )

    wandb.define_metric("epoch", hidden=True) 
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("valid/*", step_metric="epoch")

    # ...
    # ...

    set_determinism(0)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    npz_reader = NumpyReader(npz_keys=['data'])

    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys=['latent_path'], names=['latent']),
        transforms.LoadImageD(keys=['latent'], reader=npz_reader),
        transforms.EnsureChannelFirstD(keys=['latent'], channel_dim=0),
        transforms.DivisiblePadD(keys=['latent'], k=4, mode='constant'),
        transforms.Lambda(concat_covariates)
    ])

    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[ dataset_df.split == 'train' ]
    valid_df = dataset_df[ dataset_df.split == 'valid' ]
    trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)
    validset = get_dataset_from_pd(valid_df, transforms_fn, args.cache_dir)

    train_loader = DataLoader(
        dataset=trainset,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=True,
        persistent_workers=True,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        dataset=validset,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=False,
        persistent_workers=True,
        pin_memory=True
    )

    # ...
    # ...
    
    autoencoder = networks.init_autoencoder(args.aekl_ckpt).to(DEVICE)
    diffusion = networks.init_latent_diffusion(8, args.diff_ckpt).to(DEVICE)

    lora_config = LoraConfig(
        use_dora=args.use_dora,
        use_rslora=args.use_rslora,
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["to_k", "to_v", "to_q", "to_out.0"],
        lora_dropout=args.dropout,
        bias="none",
        init_lora_weights='gaussian'
    )

    diffusion = get_peft_model(diffusion, lora_config)
    diffusion.print_trainable_parameters()

    # ...
    # ...
    
    scheduler = DDPMScheduler(num_train_timesteps=1000, schedule='scaled_linear_beta', beta_start=0.0015, beta_end=0.0205)
    inferer = DiffusionInferer(scheduler=scheduler)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=args.lr)
    scaler = GradScaler()

    # ...
    # ...
            
    with torch.no_grad():
        with autocast('cuda', enabled=True):
            first_batch = next(iter(train_loader))
            z_batch = first_batch['latent'].to(DEVICE)
            std_val = torch.std(z_batch)
            scale_factor = 1.0 / std_val
            print('Scale Factor calculated:', scale_factor)

    # ...
    # ...
    # ...

    global_counter = {'train': 0, 'valid': 0}
    loaders = {'train': train_loader, 'valid': valid_loader}
    best_valid_loss = float('inf')

    for epoch in range(args.n_epochs):
        epoch_metrics = {'epoch': epoch}

        for mode, loader in loaders.items():
            is_train = (mode == 'train')
            diffusion.train(is_train)
            
            epoch_loss = 0
            pbar = tqdm(loader, desc=f'Epoch {epoch} | {mode}')
            
            for step, batch in enumerate(pbar):
                latents = batch['latent'].to(DEVICE) * scale_factor
                context = batch['context'].to(DEVICE)
                
                with autocast('cuda', enabled=True), torch.set_grad_enabled(is_train):
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(0, scheduler.num_train_timesteps, (latents.shape[0],), device=DEVICE).long()
                    noise_pred = inferer(inputs=latents, diffusion_model=diffusion, noise=noise, timesteps=timesteps, condition=context, mode='crossattn')
                    loss = F.mse_loss(noise.float(), noise_pred.float())

                if is_train:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()

                global_counter[mode] += 1
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            epoch_metrics[f'{mode}/loss'] = avg_loss

            if mode == 'valid' and avg_loss < best_valid_loss:
                best_valid_loss = avg_loss
                torch.save(diffusion.state_dict(), os.path.join(output_dir, 'best_unet.pth'))
                print('New best model saved at epoch', epoch, 'with MSE', best_valid_loss)

        wandb.log(epoch_metrics)
    wandb.finish()
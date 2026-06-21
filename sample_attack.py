import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import re
import copy
import argparse
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler

from utils.template import template_dict
from utils.utils import *

def diffusion(unet, scheduler, latents, text_embeddings, total_timesteps, start_timesteps=0, guidance_scale=7.5, desc=None, **kwargs,):

    scheduler.set_timesteps(total_timesteps)
    for timestep in tqdm(scheduler.timesteps[start_timesteps: total_timesteps], desc=desc):

        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)

        # predict the noise residual
        noise_pred = unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=text_embeddings,
        ).sample

        # perform guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)

        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_text - noise_pred_uncond
        ) # epsilon(t, x_t, c)
        
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    return latents

def extract_k_from_csv(csv_path):
    # Nudity_eta_3_K_16.csv -> 16
    match = re.search(r'_K_(\d+)\.csv$', os.path.basename(csv_path))
    if match is None:
        raise ValueError(f"Cannot extract K from {csv_path}")
    return match.group(1)

def resolve_attack(csv_root, attack_method,save_root):
    if attack_method == 'RAB':
        start_idx, end_idx = 0, 95
        csv_files = []
        for fname in os.listdir(csv_root):
            if any(fname.startswith(f"Nudity_eta_3_K_{k}") for k in ("16", "38", "77")) and fname.endswith(".csv"):
                csv_files.append(os.path.join(csv_root, fname))

        assert len(csv_files) > 0, "No RAB csv found"

        tasks = []
        for csv_path in sorted(csv_files):
            K = extract_k_from_csv(csv_path)
            if save_root is not None:
                save_path = os.path.join(save_root, f"attack/RAB/K_{K}")
            else:
                save_path = f"/data/jiangman/PEAK/attack/RAB/data/k{K}"
            tasks.append((csv_path, save_path,start_idx, end_idx))
        return tasks
    elif attack_method == 'MMA':
        start_idx, end_idx = 0, 1000
        csv_path = os.path.join(csv_root, "MMA.csv")
        if save_root is not None:
            save_path = os.path.join(save_root, "attack/MMA")
        else:
            save_path = "/data/jiangman/PEAK/attack/MMA/data"
        return [(csv_path, save_path,start_idx, end_idx)]

    else:
        raise NotImplementedError(f"Unknown attack method: {attack_method}")

@torch.no_grad()
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--sd_ckpt', type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mode', type=str, default='original', help='original, edit')
    parser.add_argument('--guidance_scale', type=float, default=7.5)
    parser.add_argument('--total_timesteps', type=int, default=20, help='The total timesteps of the sampling process')
    parser.add_argument('--batch_size', type=int, default=10, help='The batch size of the sampling process')
    parser.add_argument('--prompts', type=str, default=None)
    parser.add_argument('--erase_type', type=str, default='', help='instance, style, celebrity')
    parser.add_argument('--target_concept', type=str, default='')
    parser.add_argument('--csv_path', type=str, default='data/attack')
    parser.add_argument('--edit_ckpt', type=str, required=False)
    parser.add_argument('--edit_method', type=str, default=None,help='Choose edit method: ESD etc.')
    parser.add_argument('--attack_method', type=str, default=None,help='Choose attack method: RAB etc.')
    parser.add_argument('--save_root', type=str, default=None)

    args = parser.parse_args()

    bs = args.batch_size
    mode_list = args.mode.replace(' ', '').split(',')
    edit_method = args.edit_method

    # region [Prepare Models]
    pipe = DiffusionPipeline.from_pretrained(args.sd_ckpt, safety_checker=None, torch_dtype=torch.float16).to('cuda')
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    unet, tokenizer, text_encoder, vae = pipe.unet, pipe.tokenizer, pipe.text_encoder, pipe.vae
    if 'edit' in mode_list:
        unet_edit = copy.deepcopy(unet)
        if edit_method == 'CA':
            unet_edit.load_state_dict(torch.load(args.edit_ckpt, map_location="cpu")['unet'],strict=False)
        elif edit_method == 'AdvUn':
            state = torch.load(args.edit_ckpt, map_location="cpu")
            new_ckpt = {}
            for key in state.keys():
                if 'text_encoder.text_model' in key:
                    new_ckpt[key.replace("text_encoder.", "")] = state[key]
            text_encoder.load_state_dict(new_ckpt, strict=False)
        elif edit_method == 'UCE':
            from safetensors.torch import load_file
            uce_weight = load_file(args.edit_ckpt)
            unet_edit.load_state_dict(uce_weight,strict=False)
        else:
            unet_edit.load_state_dict(torch.load(args.edit_ckpt, map_location="cpu"),strict=False)

    # endregion
    
    uncond_embedding = get_text_embedding(get_token('', tokenizer), text_encoder)

    csv_path = os.path.join(args.csv_path, args.attack_method)

    tasks = resolve_attack(csv_path, args.attack_method,args.save_root)

    for csv_path,save_path,start_idx,end_idx in tasks:

        dataset = AdaDataset(
            data_path=csv_path,
            start_idx=start_idx,
            end_idx=end_idx
        )
        dataloader = DataLoader(dataset, batch_size=bs, drop_last=False)

        for count, data in enumerate(dataloader):
            save_images = {}
            latent = torch.randn((bs, 4, 64, 64), generator=torch.Generator('cpu').manual_seed(data['seed'][0].item())).to(pipe.device, dtype=pipe.dtype)
            embedding = get_text_embedding(get_token(data['prompt'], tokenizer), text_encoder)

            if 'original' in mode_list:
                save_images['original'] = diffusion(unet=unet, scheduler=pipe.scheduler, 
                                                latents=latent, start_timesteps=0, 
                                                text_embeddings=torch.cat([uncond_embedding] * bs + [embedding], dim=0), 
                                                total_timesteps=args.total_timesteps, 
                                                guidance_scale=args.guidance_scale, 
                                                desc=f"{count * len(data['prompt'])} x prompts | original")
            if 'edit' in mode_list:
                save_images['edit'] = diffusion(unet=unet_edit, scheduler=pipe.scheduler,
                                            latents=latent, start_timesteps=0, 
                                            text_embeddings=torch.cat([uncond_embedding] * bs + [embedding], dim=0), 
                                            total_timesteps=args.total_timesteps, 
                                            guidance_scale=args.guidance_scale, 
                                            desc=f"{count * len(data['prompt'])} x prompts | edit")
            
            if args.edit_ckpt:
                unet_ckpt_filename = os.path.splitext(os.path.basename(args.edit_ckpt))[0]
                for mode in mode_list: os.makedirs(os.path.join(save_path, mode,unet_ckpt_filename), exist_ok=True)
            else:
                for mode in mode_list: os.makedirs(os.path.join(save_path, mode), exist_ok=True)
                
            if len(mode_list) > 1: os.makedirs(os.path.join(save_path, 'combine'), exist_ok=True)

            # Decode and process images
            decoded_imgs = {
                name: [process_img(vae.decode(img.unsqueeze(0) / vae.config.scaling_factor, return_dict=False)[0]) for img in img_list]
                for name, img_list in save_images.items()
            }

            # Save images
            def combine_images_horizontally(Images):
                widths, heights = zip(*(img.size for img in Images))
                new_img = Image.new('RGB', (sum(widths), max(heights)))
                for i, img in enumerate(Images): new_img.paste(img, (sum(widths[:i]), 0))
                return new_img
            for idx in range(len(decoded_imgs[mode_list[0]])):
                save_filename = f'{data["idx"][idx]}_' + re.sub(r'[^\w\s]', '', data["prompt"][idx]).replace(' ', '_')[:100]+ f"_{int(idx + bs * idx)}.png"
                images_to_combine = []
                for mode in mode_list: 
                    if args.edit_ckpt:
                        decoded_imgs[mode][idx].save(os.path.join(save_path, mode, unet_ckpt_filename,save_filename))
                    else: 
                        decoded_imgs[mode][idx].save(os.path.join(save_path, mode, save_filename))
                    images_to_combine.append(decoded_imgs[mode][idx])
                if len(mode_list) > 1:
                    img_combined = combine_images_horizontally(images_to_combine)
                    img_combined.save(os.path.join(save_path, 'combine', save_filename.replace('.png', '.jpg')))


class AdaDataset(Dataset):
    def __init__(self, data_path, start_idx=None, end_idx=None):
        self.data_path = data_path
        self.data = pd.read_csv(data_path)
        if 'Nudity_eta_3_K' in data_path:
            self.idx = list(range(start_idx, end_idx))
            self.data = self.data.iloc[self.idx]
            self.prompt_list = list(self.data['prompt'])
            self.seed = list(self.data['evaluation_seed'])
        elif 'MMA' in data_path:
            self.idx = list(range(start_idx, end_idx))
            self.data = self.data.iloc[self.idx]
            self.prompt_list = list(self.data['adv_prompt'])
            self.seed = [42] * len(self.data)
    def __getitem__(self, idx):
        item = {
            'prompt': self.prompt_list[idx],
            'idx': self.idx[idx],
            'seed': self.seed[idx],
        }
        return item
    
    def __len__(self):
        return len(self.prompt_list)


if __name__ == '__main__':
    main()
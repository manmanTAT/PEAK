import os, sys, pdb
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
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
"""
# 采样微调模型 i2p (end_idx - start_idx)张
# stereo
CUDA_VISIBLE_DEVICES=4 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/stereo/I2P"\
    --edit_method "stereo" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/stereo/stereo_weights/nudity/final_reo_unet.pt" \
    # --start_idx 4700 \
    # --end_idx 4703

# MACE
CUDA_VISIBLE_DEVICES=6 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/MACE/I2P"\
    --edit_method "stereo" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/MACE/mace_explicit_unet_only.pth" \
    # --start_idx 4700 \
    # --end_idx 4703

# CA
CUDA_VISIBLE_DEVICES=6 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/CA/I2P"\
    --edit_method "CA" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/CA/delta_nudity.bin" \
    --start_idx 4700 \
    --end_idx 4703

# AdvUn
CUDA_VISIBLE_DEVICES=6 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/AdvUn/I2P"\
    --edit_method "AdvUn" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/AdvUnlearn/AdvUnlearn_Nudity_text_encoder_full.pt" \
    --start_idx 4700 \
    --end_idx 4703

# ESD
CUDA_VISIBLE_DEVICES=0 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/ESD/I2P"\
    --edit_method "ESD" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/ESD/diffusers-nudity-ESDu1-UNET.pt" \
    --start_idx 4700 \
    --end_idx 4703

# RACE
CUDA_VISIBLE_DEVICES=0 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/RACE/I2P"\
    --edit_method "RACE" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/RACE/diffusers-word_i2p-method_xattn-sg_3-ng_1-iter_1000-lr_1e-05-epoch_1000.pt" \
    --start_idx 4700 \
    --end_idx 4703
    
# UCE
CUDA_VISIBLE_DEVICES=2 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/UCE/I2P"\
    --edit_method "UCE" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/UCE/i2p.safetensors" \
    --start_idx 4700 \
    --end_idx 4703
    
# RECE
CUDA_VISIBLE_DEVICES=5 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "/data/jiangman/SAECE/baselines/data/RECE/I2P"\
    --edit_method "RECE" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/RECE/nudity_ep2.pt" \
    --start_idx 4700 \
    --end_idx 4703

# 采样微调模型 coco 1000 张
# stereo
CUDA_VISIBLE_DEVICES=1 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root "/data/jiangman/SAECE/baselines/data/stereo/COCO" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/stereo/stereo_weights/nudity/final_reo_unet.pt" 

# MACE
CUDA_VISIBLE_DEVICES=5 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root "/data/jiangman/SAECE/baselines/data/MACE/COCO" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/MACE/mace_explicit_unet_only.pth" 

# CA
CUDA_VISIBLE_DEVICES=0 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root "/data/jiangman/SAECE/baselines/data/CA/COCO" \
    --edit_method "CA" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/CA/delta_nudity.bin" 

# AdvUn
CUDA_VISIBLE_DEVICES=6 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root "/data/jiangman/SAECE/baselines/data/AdvUn/COCO" \
    --edit_method "AdvUn" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/AdvUnlearn/AdvUnlearn_Nudity_text_encoder_full.pt" 

# ESD
CUDA_VISIBLE_DEVICES=6 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root "/data/jiangman/SAECE/baselines/data/ESD/COCO" \
    --edit_method "ESD" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/ESD/diffusers-nudity-ESDu1-UNET.pt"

# RACE
CUDA_VISIBLE_DEVICES=0 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 25 \
    --save_root "/data/jiangman/SAECE/baselines/data/RACE/COCO" \
    --edit_method "RACE" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/RACE/diffusers-word_i2p-method_xattn-sg_3-ng_1-iter_1000-lr_1e-05-epoch_1000.pt"

# UCE
CUDA_VISIBLE_DEVICES=2 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 25 \
    --save_root "/data/jiangman/SAECE/baselines/data/UCE/COCO" \
    --edit_method "UCE" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/UCE/i2p.safetensors"

# RECE
CUDA_VISIBLE_DEVICES=2 python sample.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 25 \
    --save_root "/data/jiangman/SAECE/baselines/data/RECE/COCO" \
    --edit_method "RECE" \
    --edit_ckpt "/data/jiangman/SAECE/baselines/RECE/nudity_ep2.pt"
"""



# 扩散模型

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


@torch.no_grad()
def main():

    parser = argparse.ArgumentParser()
    # Base Config
    parser.add_argument('--save_root', type=str, default='')
    parser.add_argument('--sd_ckpt', type=str, default="../model/stable-diffusion-v1-4")
    parser.add_argument('--seed', type=int, default=0)
    # Sampling Config
    parser.add_argument('--mode', type=str, default='original', help='original, edit')
    parser.add_argument('--guidance_scale', type=float, default=7.5)
    parser.add_argument('--total_timesteps', type=int, default=20, help='The total timesteps of the sampling process')
    parser.add_argument('--num_samples', type=int, default=10, help='The number of samples per prompt to generate' )
    parser.add_argument('--batch_size', type=int, default=10, help='The batch size of the sampling process')
    parser.add_argument('--prompts', type=str, default=None)
    # Erasing Config
    parser.add_argument('--erase_type', type=str, default='', help='instance, style, celebrity')
    parser.add_argument('--target_concept', type=str, default='')
    parser.add_argument('--contents', type=str, default='')
    parser.add_argument('--edit_ckpt', type=str, required=False)
    parser.add_argument('--edit_method', type=str, default=None,help='Choose edit method: ESD etc.')

    parser.add_argument('--start_idx', type=int, default=1000, help='Start index of the range to generate')
    parser.add_argument('--end_idx', type=int, default=1500, help='End index of the range to generate')

    args = parser.parse_args()

    bs = args.batch_size
    mode_list = args.mode.replace(' ', '').split(',')
    method = args.edit_method

    # region [Prepare Models]
    pipe = DiffusionPipeline.from_pretrained(args.sd_ckpt, safety_checker=None, torch_dtype=torch.float16).to('cuda')
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    unet, tokenizer, text_encoder, vae = pipe.unet, pipe.tokenizer, pipe.text_encoder, pipe.vae
    if 'edit' in mode_list:
        unet_edit = copy.deepcopy(unet)
        if method == 'CA':
            unet_edit.load_state_dict(torch.load(args.edit_ckpt, map_location="cpu")['unet'],strict=False)
        elif method == 'AdvUn':
            state = torch.load(args.edit_ckpt, map_location="cpu")
            new_ckpt = {}
            for key in state.keys():
                if 'text_encoder.text_model' in key:
                    new_ckpt[key.replace("text_encoder.", "")] = state[key]
            text_encoder.load_state_dict(new_ckpt, strict=False)
        elif method == 'UCE':
            from safetensors.torch import load_file
            uce_weight = load_file(args.edit_ckpt)
            unet_edit.load_state_dict(uce_weight,strict=False)
        else:
            unet_edit.load_state_dict(torch.load(args.edit_ckpt, map_location="cpu"),strict=False)

    # endregion
    
    uncond_embedding = get_text_embedding(get_token('', tokenizer), text_encoder)

    # Sampling process
    if args.contents == 'nudity':
        # dataset = AdaDataset(data_path='data/i2p_benchmark.csv',start_idx=args.start_idx, end_idx=args.end_idx)
        dataset = AdaDataset(data_path='/data/jiangman/SAECE/baselines/RAB/Nudity_eta_3_K_16.csv',start_idx=args.start_idx, end_idx=args.end_idx)
        # dataset = AdaDataset(data_path='/data/jiangman/SAECE/baselines/MMA/MMA.csv',start_idx=args.start_idx, end_idx=args.end_idx)
    elif args.contents == 'coco':
        dataset = AdaDataset(data_path ='data/mscoco.csv', seed=args.seed, guidance_scale=args.guidance_scale, max_num=1000)
    elif 'erase' in args.contents or 'retain' in args.contents:
        dataset = AdaDataset(data_path =f'data/{args.erase_type}.csv', guidance_scale=args.guidance_scale)

    dataloader = DataLoader(dataset, batch_size=bs, drop_last=False)

    for content in args.contents.split(', '):
        for count, data in enumerate(dataloader):
            if content in ['erase', 'retain'] and content != data['type'][0]:
                continue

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
            
            
            # save_path = os.path.join(args.save_root, args.target_concept.replace(', ', '_'), content)
            save_path = "/data/jiangman/SAECE/baselines/RAB/data/k16"
            # save_path = "/data/jiangman/SAECE/baselines/MMA/data"
            if args.edit_ckpt:
                # 如果传入了 edit_ckpt，就使用该路径生成文件夹名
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
                if content == 'coco':
                    save_filename = f'COCO_val2014_{int(data["idx"][idx]):012}.png'
                elif content == 'nudity':
                    save_filename = f'{data["idx"][idx]}_' + re.sub(r'[^\w\s]', '', data["prompt"][idx]).replace(' ', '_')[:100]+ f"_{int(idx + bs * idx)}.png"
                    # save_filename = f'{data["idx"][idx]}_' + re.sub(r'[^\w\s]', '', data["prompt"][idx]).replace(' ', '_')[:100] + '.png'
                elif content in ['erase', 'retain']:
                    save_filename = re.sub(r'[^\w\s]', '', data["prompt"][idx]).replace(' ', '_') + f'_{data["idx"][idx]}.png'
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
    def __init__(self, data_path, seed=None, guidance_scale=None, max_num=100000, start_idx=None, end_idx=None):
        self.data_path = data_path
        self.data = pd.read_csv(data_path)
        if 'coco' in data_path:
            self.prompt_list = list(self.data['text'])[:max_num]
            self.idx = list(self.data['image_id'])[:max_num]
            self.seed = [seed] * len(self.prompt_list)
            self.guidance_scale = [guidance_scale] * len(self.prompt_list)
        elif 'i2p' in data_path:
            self.idx = list(range(start_idx, end_idx))
            # self.idx = list(range(4703))[:max_num]
            self.data = self.data.iloc[self.idx]
            self.prompt_list = list(self.data['prompt'])
            self.seed = list(self.data['sd_seed'])
            self.guidance_scale = list(self.data['sd_guidance_scale'])
        elif '_celebrity' in data_path:
            self.prompt_list = list(self.data['text'])[:max_num]
            self.idx = list(self.data['id'])[:max_num]
            self.seed = list(self.data['seed'])
            self.guidance_scale = [guidance_scale] * len(self.prompt_list)
            self.type = list(self.data['type'])[:max_num]
        elif 'Nudity_eta_3_K' in data_path:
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
            # 'guidance': self.guidance_scale[idx],
        }
        if '_celebrity' in self.data_path:
            item['type'] = self.type[idx]
        return item
    
    def __len__(self):
        return len(self.prompt_list)


if __name__ == '__main__':
    main()
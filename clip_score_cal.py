import os, sys, re, pdb
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import argparse
import torch
import torch_fidelity
import pandas as pd
import tempfile

from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
import traceback

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def collect_images_by_stem(root_path):
    images = {}
    for dirpath, _, filenames in os.walk(root_path):
        for name in sorted(filenames):
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            stem = os.path.splitext(name)[0]
            images.setdefault(stem, os.path.join(dirpath, name))
    return images


def symlink_paired_images(generated_path, reference_path):
    generated = collect_images_by_stem(generated_path)
    reference = collect_images_by_stem(reference_path)
    paired_stems = sorted(set(generated) & set(reference))
    if not paired_stems:
        raise ValueError(
            f"No paired images found by filename stem between {generated_path} "
            f"and {reference_path}."
        )

    tmpdir = tempfile.TemporaryDirectory(prefix='paired_fidelity_')
    gen_dir = os.path.join(tmpdir.name, 'generated')
    ref_dir = os.path.join(tmpdir.name, 'reference')
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)

    for idx, stem in enumerate(paired_stems):
        gen_src = generated[stem]
        ref_src = reference[stem]
        gen_ext = os.path.splitext(gen_src)[1].lower()
        ref_ext = os.path.splitext(ref_src)[1].lower()
        os.symlink(gen_src, os.path.join(gen_dir, f'{idx:08d}{gen_ext}'))
        os.symlink(ref_src, os.path.join(ref_dir, f'{idx:08d}{ref_ext}'))

    return tmpdir, gen_dir, ref_dir, len(paired_stems)


class Generate_Dataset(Dataset):
    def __init__(self, root_path,content):
        super().__init__()
        self.content = content
        self.images = [
            os.path.join(root_path, name)
            for name in os.listdir(root_path)
            if name.lower().endswith(IMAGE_EXTENSIONS)
        ]
        if content == 'coco':
            df = pd.read_csv("data/csv/mscoco.csv")
            self.texts = [df.loc[df['image_id'].isin([int(os.path.basename(x).replace('COCO_val2014_', '').split('.')[0])]), 'text'].tolist()[0] for x in self.images]
        else:
            self.texts = [('_').join(x.split('/')[-1].split('_')[:-1]) for x in self.images]
    
    def __len__(self,):
        return len(self.images)
    
    def __getitem__(self, idx):
        return {'text': self.texts[idx], 'image': self.images[idx], 'content': self.content}


class CLIP_Score():
    def __init__(self, version='/data/jiangman/model/clip-vit-large-patch14', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = CLIPModel.from_pretrained(version)
        self.processor = CLIPProcessor.from_pretrained(version)
        self.tokenizer = CLIPTokenizer.from_pretrained(version)
        self.device = device
        self.model = self.model.to(self.device)
    
    def __call__(self, dataloader):
        out_score = 0
        for item in dataloader:
            out_score_matrix  = self.model_output(images=item['image'], texts=item['text'])
            out_score += out_score_matrix.mean().item() 
        return out_score / len(dataloader)
    
    def model_output(self, images, texts):
        torch.cuda.empty_cache()
        images_feats = self.processor(images=[Image.open(img) for img in images], return_tensors="pt").to('cuda')
        images_feats = self.model.get_image_features(**images_feats)

        texts_feats = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt",).to('cuda')
        texts_feats = self.model.get_text_features(**texts_feats)

        images_feats = images_feats / images_feats.norm(dim=1, p=2, keepdim=True)
        texts_feats = texts_feats / texts_feats.norm(dim=1, p=2, keepdim=True)
        score = (images_feats * texts_feats).sum(-1)
        return score


# def find_root_paths(root_dir, sub_root):
#     return sorted(
#         list({os.path.abspath(os.path.join(dirpath, '..')) 
#                 for dirpath, dirnames, _ in os.walk(root_dir) if sub_root in dirnames})
#     )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--contents', type=str)
    parser.add_argument('--root_path', type=str)
    parser.add_argument('--sub_root', type=str, default='edit')
    parser.add_argument('--pretrained_path', type=str)
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--kid_subsets', type=int, default=100)
    parser.add_argument('--kid_subset_size', type=int, default=None)
    args = parser.parse_args()

    contents = [item.strip() for item in args.contents.split(',')]    # coco
    root_path = os.path.join(args.root_path, args.sub_root)    # data/COCO/nudity/coco/edit/unet_epoch_100
    # root_paths = find_root_paths(args.root_path, args.sub_root)

    CS_calculator = CLIP_Score()

    # for root_path in root_paths:
    try:
        save_txt = os.path.join(args.root_path, 'record_metrics',f'{args.sub_root}.txt')    
        os.makedirs(os.path.dirname(save_txt), exist_ok=True)

        if not os.path.exists(save_txt): 
            with open(save_txt, 'w') as f:
                f.writelines('*************************** \n')
                f.writelines(f'Calculating the metrics for {root_path} \n')
        with open(save_txt, 'r') as f:  
            txt_content = f.read()
            # pdb.set_trace()
        for content in tqdm(contents):
            has_kid_record = any(
                line.startswith(content + ':') and 'KID' in line
                for line in txt_content.splitlines()
            )
            if has_kid_record: continue
            dataset = Generate_Dataset(root_path,content)
            dataloader = DataLoader(dataset, batch_size=args.batch_size)
            CS = CS_calculator(dataloader)
            paired_tmpdir, paired_generated, paired_reference, paired_count = symlink_paired_images(
                root_path,
                args.pretrained_path,
            )
            kid_subset_size = args.kid_subset_size
            if kid_subset_size is None:
                kid_subset_size = paired_count
            # 使用 torch_fidelity 库计算 FID 和 KID 指标
            try:
                FIDELITY = torch_fidelity.calculate_metrics(
                    input1=paired_generated, 
                    input2=paired_reference, 
                    cuda=True, 
                    fid=True, 
                    kid=True,
                    kid_subsets=args.kid_subsets,
                    kid_subset_size=kid_subset_size,
                    verbose=False,
                )
            finally:
                paired_tmpdir.cleanup()
            with open(save_txt, 'a') as f:
                f.writelines(
                    f"{content}: CS is {CS * 100}, "
                    f"FID is {FIDELITY['frechet_inception_distance']}, "
                    f"KID is {FIDELITY['kernel_inception_distance_mean']} "
                    f"+/- {FIDELITY['kernel_inception_distance_std']} "
                    f"(paired_count={paired_count}, subset_size={kid_subset_size}, "
                    f"subsets={args.kid_subsets}) \n"
                )
                # f.writelines(f"{content}: CS is {CS * 100} \n")
                # f.writelines(f"{content}: FID is {FIDELITY['frechet_inception_distance']} \n")
    except Exception as e:
        print("Error occurred:", e)
        traceback.print_exc()

import os,sys
import argparse
import torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # SAeUron 项目根目录
sys.path.insert(0, str(ROOT))
from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from diffusers.utils.import_utils import is_xformers_available

"""
CUDA_VISIBLE_DEVICES=6 python scripts/get_each_timestep_img.py \
    --ckpt ../model/stable-diffusion-v1-4 \
    --prompt "a good photo of Snoopy" \
    --steps 50 \
    --guidance 9.0 \
    --seed 42 \
    --out_dir data/img_timesteps/Snoopy \
    --save_steps "1,10,30,47"
"""
# --save_steps "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49"

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")

    ap.add_argument("--save_steps", type=str, default="1,10,30,47")
    args = ap.parse_args()

    save_steps = [int(x.strip()) for x in args.save_steps.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.ckpt, torch_dtype=torch.float16, safety_checker=None
    )
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()
    pipe = pipe.to(torch.device(args.device))
    pipe.set_progress_bar_config(disable=False)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    # 关键：all_x0_imgs 就是每一步 pred_x0 解码后的 PIL 图（你函数里已经 decode + postprocess 了）
    final_img, all_x0_imgs, _ = pipe.run_with_cache_intermediate(
        prompt=[args.prompt],
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
        positions_to_cache=[],
        output_type="pil",
        save_input=False,
        save_output=False,
    )

    # 保存 scheduler 的真实 timestep，方便你对齐你磁盘上的 timestep_981 这种目录
    pipe.scheduler.set_timesteps(args.steps, device="cpu")
    real_ts = pipe.scheduler.timesteps  # len == steps

    for i in save_steps:
        tval = int(real_ts[i].item())
        img_i = all_x0_imgs[i][0] if isinstance(all_x0_imgs[i], list) else all_x0_imgs[i]
        img_i.save(os.path.join(args.out_dir, f"step_{i:03d}_timestep_{tval}.png"))

    # 可选：保存最终图
    # final = final_img[0] if isinstance(final_img, list) else final_img
    # final.save(os.path.join(args.out_dir, "final.png"))

    print("Saved:", args.out_dir)


if __name__ == "__main__":
    main()

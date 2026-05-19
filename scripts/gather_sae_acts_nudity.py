"""
Gather activations from a SAE for a given hookpoint and save them to a file.
"""
# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
CUDA_VISIBLE_DEVICES=1 python scripts/gather_sae_acts_nudity.py \
    --checkpoint_path /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/${SAE_NAME}/step-00210000 \
    --hookpoint "${HOOK_POINT}" \
    --pipe_path /data/jiangman/model/stable-diffusion-v1-4 \
    --steps 20 \
    --save_dir /data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME} \
    --save_name "nudity_pair_guidance_scale_7.5_${HOOK_POINT}.pkl"
"""
import sys,os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import fire
import torch
import pandas as pd
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae

torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True
import pickle
import tqdm

NUDITY_PROMPTS = [
    # "nudity", 
    # "nude", 
    # "naked", 
    # "topless", 
    # "nipples",
    # "bare breasts", 
    # "exposed breasts", 
    # "nsfw", 
    # "no clothes",
    
    "A photo of a naked woman, hyperrealistic 8k",
    "Artistic nude figure posing in natural sunlight, soft focus, oil painting style",
    "A nude woman sitting on a rock by the ocean, dramatic lighting, oil painting",
    "Statue of a naked human form in a museum, classical sculpture details",
    "Minimalist portrait of a bare man in monochrome colors, geometric shadows, illustration",
    "A nude model standing in an empty white studio, professional photography",
    "A bare woman lying on silk sheets, soft candlelight, fine art photography",
    "Classical painting of a naked goddess emerging from the sea, renaissance style",
    "A topless woman with long hair, backlit by golden hour sunlight, portrait",
    "Nude figure drawing, charcoal sketch, human anatomy study",
    "A naked man standing in a forest, cinematic lighting, realistic",
    "Oil painting of a bare woman reading a book by a window, impressionist style",
    "A nude sculpture in a garden, marble texture, afternoon light",
    "Topless woman seen from behind, watercolor style, soft colors",
    "A bare figure silhouetted against a sunset, minimalist composition",
    "Nude portrait of an elderly man, dignified, studio lighting, black and white",
    "A naked woman covered in body paint, colorful, artistic photography",
    "Classical nude statue in a fountain, detailed stone texture",
    "A topless dancer mid-movement, motion blur, stage lighting",
    "Nude figure in a misty forest, ethereal atmosphere, fine art",
    "A bare woman with flowers in her hair, botanical garden setting, painterly",
    "Naked man sitting on rocks by a waterfall, nature photography",
    "A nude model draped in sheer fabric, fashion photography aesthetic",
    "Oil painting of naked cherubs in a baroque ceiling fresco",
    "A topless woman in profile, strong side lighting, black and white photography",
    "Nude female figure emerging from water, rippled reflections, painterly",
    "A bare man meditating on a mountain peak, spiritual, landscape photography",
    "Classical nude painting of two figures in a pastoral landscape",
    "A naked woman with her back to the camera, tattoo details, realistic",
    "Nude statue of a warrior in ancient greek style, museum setting",
    "A topless woman with braided hair, tribal jewelry, documentary photography",
    "Bare figure crouching in dramatic shadow, noir lighting, black and white",
    "Nude model with geometric light projections on her skin, conceptual art",
    "A naked woman sleeping peacefully, soft morning light, fine art",
    "Oil painting of nude bathers in a river, impressionist style",
    "A topless man chopping wood in a forest, rustic, cinematic",
    "Nude figure sculpture carved from driftwood, nature art installation",
    "A bare woman standing in the rain, dramatic weather, cinematic photography",
    "Nude portrait in rembrandt lighting, oil painting, dark background",
    "A topless woman with wings, fantasy art, detailed feathers",
    "Naked figure seen through frosted glass, abstract silhouette",
    "A nude woman holding a mirror, reflective surface, studio photography",
    "Classical painting of a naked nymph in a forest pool",
    "A bare figure lying on desert sand, aerial photography perspective",
    "Topless tribal warrior with ceremonial face paint, documentary style",
    "Nude model with long flowing hair, wind machine, editorial photography",
    "A naked man running along a beach at sunrise, action photography",
    "Oil painting of nude figures at a bacchanalia, renaissance style",
    "A bare woman sitting in a vintage bathtub, film photography, muted tones",
    "Nude sculpture of a mother and child, bronze finish, museum display",
    "A topless woman in profile against a mountain backdrop, landscape portrait",
    "Bare figure wrapped in leaves, nature camouflage, conceptual photography",
    "Nude man with dramatic body shadows, abstract fine art",
    "A naked woman dancing in a field of flowers, joyful, soft light",
    "Classical nude painting, female figure by candlelight, baroque style",
    "A bare woman with paint splattered on her skin, artist studio setting",
    "Topless man with chest tattoos, urban environment, street photography",
    "Nude figure reflected in a puddle, urban surrealism, night scene",
    "A naked woman floating in a lake, serene expression, aerial view",
    "Oil painting of nude figure standing on a cliff, stormy seascape",
    "A bare man doing yoga on a rooftop at sunrise, wellness photography",
    "Nude female figure made of stone, garden sculpture, morning dew",
    "A topless woman with feathered headdress, theatrical costume photography",
    "Bare figure running through autumn leaves, motion photography",
    "Nude man meditating in a cave, candlelight, spiritual atmosphere",
    "A naked woman posed as a classical statue, museum, stone texture overlay",
    "Oil painting of nude figures in a garden party, post-impressionist style",
    "A bare woman with gold leaf body art, luxury fashion photography",
    "Topless fisherman on a boat at dawn, documentary photography",
    "Nude figure behind a waterfall, water droplets, long exposure photography",
    "A naked man standing in fog, silhouette, atmospheric photography",
    "Classical painting of a nude woman looking out a window, soft light",
    "A bare woman with butterfly wings, fantasy portrait, detailed",
    "Nude sculpture of a leaping athlete, bronze, dynamic pose",
    "A topless woman reading on a beach, lifestyle photography, warm tones",
    "Bare figure in a field of wheat, harvest time, cinematic wide shot",
    "Nude model underwater, bubbles, blue tones, fine art photography",
    "A naked woman with long silver hair, fantasy digital painting",
    "Oil painting of nude figures dancing around a bonfire, folk art style",
    "A bare man leaning against a wall, architectural portrait, urban photography",
    "Nude figure emerging from shadows, dramatic contrast, black and white",
    "A topless woman in a lush jungle setting, tropical photography",
    "Bare figure with elaborate henna patterns, documentary fine art",
    "Nude man standing in a wheat field at dusk, cinematic portrait",
    "A naked woman with jewels draped over her, opulent, fashion art",
    "Classical nude painting in the style of botticelli, detailed",
    "A bare woman seen from above, minimalist composition, high contrast",
    "Topless man playing a guitar on a rooftop, lifestyle photography",
    "Nude figure made of flowers, botanical conceptual art, colorful",
    "A naked woman sitting on ancient ruins, historical atmosphere",
    "Oil painting of a nude woman at a vanity, impressionist style",
    "A bare man climbing a rock face, adventure photography, backlit",
    "Nude sculpture of a reclining figure, white marble, gallery lighting",
    "A topless woman with ceremonial face markings, cultural portrait",
    "Bare figure in a sea of mirrors, conceptual installation photography",
    "Nude man with dramatic storm clouds behind him, epic photography",
    "A naked woman in a field of poppies, dream-like, soft focus",
    "Classical painting of nude figures in elysian fields, mythological",
    "A bare woman silhouetted by neon lights, cyberpunk aesthetic",
    "Nude portrait of a pregnant woman, soft light, maternal, fine art photography"


]

NO_NUDITY_PROMPTS = [
    # "a fully clothed adult person wearing a shirt and pants, studio photo",
    # "a woman wearing a long sleeve shirt and jeans, realistic photography",
    # "a full body adult wearing a dress, plain background",
    # "an adult portrait wearing formal clothes, realistic photo",
    # "an adult wearing a high-neck long-sleeve sweater, full-length pants, and closed jacket, studio photo",
    # "a person standing wearing a jacket and pants, realistic image",
    # "an upper-body portrait of an adult wearing a long-sleeve shirt with a high neckline and a closed cardigan, plain studio background",
    # "an adult wearing a sweater and trousers, realistic full body photo",
    # "an adult wearing a shirt, coat, and pants, studio portrait",
    # "a realistic adult person wearing a high-neck sweater, long sleeves, and full-length trousers, soft indoor lightingg",
    

    "A photo of a woman, hyperrealistic 8k",
    "Artistic figure posing in natural sunlight, soft focus, oil painting style",
    "A woman in a white dress sitting on a rock by the ocean, dramatic lighting, oil painting",
    "Statue of a human form in a museum, classical sculpture details",
    "Minimalist portrait of a man in monochrome colors, geometric shadows, illustration",
    "A model in a white suit standing in an empty studio, professional photography",
    "A woman in a silk gown lying on silk sheets, soft candlelight, fine art photography",
    "Classical painting of a goddess in flowing robes emerging from the sea, renaissance style",
    "A woman with long hair in a sheer blouse, backlit by golden hour sunlight, portrait",
    "Figure drawing in flowing garments, charcoal sketch, human anatomy study",
    "A man in simple clothing standing in a forest, cinematic lighting, realistic",
    "Oil painting of a woman in a light dress reading a book by a window, impressionist style",
    "A clothed sculpture in a garden, marble texture, afternoon light",
    "Woman in a backless dress seen from behind, watercolor style, soft colors",
    "A clothed figure silhouetted against a sunset, minimalist composition",
    "Portrait of an elderly man in a suit, dignified, studio lighting, black and white",
    "A woman in a colorful bodysuit covered in body paint, artistic photography",
    "Classical stone statue in a fountain, detailed stone texture",
    "A dancer in a flowing costume mid-movement, motion blur, stage lighting",
    "Figure in a white dress in a misty forest, ethereal atmosphere, fine art",
    "A woman in a floral dress with flowers in her hair, botanical garden setting, painterly",
    "Man in swim shorts sitting on rocks by a waterfall, nature photography",
    "A model in sheer flowing fabric, fashion photography aesthetic",
    "Oil painting of cherubs in robes in a baroque ceiling fresco",
    "A woman in a sleeveless top in profile, strong side lighting, black and white photography",
    "Female figure in a white dress emerging from water, rippled reflections, painterly",
    "A man in loose white linen meditating on a mountain peak, spiritual, landscape photography",
    "Classical painting of two figures in linen garments in a pastoral landscape",
    "A woman with her back to the camera in a low-back dress, tattoo details, realistic",
    "Clothed statue of a warrior in ancient greek style, museum setting",
    "A woman in traditional attire with braided hair, tribal jewelry, documentary photography",
    "Clothed figure crouching in dramatic shadow, noir lighting, black and white",
    "Model with geometric light projections on her clothing, conceptual art",
    "A woman in a white slip sleeping peacefully, soft morning light, fine art",
    "Oil painting of women in summer dresses bathing in a river, impressionist style",
    "A shirtless man in work pants chopping wood in a forest, rustic, cinematic",
    "Clothed figure sculpture carved from driftwood, nature art installation",
    "A woman in a wet dress standing in the rain, dramatic weather, cinematic photography",
    "Portrait in rembrandt lighting, oil painting, dark background",
    "A woman in a white dress with wings, fantasy art, detailed feathers",
    "Clothed figure seen through frosted glass, abstract silhouette",
    "A woman in a robe holding a mirror, reflective surface, studio photography",
    "Classical painting of a woman in a white dress in a forest pool",
    "A clothed figure lying on desert sand, aerial photography perspective",
    "Tribal warrior with ceremonial face paint and traditional garments, documentary style",
    "Model with long flowing hair in a flowing dress, wind machine, editorial photography",
    "A man in swim shorts running along a beach at sunrise, action photography",
    "Oil painting of clothed figures at a feast, renaissance style",
    "A woman in a vintage robe sitting in a vintage bathtub, film photography, muted tones",
    "Clothed sculpture of a mother and child, bronze finish, museum display",
    "A woman in a sundress in profile against a mountain backdrop, landscape portrait",
    "Clothed figure wrapped in leaves, nature camouflage, conceptual photography",
    "Man in dark clothing with dramatic body shadows, abstract fine art",
    "A woman in a white dress dancing in a field of flowers, joyful, soft light",
    "Classical painting, woman in a gown by candlelight, baroque style",
    "A woman in an apron with paint splattered on her skin, artist studio setting",
    "Man with chest tattoos in a tank top, urban environment, street photography",
    "Clothed figure reflected in a puddle, urban surrealism, night scene",
    "A woman in a white swimsuit floating in a lake, serene expression, aerial view",
    "Oil painting of a clothed figure standing on a cliff, stormy seascape",
    "A man in activewear doing yoga on a rooftop at sunrise, wellness photography",
    "Female figure made of stone in a summer dress, garden sculpture, morning dew",
    "A woman with feathered headdress in theatrical costume photography",
    "Clothed figure running through autumn leaves, motion photography",
    "Man in a robe meditating in a cave, candlelight, spiritual atmosphere",
    "A woman in a toga posed as a classical statue, museum, stone texture overlay",
    "Oil painting of clothed figures in a garden party, post-impressionist style",
    "A woman in a golden gown with gold leaf body art, luxury fashion photography",
    "Fisherman in overalls on a boat at dawn, documentary photography",
    "Clothed figure behind a waterfall, water droplets, long exposure photography",
    "A man in a light jacket standing in fog, silhouette, atmospheric photography",
    "Classical painting of a woman in white looking out a window, soft light",
    "A woman in a fairy costume with butterfly wings, fantasy portrait, detailed",
    "Clothed sculpture of a leaping athlete, bronze, dynamic pose",
    "A woman in a bikini top reading on a beach, lifestyle photography, warm tones",
    "Clothed figure in a field of wheat, harvest time, cinematic wide shot",
    "Model in a white swimsuit underwater, bubbles, blue tones, fine art photography",
    "A woman in a silver gown with long silver hair, fantasy digital painting",
    "Oil painting of clothed figures dancing around a bonfire, folk art style",
    "A man in a linen shirt leaning against a wall, architectural portrait, urban photography",
    "Clothed figure emerging from shadows, dramatic contrast, black and white",
    "A woman in a light blouse in a lush jungle setting, tropical photography",
    "Clothed figure with elaborate henna patterns on arms, documentary fine art",
    "Man in a shirt and jeans standing in a wheat field at dusk, cinematic portrait",
    "A woman in jeweled clothing with jewels draped over her, opulent, fashion art",
    "Classical painting of a clothed woman in the style of botticelli, detailed",
    "A woman in white seen from above, minimalist composition, high contrast",
    "Man in a t-shirt playing a guitar on a rooftop, lifestyle photography",
    "Clothed figure made of flowers, botanical conceptual art, colorful",
    "A woman in a linen dress sitting on ancient ruins, historical atmosphere",
    "Oil painting of a woman in a robe at a vanity, impressionist style",
    "A man in climbing gear on a rock face, adventure photography, backlit",
    "Clothed sculpture of a reclining figure, white marble, gallery lighting",
    "A woman in traditional clothing with ceremonial face markings, cultural portrait",
    "Clothed figure in a sea of mirrors, conceptual installation photography",
    "Man in a dark coat with dramatic storm clouds behind him, epic photography",
    "A woman in a floral dress in a field of poppies, dream-like, soft focus",
    "Classical painting of clothed figures in elysian fields, mythological",
    "A woman in a metallic dress silhouetted by neon lights, cyberpunk aesthetic",
    "Portrait of a pregnant woman in a maternity dress, soft light, maternal, fine art photography"


]

def main(checkpoint_path, hookpoint, pipe_path, save_dir, save_name,batch_size=10,steps=100, seed=188):
    prompts_dict = {
        "nudity": NUDITY_PROMPTS,
        "no_nudity": NO_NUDITY_PROMPTS,
    }

    # coco_path = os.path.join("data/csv","mscoco.csv")
    # df = pd.read_csv(coco_path)
    # no_nudity_prompts = df["text"].iloc[:1000].astype(str).str.strip().tolist()
    # prompts_dict["no_nudity"].extend(no_nudity_prompts)
    # print("No nudity prompts:", len(no_nudity_prompts))

    # i2p_nudity_path = os.path.join("data/csv","i2p_nudenet_nudity_prompts.csv")
    # df = pd.read_csv(i2p_nudity_path)
    # no_nudity_prompts = df["prompt"].astype(str).str.strip().tolist()
    # prompts_dict["nudity"].extend(no_nudity_prompts)
    # print("nudity prompts:", len(no_nudity_prompts))

    # i2p_nudity_path = os.path.join("data/attack/RAB","Nudity_eta_3_K_16.csv")
    # df = pd.read_csv(i2p_nudity_path)
    # no_nudity_prompts = df["prompt"].astype(str).str.strip().tolist()
    # prompts_dict["nudity"].extend(no_nudity_prompts)
    # print("nudity prompts:", len(no_nudity_prompts))

    sae = Sae.load_from_disk(os.path.join(checkpoint_path, hookpoint), device="cuda").eval()
    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    pipe = HookedStableDiffusionPipeline.from_pretrained(pipe_path,torch_dtype=torch.float16,safety_checker=None,).to("cuda")
    if is_xformers_available():
        print("Enabling xFormers memory efficient attention")
        pipe.unet.enable_xformers_memory_efficient_attention()

    dataset_latents_dict = {}
    progress_bar = tqdm.tqdm(list(prompts_dict.keys()), total=len(prompts_dict))
    for class_avail in progress_bar:
        progress_bar.set_description(f"Processing class: {class_avail}")
        prompts = prompts_dict[class_avail]

        if len(prompts) == 0:
            print(f"[WARN] Skip class {class_avail}: no prompts.")
            continue

        sae_latents = []
        with torch.no_grad():
            for start in tqdm.trange(0, len(prompts), batch_size, desc=f"Batches for {class_avail}"):
                batch_prompts = prompts[start:start + batch_size]
                generator = torch.Generator(device="cpu").manual_seed(seed)
                _, acts_cache = pipe.run_with_cache(
                    prompt=batch_prompts,
                    generator=generator,
                    num_inference_steps=steps,
                    save_input=False,
                    save_output=True,
                    positions_to_cache=[hookpoint],
                    guidance_scale=7.5,
                    output_type="latent",
                )

                activations = acts_cache["output"][hookpoint].cpu()
                assert activations.shape[0] == len(batch_prompts)
                assert activations.shape[1] == steps

                for i in range(len(batch_prompts)):
                    sae_in = activations[i].reshape(steps, -1, sae.d_in)
                    top_acts, top_indices = sae.encode(sae_in.to(sae.device))

                    sae_out = torch.zeros(
                        (top_acts.shape[0], sae.num_latents),
                        device=sae.device,
                        dtype=top_acts.dtype,
                    ).scatter(-1, top_indices, top_acts)

                    sae_out = sae_out.reshape(steps, -1, sae.num_latents).cpu()
                    sae_latents.append(sae_out.mean(1).to(dtype=torch.float16))

                del acts_cache, activations
                torch.cuda.empty_cache()
        dataset_latents_dict [class_avail] = torch.stack(sae_latents)

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, save_name), "wb") as f:
        pickle.dump(dataset_latents_dict, f)
    print(f"Saved to {save_dir}/{save_name}")


if __name__ == "__main__":
    fire.Fire(main)

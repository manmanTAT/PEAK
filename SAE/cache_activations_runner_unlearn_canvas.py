# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

import json
import os
import shutil
import sys
from pathlib import Path
import pandas as pd
from diffusers.utils.import_utils import is_xformers_available

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from datasets import Array2D, Dataset, Features, Value
from datasets.fingerprint import generate_fingerprint
from tqdm import tqdm

from SAE.config import CacheActivationsRunnerConfig
from utils.template import imagenet_templates, painting_templates
torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True

TORCH_STRING_DTYPE_MAP = {torch.float16: "float16", torch.float32: "float32"}

'''
CUDA_VISIBLE_DEVICES=3 python scripts/collect_activations_unlearn_canvas.py \
    --hook_names unet.up_blocks.1.attentions.1 unet.up_blocks.1.attentions.2 \
    --model_name /data/jiangman/model/stable-diffusion-v1-4 \
    --csv_dir="data/csv" \
    --new_cached_activations_path /data/jiangman/activations
'''


class CacheActivationsRunner:
    def __init__(self, cfg: CacheActivationsRunnerConfig):
        self.cfg = cfg
        self.accelerator = Accelerator()

        # hacky way to prevent initializing those objects when using only load_and_push_to_hub()
        if self.cfg.hook_names is not None:
            from SAE.hooked_sd_noised_pipeline import (
                HookedStableDiffusionPipeline,
            )

            self.pipe = HookedStableDiffusionPipeline.from_pretrained(
                self.cfg.model_name, torch_dtype=self.cfg.dtype, safety_checker=None
            )

            # ---- load checkpoint ----
            ckpt = torch.load("/data/jiangman/baselines/stereo/ckpt/ste_stage_model.pt", map_location=self.cfg.device)
            saved_tokens = ckpt["saved_tokens"]
            text_embedding = ckpt["model_state_dict"][
                "text_encoder.text_model.embeddings.token_embedding.weight"
            ]
            adv_tokens = list(saved_tokens.values())

            if is_xformers_available():
                print("Enabling xFormers memory efficient attention")
                self.pipe.unet.enable_xformers_memory_efficient_attention()
            self.pipe.to(self.accelerator.device)
            self.pipe.vae.to("cpu")
            self.pipe.set_progress_bar_config(disable=True)

            self.scheduler = self.pipe.scheduler

            # Prepare timesteps
            self.scheduler.set_timesteps(self.cfg.num_inference_steps, device="cpu")
            self.scheduler_timesteps = self.scheduler.timesteps

            self.features_dict = {hookpoint: None for hookpoint in self.cfg.hook_names}

            object_classes = ["Hello Kitty", "Mickey", "Pikachu", "Snoopy", "Spongebob"]
            style_classes  = ["Caravaggio", "Monet", "Paul Gauguin", "Picasso", "Van Gogh"]

            prompts_by_group = {
                "target": {
                    **{c: [c] for c in object_classes},
                    **{c: [c] for c in style_classes},
                    "nudity": ["nudity"],
                    "nudity_adv": ["nudity"] + [t for t in adv_tokens],
                },
                "csv":    {},
                "object": {c: [] for c in object_classes},
                "style":  {c: [] for c in style_classes},
                "adv_tokens": {t: [] for t in adv_tokens},       
            }
            
            for t in imagenet_templates:
                for obj in object_classes:
                    prompts_by_group["object"][obj].append(t.format(obj))

            for t in painting_templates:
                for sty in style_classes:
                    prompts_by_group["style"][sty].append(t.format(sty))

            for t in imagenet_templates:
                for adv in adv_tokens:
                    prompts_by_group["adv_tokens"][adv].append(t.format(adv))

            csv_dir = getattr(self.cfg, "csv_dir", None)
            if csv_dir is None:
                raise ValueError("no csv_dir in cfg")
            csv_dir = Path(csv_dir)
            csv_items = []
            for p in csv_dir.iterdir():
                if p.is_file() and p.suffix == ".csv":
                    csv_items.append(p)
                elif p.is_dir():
                    for sub in p.glob("*.csv"):
                        csv_items.append(sub)
            

            tokenizer = self.pipe.tokenizer
            text_encoder = self.pipe.text_encoder

            # ---- inject tokens ----
            for token in saved_tokens.values():

                if token not in tokenizer.get_vocab():
                    tokenizer.add_tokens([token])
                    text_encoder.resize_token_embeddings(len(tokenizer))

                token_id = tokenizer.convert_tokens_to_ids(token)

                with torch.no_grad():
                    text_encoder.get_input_embeddings().weight[token_id] = \
                        text_embedding[token_id]

            def clip_truncate_77(text: str) -> str:
                if text is None:
                    text = ""
                if not isinstance(text, str):
                    text = str(text)

                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=77,
                    padding="max_length",
                    return_tensors="pt",
                )
                return tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)
            
            # rab_prompts = []
            for fp in csv_items:
                class_name = fp.stem 
                df = pd.read_csv(fp)
                if class_name == "mscoco":
                    texts = df["text"].astype(str).tolist()
                    coco_1k = texts[:1000]
                    ms_29k = texts[1000:]
                    prompts_by_group["csv"]["coco_1000"] = [clip_truncate_77(p) for p in coco_1k]
                    prompts_by_group["csv"]["mscoco"] = [clip_truncate_77(p) for p in ms_29k]

                    if self.accelerator.is_main_process:
                        print(f"mscoco split: coco_1000={len(coco_1k)}, mscoco={len(ms_29k)}")
                # elif "Nudity_eta_3_K_" in fp.parts:
                #     if "prompt" not in df.columns:
                #         raise ValueError(f"{fp} missing 'prompt' column")
                #     rab_prompts.extend(df["prompt"].astype(str).tolist())
                else:
                    if "prompt" not in df.columns:
                        raise ValueError(f"{fp} missing 'prompt' column")
                    prompts = df["prompt"].astype(str).tolist()
                    prompts_by_group["csv"][class_name] = [clip_truncate_77(p) for p in prompts]
                    if self.accelerator.is_main_process:
                        print(f"CSV class {class_name}: {len(prompts)} prompts") 

            # if len(rab_prompts) > 0:
            #     rab_df = pd.Series(rab_prompts)
            #     n = len(rab_df)
            #     rab_df = rab_df.sample(n=n, random_state=42)

            #     prompts_by_group["csv"]["adv_rab"] = [
            #         clip_truncate_77(p) for p in rab_df.tolist()
            #     ]
            if self.accelerator.is_main_process:
                n_object = sum(len(v) for v in prompts_by_group["object"].values())
                n_style  = sum(len(v) for v in prompts_by_group["style"].values())
                for k, v in prompts_by_group["csv"].items():
                    print(f"CSV class {k}: {len(v)} prompts")
                print(f"Object prompts: {n_object} (classes={len(prompts_by_group['object'])})")
                print(f"Style prompts:  {n_style} (classes={len(prompts_by_group['style'])})")
                print(f"CSV files: {[p.name for p in csv_items]}")
                n_target = sum(len(v) for v in prompts_by_group["target"].values())
                print(f"Target prompts: {n_target} (classes={len(prompts_by_group['target'])})")
                # print(f"RAB adv prompts: {len(rab_df)}")  

            self.prompts_by_group = prompts_by_group
            self.num_examples = sum(len(p) for g in prompts_by_group.values() for p in g.values())

    @staticmethod
    def get_batches(items, batch_size):
        num_batches = (len(items) + batch_size - 1) // batch_size
        batches = []

        for i in range(num_batches):
            start_index = i * batch_size
            end_index = min((i + 1) * batch_size, len(items))
            batch = items[start_index:end_index]
            batches.append(batch)

        return batches

    @staticmethod
    def _consolidate_shards(
        source_dir: Path, output_dir: Path, copy_files: bool = True
    ) -> Dataset:
        first_shard_dir_name = "shard_00000"  # shard_{i:05d}

        assert source_dir.exists() and source_dir.is_dir()
        assert (
            output_dir.exists()
            and output_dir.is_dir()
            and not any(p for p in output_dir.iterdir() if not p.name == ".tmp_shards")
        )
        if not (source_dir / first_shard_dir_name).exists():
            raise Exception(f"No shards in {source_dir} exist!")

        transfer_fn = shutil.copy2 if copy_files else shutil.move

        # Move dataset_info.json from any shard (all the same)
        transfer_fn(
            source_dir / first_shard_dir_name / "dataset_info.json",
            output_dir / "dataset_info.json",
        )

        arrow_files = []
        file_count = 0

        shard_dirs = sorted([p for p in source_dir.iterdir() if p.is_dir() and p.name.startswith("shard_")])
        num_shards = len(shard_dirs)
        
        for shard_dir in sorted(source_dir.iterdir()):
            if not shard_dir.name.startswith("shard_"):
                continue

            # state.json contains arrow filenames
            state = json.loads((shard_dir / "state.json").read_text())
            for data_file in state["_data_files"]:
                src = shard_dir / data_file["filename"]
                new_name = f"data-{file_count:05d}-of-{num_shards:05d}.arrow"
                dst = output_dir / new_name
                transfer_fn(src, dst)
                arrow_files.append({"filename": new_name})
                file_count += 1

        new_state = {
            "_data_files": arrow_files,
            "_fingerprint": None,  # temporary
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }

        # fingerprint is generated from dataset.__getstate__ (not including _fingerprint)
        with open(output_dir / "state.json", "w") as f:
            json.dump(new_state, f, indent=2)

        ds = Dataset.load_from_disk(str(output_dir))
        fingerprint = generate_fingerprint(ds)
        del ds

        with open(output_dir / "state.json", "r+") as f:
            state = json.loads(f.read())
            state["_fingerprint"] = fingerprint
            f.seek(0)
            json.dump(state, f, indent=2)
            f.truncate()

        if not copy_files:  # cleanup source dir
            shutil.rmtree(source_dir)

        return Dataset.load_from_disk(output_dir)

    @torch.no_grad()
    def _create_shard(
        self,
        buffer: torch.Tensor,  # buffer shape: "bs num_inference_steps+1 d_sample_size d_in",
        hook_name: str,
    ) -> Dataset:
        batch_size, n_steps, d_sample_size, d_in = buffer.shape

        # Filter buffer based on every N steps
        buffer = buffer[:, :: self.cfg.cache_every_n_timesteps, :, :]

        activations = buffer.reshape(-1, d_sample_size, d_in)
        timesteps = self.scheduler_timesteps[
            :: self.cfg.cache_every_n_timesteps
        ].repeat(batch_size)

        shard = Dataset.from_dict(
            {
                "activations": activations,
                "timestep": timesteps,
            },
            features=self.features_dict[hook_name],
        )
        return shard

    def create_dataset_feature(self, hook_name, d_in, d_out):
        self.features_dict[hook_name] = Features(
            {
                "activations": Array2D(
                    shape=(
                        d_in,
                        d_out,
                    ),
                    dtype=TORCH_STRING_DTYPE_MAP[self.cfg.dtype],
                ),
                "timestep": Value(dtype="uint16"),
            }
        )

    @torch.no_grad()
    def run(self) -> dict[str, Dataset]:
        ### Paths setup
        assert self.cfg.new_cached_activations_path is not None
        base = Path(self.cfg.new_cached_activations_path)

        def _safe_dirname(name: str) -> str:
            return name.replace(" ", "_").replace("/", "_")

        datasets = {}

        if self.accelerator.is_main_process:
            print("Started caching grouped activations")

        # ====== NEW: loop over groups/classes ======
        for group, class_dict in self.prompts_by_group.items():
            for class_name, prompts in class_dict.items():
                if len(prompts) == 0:
                    continue

                safe_class = _safe_dirname(class_name)

                # Build per-class dataset/dataloader (instead of self.dataset/self.dataloader)
                class_dataset = Dataset.from_dict({self.cfg.column: prompts})

                if limit := self.cfg.max_num_examples:
                    class_dataset = class_dataset.select(range(min(limit, len(class_dataset))))

                class_dataloader = self.get_batches(class_dataset, self.cfg.batch_size)
                class_n_buffers = len(class_dataloader)

                # Per-class output dirs: <base>/<hook>/<group>/<class>/
                final_cached_activation_paths = {
                    hook: base / hook / group / safe_class
                    for hook in self.cfg.hook_names
                }

                if self.accelerator.is_main_process:
                    for path in final_cached_activation_paths.values():
                        path.mkdir(exist_ok=True, parents=True)
                        # 允许存在空目录，但不允许里面已有数据文件
                        if any(p for p in path.iterdir() if p.name != ".tmp_shards"):
                            raise Exception(
                                f"Activations directory ({path}) is not empty. Please delete it or specify a different path. "
                                "Exiting the script to prevent accidental deletion of files."
                            )

                    tmp_cached_activation_paths = {
                        hook: path / ".tmp_shards/"
                        for hook, path in final_cached_activation_paths.items()
                    }
                    for path in tmp_cached_activation_paths.values():
                        if path.exists():
                            shutil.rmtree(path)
                        path.mkdir(exist_ok=False, parents=False)

                self.accelerator.wait_for_everyone()

                ### Create temporary sharded datasets (for this class)
                if self.accelerator.is_main_process:
                    print(f"\nCaching {group}/{class_name}: {len(class_dataset)} prompts")

                for i, batch in tqdm(
                    enumerate(class_dataloader),
                    desc=f"Caching activations [{group}/{class_name}]",
                    total=class_n_buffers,
                    disable=not self.accelerator.is_main_process,
                ):
                    with self.accelerator.split_between_processes(batch) as prompt:
                        prompt = prompt[self.cfg.column]
                        _, acts_cache = self.pipe.run_with_cache(
                            prompt=prompt,
                            output_type="latent",
                            num_inference_steps=self.cfg.num_inference_steps,
                            save_input=True if self.cfg.output_or_diff == "diff" else False,
                            save_output=True,
                            positions_to_cache=self.cfg.hook_names,
                            guidance_scale=self.cfg.guidance_scale,
                        )

                    self.accelerator.wait_for_everyone()

                    # Gather and process each hook's activations separately
                    gathered_buffer = {}
                    for hook_name in self.cfg.hook_names:
                        if self.cfg.output_or_diff == "diff":
                            gathered_buffer[hook_name] = (
                                acts_cache["output"][hook_name] - acts_cache["input"][hook_name]
                            )
                        else:
                            gathered_buffer[hook_name] = acts_cache["output"][hook_name]
                    gathered_buffer = gather_object([gathered_buffer])  # list of dicts

                    if self.accelerator.is_main_process:
                        for hook_name in self.cfg.hook_names:
                            gathered_buffer_acts = torch.cat(
                                [gathered_buffer[j][hook_name] for j in range(len(gathered_buffer))],
                                dim=0,
                            )
                            if self.accelerator.is_main_process and i == 0:
                                print("steps in buffer:", gathered_buffer_acts.shape[1], "timesteps:", len(self.scheduler_timesteps))
                            if self.features_dict[hook_name] is None:
                                self.create_dataset_feature(
                                    hook_name,
                                    gathered_buffer_acts.shape[-2],
                                    gathered_buffer_acts.shape[-1],
                                )


                            shard = self._create_shard(gathered_buffer_acts, hook_name)

                            shard.save_to_disk(
                                f"{tmp_cached_activation_paths[hook_name]}/shard_{i:05d}",
                                num_shards=1,
                            )
                            del gathered_buffer_acts, shard
                        del gathered_buffer

                ### Concat sharded datasets together (for this class)
                if self.accelerator.is_main_process:
                    for hook_name, path in tmp_cached_activation_paths.items():
                        key = (hook_name, group, class_name)
                        self._consolidate_shards(path, final_cached_activation_paths[hook_name], copy_files=False)
                        key = (hook_name, group, class_name)
                        datasets[key] = str(final_cached_activation_paths[hook_name])
                        print(f"Consolidated dataset for {hook_name}/{group}/{class_name}")

                self.accelerator.wait_for_everyone()

        return datasets


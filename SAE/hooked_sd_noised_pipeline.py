from typing import Callable, Dict, List, Optional, Union

import torch
from diffusers import DDIMScheduler, DiffusionPipeline
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
    retrieve_timesteps,
)

from .hooked_scheduler import HookedNoiseScheduler


def retrieve(io, unconditional: bool = False):
    if isinstance(io, tuple):
        if len(io) == 1:
            io = io[0].detach().cpu()
            io_uncond, io_cond = io.chunk(2)
            if unconditional:
                return io_uncond
            return io_cond
        else:
            raise ValueError("A tuple should have length of 1")
    elif isinstance(io, torch.Tensor):
        io = io.detach().cpu()
        io_uncond, io_cond = io.chunk(2)
        if unconditional:
            return io_uncond
        return io_cond
    else:
        raise ValueError("Input/Output must be a tensor, or 1-element tuple")

def retrieve_grad(io, unconditional: bool = False):
    if isinstance(io, tuple):
        if len(io) != 1:
            raise ValueError("A tuple should have length of 1")
        io = io[0]
    elif not isinstance(io, torch.Tensor):
        raise ValueError("Input/Output must be a tensor, or 1-element tuple")

    io_uncond, io_cond = io.chunk(2)
    return io_uncond if unconditional else io_cond



class HookedDiffusionAbstractPipeline:
    parent_cls = None
    pipe = None

    def __init__(self, pipe: parent_cls, use_hooked_scheduler: bool = False):
        if use_hooked_scheduler:
            pipe.scheduler = HookedNoiseScheduler(pipe.scheduler)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        print("Using DDIM Scheduler")
        self.__dict__["pipe"] = pipe
        self.__dict__["use_hooked_scheduler"] = use_hooked_scheduler
        self.__dict__["cross_attention_kwargs"] = None

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(cls.parent_cls.from_pretrained(*args, **kwargs))

    @torch.no_grad()
    def run_with_hooks(
        self,
        *args,
        position_hook_dict: Dict[str, Union[Callable, List[Callable]]],
        prompt: Union[str, List[str]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        num_images_per_prompt: Optional[int] = 1,
        device: torch.device = torch.device("cuda"),
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "pil",
        **kwargs,
    ):
        """
        Run the pipeline with hooks at specified positions.
        Returns the final output.

        Args:
            *args: Arguments to pass to the pipeline.
            position_hook_dict: A dictionary mapping positions to hooks.
                The keys are positions in the pipeline where the hooks should be registered.
                The values are either a single hook or a list of hooks to be registered at the specified position.
                Each hook should be a callable that takes three arguments: (module, input, output).
            **kwargs: Keyword arguments to pass to the pipeline.
        """
        hooks = []
        for position, hook in position_hook_dict.items():
            if isinstance(hook, list):
                for h in hook:
                    hooks.append(self._register_general_hook(position, h))
            else:
                hooks.append(self._register_general_hook(position, hook))

        hooks = [hook for hook in hooks if hook is not None]

        try:
            encoder_hidden_states, timesteps, latents, extra_step_kwargs, added_cond_kwargs = (
                self._prepare_prompt(
                    prompt=prompt,
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    device=device,
                    num_images_per_prompt=num_images_per_prompt,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                    latents=latents,
                )
            )

            latents = self._denoise_loop(
                timesteps,
                latents,
                guidance_scale,
                extra_step_kwargs,
                added_cond_kwargs,
                encoder_hidden_states,
            )
            image = self._postprocess_latents(latents, output_type, generator)
        finally:
            for hook in hooks:
                hook.remove()
            if self.use_hooked_scheduler:
                self.pipe.scheduler.pre_hooks = []
                self.pipe.scheduler.post_hooks = []

        return image

    @torch.no_grad()
    def run_with_cache(
        self,
        *args,
        prompt: Union[str, List[str]] = None,
        num_images_per_prompt: Optional[int] = 1,
        device: torch.device = torch.device("cuda"),
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        positions_to_cache: List[str],
        output_type: Optional[str] = "pil",
        save_input: bool = False,
        save_output: bool = True,
        unconditional: bool = False,
        **kwargs,
    ):
        """
        Run the pipeline with caching at specified positions.

        This method allows you to cache the intermediate inputs and/or outputs of the pipeline
        at certain positions. The final output of the pipeline and a dictionary of cached values
        are returned.

        Args:
            *args: Arguments to pass to the pipeline.
            positions_to_cache (List[str]): A list of positions in the pipeline where intermediate
                inputs/outputs should be cached.
            save_input (bool, optional): If True, caches the input at each specified position.
                Defaults to False.
            save_output (bool, optional): If True, caches the output at each specified position.
                Defaults to True.
            **kwargs: Keyword arguments to pass to the pipeline.

        Returns:
            final_output: The final output of the pipeline after execution.
            cache_dict (Dict[str, Dict[str, Any]]): A dictionary where keys are the specified positions
                and values are dictionaries containing the cached 'input' and/or 'output' at each position,
                depending on the flags `save_input` and `save_output`.
        """
        cache_input, cache_output = (
            dict() if save_input else None,
            dict() if save_output else None,
        )
        hooks = [
            self._register_cache_hook(
                position, cache_input, cache_output, unconditional
            )
            for position in positions_to_cache
        ]
        hooks = [hook for hook in hooks if hook is not None]

        prompt_embeds, timesteps, latents, extra_step_kwargs, added_cond_kwargs = (
            self._prepare_prompt(
                prompt,
                device,
                num_images_per_prompt,
                guidance_scale,
                num_inference_steps,
                generator,
                latents,
            )
        )

        latents = self._denoise_loop(
            timesteps,
            latents,
            guidance_scale,
            extra_step_kwargs,
            added_cond_kwargs,
            prompt_embeds,
        )

        for hook in hooks:
            hook.remove()
        if self.use_hooked_scheduler:
            self.pipe.scheduler.pre_hooks = []
            self.pipe.scheduler.post_hooks = []

        cache_dict = {}
        if save_input:
            for position, block in cache_input.items():
                cache_input[position] = torch.stack(block, dim=1)
            cache_dict["input"] = cache_input

        if save_output:
            for position, block in cache_output.items():
                cache_output[position] = torch.stack(block, dim=1)
            cache_dict["output"] = cache_output

        image = self._postprocess_latents(latents, output_type, generator)

        return image, cache_dict

    def run_with_cache_grad_one_step(
        self,
        *,
        prompt=None,       
        prompt_embeds: Optional[torch.Tensor] = None, 
        negative_prompt_embeds: Optional[torch.Tensor] = None,               
        positions_to_cache,           
        timestep: torch.Tensor,       
        latents: torch.Tensor,       
        guidance_scale: float = 7.5,
        unconditional: bool = False,
    ):
        if positions_to_cache is None:
            positions_to_cache = []
        cache_output = {pos: None for pos in positions_to_cache}
        hooks = []

        for pos in positions_to_cache:
            block = self._locate_block(pos)

            def make_hook(position: str):
                def hook(module, input, kwargs, output):
                    if cache_output[position] is not None:
                        return

                    out = retrieve_grad(output, unconditional)

                    # 对齐你 SAE 采集格式：4D -> [B, HW, C]
                    if out.dim() == 4:
                        out = (
                            out.view(out.shape[0], out.shape[1], -1)
                            .permute(0, 2, 1)
                            .contiguous()
                        )
                    cache_output[position] = out
                return hook

            hooks.append(block.register_forward_hook(make_hook(pos), with_kwargs=True))

        try:
            device = latents.device

            encoder_hidden_states, batch_size, _ = self._prepare_encoder_hidden_states(
                prompt=prompt,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                device=device,
                num_images_per_prompt=1,
                guidance_scale=guidance_scale,
            )

            if latents.shape[0] != batch_size:
                raise ValueError(
                    f"Latent batch mismatch: latents batch={latents.shape[0]}, text batch={batch_size}"
                )
            
            latent_model_input = (
                torch.cat([latents] * 2, dim=0) if guidance_scale > 1.0 else latents
            )

            latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, timestep)

            noise_pred = self.pipe.unet(
                latent_model_input,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                timestep_cond=None,
                cross_attention_kwargs=None,
                added_cond_kwargs=None,
                return_dict=False,
            )[0]

            if guidance_scale > 1.0:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        finally:
            for h in hooks:
                h.remove()

        for pos in positions_to_cache:
            if cache_output[pos] is None:
                raise RuntimeError(f"Failed to capture activations for position='{pos}'")

        return noise_pred, {"output": cache_output}



    @torch.no_grad()
    def run_with_cache_intermediate(
        self,
        *args,
        prompt: Union[str, List[str]] = None,
        num_images_per_prompt: Optional[int] = 1,
        device: torch.device = torch.device("cuda"),
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        positions_to_cache: List[str],
        output_type: Optional[str] = "pil",
        save_input: bool = False,
        save_output: bool = True,
        **kwargs,
    ):
        """
        Run the pipeline with caching at specified positions saving intermediate predictions of x_0 after every timestep.

        This method allows you to cache the intermediate inputs and/or outputs of the pipeline
        at certain positions. The final output of the pipeline and a dictionary of cached values
        are returned.

        Args:
            *args: Arguments to pass to the pipeline.
            positions_to_cache (List[str]): A list of positions in the pipeline where intermediate
                inputs/outputs should be cached.
            save_input (bool, optional): If True, caches the input at each specified position.
                Defaults to False.
            save_output (bool, optional): If True, caches the output at each specified position.
                Defaults to True.
            **kwargs: Keyword arguments to pass to the pipeline.

        Returns:
            output: x_0 predicted after each timestep.
            cache_dict (Dict[str, Dict[str, Any]]): A dictionary where keys are the specified positions
                and values are dictionaries containing the cached 'input' and/or 'output' at each position,
                depending on the flags `save_input` and `save_output`.
        """

        assert isinstance(self.pipe.scheduler, DDIMScheduler)
        ## PREPARE PROMPT from StableDiffusionPipeline ##
        # 0. Default height and width to unet
        height = self.pipe.unet.config.sample_size * self.pipe.vae_scale_factor
        width = self.pipe.unet.config.sample_size * self.pipe.vae_scale_factor

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)

        prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(
            prompt,
            device,
            num_images_per_prompt,
            guidance_scale > 1.0,
            None,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            lora_scale=None,
            clip_skip=None,
        )

        if guidance_scale > 1.0:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

        # 4. Prepare timesteps
        timesteps, num_inference_steps = retrieve_timesteps(
            self.pipe.scheduler, num_inference_steps, device, None, None
        )

        # 5. Prepare latent variables
        num_channels_latents = self.unet.config.in_channels
        latents = self.pipe.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        extra_step_kwargs = self.pipe.prepare_extra_step_kwargs(generator, 0.0)
        added_cond_kwargs = None
        ## END PREPARE ##

        cache_input, cache_output = (
            dict() if save_input else None,
            dict() if save_output else None,
        )
        all_intermediate_latents = []
        hooks = [
            self._register_cache_hook(position, cache_input, cache_output)
            for position in positions_to_cache
        ]
        hooks = [hook for hook in hooks if hook is not None]

        # Denoising loop
        num_warmup_steps = (
            len(timesteps) - num_inference_steps * self.pipe.scheduler.order
        )
        self._num_timesteps = len(timesteps)
        for i, t in enumerate(timesteps):
            # expand the latents if we are doing classifier free guidance
            latent_model_input = (
                torch.cat([latents] * 2) if guidance_scale > 1.0 else latents
            )
            latent_model_input = self.pipe.scheduler.scale_model_input(
                latent_model_input, t
            )

            # predict the noise residual
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds,
                timestep_cond=None,
                cross_attention_kwargs=None,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]

            # perform guidance
            if guidance_scale > 1.0:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )

            # compute the previous noisy sample x_t -> x_t-1
            scheduler_out = self.pipe.scheduler.step(
                noise_pred, t, latents, **extra_step_kwargs, return_dict=True
            )
            latents = scheduler_out.prev_sample
            pred_original_sample = scheduler_out.pred_original_sample
            all_intermediate_latents.append(pred_original_sample)

        for hook in hooks:
            hook.remove()
        if self.use_hooked_scheduler:
            self.pipe.scheduler.pre_hooks = []
            self.pipe.scheduler.post_hooks = []

        cache_dict = {}
        if save_input:
            for position, block in cache_input.items():
                cache_input[position] = torch.stack(block, dim=1)
            cache_dict["input"] = cache_input

        if save_output:
            for position, block in cache_output.items():
                cache_output[position] = torch.stack(block, dim=1)
            cache_dict["output"] = cache_output

        if not output_type == "latent":
            image = self.pipe.vae.decode(
                latents / self.pipe.vae.config.scaling_factor,
                return_dict=False,
                generator=generator,
            )[0]
            if len(all_intermediate_latents) > 0:
                for i in range(len(all_intermediate_latents)):
                    all_intermediate_latents[i] = self.pipe.vae.decode(
                        all_intermediate_latents[i]
                        / self.pipe.vae.config.scaling_factor,
                        return_dict=False,
                        generator=generator,
                    )[0]
        else:
            image = latents
        do_denormalize = [True] * image.shape[0]

        image = self.pipe.image_processor.postprocess(
            image, output_type=output_type, do_denormalize=do_denormalize
        )
        if len(all_intermediate_latents) > 0:
            for i in range(len(all_intermediate_latents)):
                all_intermediate_latents[i] = self.pipe.image_processor.postprocess(
                    all_intermediate_latents[i],
                    output_type=output_type,
                    do_denormalize=do_denormalize,
                )

        if output_type == "latent":
            image = image.cpu().numpy()

        return image, all_intermediate_latents, cache_dict

    def run_with_hooks_and_cache(
        self,
        *args,
        position_hook_dict: Dict[str, Union[Callable, List[Callable]]],
        positions_to_cache: List[str] = [],
        save_input: bool = False,
        save_output: bool = True,
        **kwargs,
    ):
        """
        Run the pipeline with hooks and caching at specified positions.

        This method allows you to register hooks at certain positions in the pipeline and
        cache intermediate inputs and/or outputs at specified positions. Hooks can be used
        for inspecting or modifying the pipeline's execution, and caching stores intermediate
        values for later inspection or use.

        Args:
            *args: Arguments to pass to the pipeline.
            position_hook_dict Dict[str, Union[Callable, List[Callable]]]:
                A dictionary where the keys are the positions in the pipeline, and the values
                are hooks (either a single hook or a list of hooks) to be registered at those positions.
                Each hook should be a callable that accepts three arguments: (module, input, output).
            positions_to_cache (List[str], optional): A list of positions in the pipeline where
                intermediate inputs/outputs should be cached. Defaults to an empty list.
            save_input (bool, optional): If True, caches the input at each specified position.
                Defaults to False.
            save_output (bool, optional): If True, caches the output at each specified position.
                Defaults to True.
            **kwargs: Additional keyword arguments to pass to the pipeline.

        Returns:
            final_output: The final output of the pipeline after execution.
            cache_dict (Dict[str, Dict[str, Any]]): A dictionary where keys are the specified positions
                and values are dictionaries containing the cached 'input' and/or 'output' at each position,
                depending on the flags `save_input` and `save_output`.
        """
        cache_input, cache_output = (
            dict() if save_input else None,
            dict() if save_output else None,
        )
        hooks = [
            self._register_cache_hook(position, cache_input, cache_output)
            for position in positions_to_cache
        ]

        for position, hook in position_hook_dict.items():
            if isinstance(hook, list):
                for h in hook:
                    hooks.append(self._register_general_hook(position, h))
            else:
                hooks.append(self._register_general_hook(position, hook))

        hooks = [hook for hook in hooks if hook is not None]
        output = self.pipe(*args, **kwargs)
        for hook in hooks:
            hook.remove()
        if self.use_hooked_scheduler:
            self.pipe.scheduler.pre_hooks = []
            self.pipe.scheduler.post_hooks = []

        cache_dict = {}
        if save_input:
            for position, block in cache_input.items():
                cache_input[position] = torch.stack(block, dim=1)
            cache_dict["input"] = cache_input

        if save_output:
            for position, block in cache_output.items():
                cache_output[position] = torch.stack(block, dim=1)
            cache_dict["output"] = cache_output

        return output, cache_dict

    def _locate_block(self, position: str):
        """
        Locate the block at the specified position in the pipeline.
        """
        block = self.pipe
        for step in position.split("."):
            if step.isdigit():
                step = int(step)
                block = block[step]
            else:
                block = getattr(block, step)
        return block

    def _register_cache_hook(
        self,
        position: str,
        cache_input: Dict,
        cache_output: Dict,
        unconditional: bool = False,
    ):
        block = self._locate_block(position)

        def hook(module, input, kwargs, output):
            if cache_input is not None:
                if position not in cache_input:
                    cache_input[position] = []
                input_to_cache = retrieve(input, unconditional)
                if len(input_to_cache.shape) == 4:
                    input_to_cache = input_to_cache.view(
                        input_to_cache.shape[0], input_to_cache.shape[1], -1
                    ).permute(0, 2, 1)
                cache_input[position].append(input_to_cache)

            if cache_output is not None:
                if position not in cache_output:
                    cache_output[position] = []
                output_to_cache = retrieve(output, unconditional)
                if len(output_to_cache.shape) == 4:
                    output_to_cache = output_to_cache.view(
                        output_to_cache.shape[0], output_to_cache.shape[1], -1
                    ).permute(0, 2, 1)
                cache_output[position].append(output_to_cache)

        return block.register_forward_hook(hook, with_kwargs=True)

    def _register_cache_hook_grad(
        self,
        position: str,
        cache_input: Dict,
        cache_output: Dict,
        unconditional: bool = False,
    ):
        block = self._locate_block(position)

        def hook(module, input, kwargs, output):
            if cache_input is not None:
                if position not in cache_input:
                    cache_input[position] = []
                input_to_cache = retrieve_grad(input, unconditional)
                if len(input_to_cache.shape) == 4:
                    input_to_cache = (
                        input_to_cache.view(input_to_cache.shape[0], input_to_cache.shape[1], -1)
                        .permute(0, 2, 1)
                    )
                cache_input[position].append(input_to_cache)

            if cache_output is not None:
                if position not in cache_output:
                    cache_output[position] = []
                output_to_cache = retrieve_grad(output, unconditional)
                if len(output_to_cache.shape) == 4:
                    output_to_cache = (
                        output_to_cache.view(output_to_cache.shape[0], output_to_cache.shape[1], -1)
                        .permute(0, 2, 1)
                    )
                cache_output[position].append(output_to_cache)

        return block.register_forward_hook(hook, with_kwargs=True)


    def _register_general_hook(self, position, hook):
        if position == "scheduler_pre":
            if not self.use_hooked_scheduler:
                raise ValueError(
                    "Cannot register hooks on scheduler without using hooked scheduler"
                )
            self.pipe.scheduler.pre_hooks.append(hook)
            return
        elif position == "scheduler_post":
            if not self.use_hooked_scheduler:
                raise ValueError(
                    "Cannot register hooks on scheduler without using hooked scheduler"
                )
            self.pipe.scheduler.post_hooks.append(hook)
            return

        block = self._locate_block(position)
        return block.register_forward_hook(hook)
    
    def _encode_empty_negative_prompt_embeds(
        self,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        texts = [""] * batch_size
        text_inputs = self.pipe.tokenizer(
            texts,
            padding="max_length",
            max_length=seq_len,
            truncation=True,
            return_tensors="pt",
        )

        input_ids = text_inputs.input_ids.to(device)
        attention_mask = text_inputs.attention_mask.to(device)

        if getattr(self.pipe.text_encoder.config, "use_attention_mask", False):
            outputs = self.pipe.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        else:
            outputs = self.pipe.text_encoder(
                input_ids=input_ids,
            )

        negative_prompt_embeds = outputs.last_hidden_state.to(device=device, dtype=dtype)
        return negative_prompt_embeds


    def _prepare_encoder_hidden_states(
        self,
        *,
        prompt=None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        device: torch.device,
        num_images_per_prompt: int = 1,
        guidance_scale: float = 7.5,
    ):
        """
        返回：
            encoder_hidden_states: 给 UNet 用的，若 CFG 开启则已拼接成 [2B, L, D]
            batch_size:            CFG 拼接前的 batch
            prompt_dtype:          文本条件 dtype
        """
        do_cfg = guidance_scale > 1.0

        if prompt is None and prompt_embeds is None:
            raise ValueError("Either `prompt` or `prompt_embeds` must be provided.")

        if prompt is not None and prompt_embeds is not None:
            raise ValueError("Provide only one of `prompt` or `prompt_embeds`, not both.")

        if prompt_embeds is None:
            # 老路径：字符串 prompt
            if isinstance(prompt, str):
                batch_size = 1
            elif isinstance(prompt, list):
                batch_size = len(prompt)
            else:
                raise TypeError("`prompt` must be a string or list of strings.")

            prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(
                prompt=prompt,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                do_classifier_free_guidance=do_cfg,
                negative_prompt=None,
                prompt_embeds=None,
                negative_prompt_embeds=negative_prompt_embeds,
                lora_scale=None,
                clip_skip=None,
            )
        else:
            # 新路径：直接输入 embedding
            if not isinstance(prompt_embeds, torch.Tensor):
                raise TypeError("`prompt_embeds` must be a torch.Tensor.")

            if prompt_embeds.dim() != 3:
                raise ValueError(
                    f"`prompt_embeds` must have shape [B, L, D], got {tuple(prompt_embeds.shape)}"
                )

            prompt_embeds = prompt_embeds.to(device=device)
            batch_size = prompt_embeds.shape[0]

            if negative_prompt_embeds is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(
                    device=device,
                    dtype=prompt_embeds.dtype,
                )
                if negative_prompt_embeds.shape != prompt_embeds.shape:
                    raise ValueError(
                        "`negative_prompt_embeds` must have the same shape as `prompt_embeds`, "
                        f"got {tuple(negative_prompt_embeds.shape)} vs {tuple(prompt_embeds.shape)}"
                    )
            elif do_cfg:
                negative_prompt_embeds = self._encode_empty_negative_prompt_embeds(
                    batch_size=batch_size,
                    seq_len=prompt_embeds.shape[1],
                    device=device,
                    dtype=prompt_embeds.dtype,
                )

        if do_cfg:
            if negative_prompt_embeds is None:
                raise RuntimeError("CFG is enabled, but `negative_prompt_embeds` is None.")
            encoder_hidden_states = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
        else:
            encoder_hidden_states = prompt_embeds

        return encoder_hidden_states, batch_size, prompt_embeds.dtype
    def _prepare_prompt(
        self,
        prompt=None,
        device=torch.device("cuda"),
        num_images_per_prompt=1,
        guidance_scale=7.5,
        num_inference_steps=50,
        generator=None,
        latents=None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
    ):
        ## PREPARE PROMPT from StableDiffusionPipeline ##
        # 0. Default height and width to unet
        height = self.pipe.unet.config.sample_size * self.pipe.vae_scale_factor
        width = self.pipe.unet.config.sample_size * self.pipe.vae_scale_factor

        encoder_hidden_states, batch_size, prompt_dtype = self._prepare_encoder_hidden_states(
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            guidance_scale=guidance_scale,
        )

        timesteps, num_inference_steps = retrieve_timesteps(
            self.pipe.scheduler, num_inference_steps, device, None, None
        )
        
        num_channels_latents = self.unet.config.in_channels
        latents = self.pipe.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_dtype,
            device,
            generator,
            latents,
        )

        extra_step_kwargs = self.pipe.prepare_extra_step_kwargs(generator, 0.0)
        added_cond_kwargs = None
        return encoder_hidden_states, timesteps, latents, extra_step_kwargs, added_cond_kwargs

    def _denoise_loop(
        self,
        timesteps,
        latents,
        guidance_scale,
        extra_step_kwargs,
        added_cond_kwargs,
        encoder_hidden_states,
    ):
        self._num_timesteps = len(timesteps)
        for i, t in enumerate(timesteps):
            # expand the latents if we are doing classifier free guidance
            latent_model_input = (
                torch.cat([latents] * 2) if guidance_scale > 1.0 else latents
            )
            latent_model_input = self.pipe.scheduler.scale_model_input(
                latent_model_input, t
            )

            # predict the noise residual
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=encoder_hidden_states,
                timestep_cond=None,
                cross_attention_kwargs=self.cross_attention_kwargs,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]

            # perform guidance
            if guidance_scale > 1.0:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )

            # compute the previous noisy sample x_t -> x_t-1
            latents = self.pipe.scheduler.step(
                noise_pred, t, latents, **extra_step_kwargs, return_dict=False
            )[0]
        return latents

    def _postprocess_latents(self, latents, output_type, generator):
        if not output_type == "latent":
            image = self.pipe.vae.decode(
                latents / self.pipe.vae.config.scaling_factor,
                return_dict=False,
                generator=generator,
            )[0]
        else:
            image = latents
        do_denormalize = [True] * image.shape[0]

        image = self.pipe.image_processor.postprocess(
            image, output_type=output_type, do_denormalize=do_denormalize
        )

        if output_type == "latent":
            image = image.cpu().numpy()
        return image

    def to(self, *args, **kwargs):
        self.pipe = self.pipe.to(*args, **kwargs)
        return self

    def __getattr__(self, name):
        return getattr(self.pipe, name)

    def __setattr__(self, name, value):
        return setattr(self.pipe, name, value)

    def __call__(self, *args, **kwargs):
        return self.pipe(*args, **kwargs)


class HookedStableDiffusionPipeline(HookedDiffusionAbstractPipeline):
    parent_cls = DiffusionPipeline

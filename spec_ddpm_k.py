import torch
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from diffusers import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps, rescale_noise_cfg
from diffusers.callbacks import PipelineCallback, MultiPipelineCallbacks
from diffusers.image_processor import PipelineImageInput
from diffusers.utils import deprecate

from stopwatch import Stopwatch
from async_wrapper import AsyncModelWrapper
from spec_ddpm_inf import SpecDDPMPipelineOutput, SpeculativeDDPMScheduler



class SpeculativeDDPMPipeline(StableDiffusionPipeline):
    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: List[int] = None,
        sigmas: List[float] = None,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_images_per_prompt: Optional[int] = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        ip_adapter_image: Optional[PipelineImageInput] = None,
        ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guidance_rescale: float = 0.0,
        clip_skip: Optional[int] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        async_unet: AsyncModelWrapper = None,
        stopwatch: Stopwatch = None,
        spec_len: int = 4,
        **kwargs,
    ):
        r"""
        The call function to the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide image generation. If not defined, you need to pass `prompt_embeds`.
            height (`int`, *optional*, defaults to `self.unet.config.sample_size * self.vae_scale_factor`):
                The height in pixels of the generated image.
            width (`int`, *optional*, defaults to `self.unet.config.sample_size * self.vae_scale_factor`):
                The width in pixels of the generated image.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            timesteps (`List[int]`, *optional*):
                Custom timesteps to use for the denoising process with schedulers which support a `timesteps` argument
                in their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is
                passed will be used. Must be in descending order.
            sigmas (`List[float]`, *optional*):
                Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
                their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
                will be used.
            guidance_scale (`float`, *optional*, defaults to 7.5):
                A higher guidance scale value encourages the model to generate images closely linked to the text
                `prompt` at the expense of lower image quality. Guidance scale is enabled when `guidance_scale > 1`.
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide what to not include in image generation. If not defined, you need to
                pass `negative_prompt_embeds` instead. Ignored when not using guidance (`guidance_scale < 1`).
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            eta (`float`, *optional*, defaults to 0.0):
                Corresponds to parameter eta (η) from the [DDIM](https://arxiv.org/abs/2010.02502) paper. Only applies
                to the [`~schedulers.DDIMScheduler`], and is ignored in other schedulers.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noisy latents sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor is generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs (prompt weighting). If not
                provided, text embeddings are generated from the `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs (prompt weighting). If
                not provided, `negative_prompt_embeds` are generated from the `negative_prompt` input argument.
            ip_adapter_image: (`PipelineImageInput`, *optional*): Optional image input to work with IP Adapters.
            ip_adapter_image_embeds (`List[torch.Tensor]`, *optional*):
                Pre-generated image embeddings for IP-Adapter. It should be a list of length same as number of
                IP-adapters. Each element should be a tensor of shape `(batch_size, num_images, emb_dim)`. It should
                contain the negative image embedding if `do_classifier_free_guidance` is set to `True`. If not
                provided, embeddings are computed from the `ip_adapter_image` input argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] instead of a
                plain tuple.
            cross_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the [`AttentionProcessor`] as defined in
                [`self.processor`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            guidance_rescale (`float`, *optional*, defaults to 0.0):
                Guidance rescale factor from [Common Diffusion Noise Schedules and Sample Steps are
                Flawed](https://arxiv.org/pdf/2305.08891.pdf). Guidance rescale factor should fix overexposure when
                using zero terminal SNR.
            clip_skip (`int`, *optional*):
                Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
                the output of the pre-final layer will be used for computing the prompt embeddings.
            callback_on_step_end (`Callable`, `PipelineCallback`, `MultiPipelineCallbacks`, *optional*):
                A function or a subclass of `PipelineCallback` or `MultiPipelineCallbacks` that is called at the end of
                each denoising step during the inference. with the following arguments: `callback_on_step_end(self:
                DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict)`. `callback_kwargs` will include a
                list of all tensors as specified by `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.

        Examples:

        Returns:
            [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] is returned,
                otherwise a `tuple` is returned where the first element is a list with the generated images and the
                second element is a list of `bool`s indicating whether the corresponding generated image contains
                "not-safe-for-work" (nsfw) content.
        """
        with stopwatch.time("pre"):
            callback = kwargs.pop("callback", None)
            callback_steps = kwargs.pop("callback_steps", None)

            if callback is not None:
                deprecate(
                    "callback",
                    "1.0.0",
                    "Passing `callback` as an input argument to `__call__` is deprecated, consider using `callback_on_step_end`",
                )
            if callback_steps is not None:
                deprecate(
                    "callback_steps",
                    "1.0.0",
                    "Passing `callback_steps` as an input argument to `__call__` is deprecated, consider using `callback_on_step_end`",
                )

            if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
                callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

            # 0. Default height and width to unet
            height = height or self.unet.config.sample_size * self.vae_scale_factor
            width = width or self.unet.config.sample_size * self.vae_scale_factor
            # to deal with lora scaling and other possible forward hooks

            # 1. Check inputs. Raise error if not correct
            self.check_inputs(
                prompt,
                height,
                width,
                callback_steps,
                negative_prompt,
                prompt_embeds,
                negative_prompt_embeds,
                ip_adapter_image,
                ip_adapter_image_embeds,
                callback_on_step_end_tensor_inputs,
            )

            self._guidance_scale = guidance_scale
            self._guidance_rescale = guidance_rescale
            self._clip_skip = clip_skip
            self._cross_attention_kwargs = cross_attention_kwargs
            self._interrupt = False

            # 2. Define call parameters
            if prompt is not None and isinstance(prompt, str):
                batch_size = 1
            elif prompt is not None and isinstance(prompt, list):
                batch_size = len(prompt)
            else:
                batch_size = prompt_embeds.shape[0]

            device = self._execution_device

            # 3. Encode input prompt
            lora_scale = self.cross_attention_kwargs.get("scale", None) if self.cross_attention_kwargs is not None else None

            prompt_embeds, negative_prompt_embeds = self.encode_prompt(
                prompt,
                device,
                num_images_per_prompt,
                self.do_classifier_free_guidance,
                negative_prompt,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                lora_scale=lora_scale,
                clip_skip=self.clip_skip,
            )

            # For classifier free guidance, we need to do two forward passes.
            # Here we concatenate the unconditional and text embeddings into a single batch
            # to avoid doing two forward passes
            if self.do_classifier_free_guidance:
                prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

            # print("prompt:", prompt_embeds.size())

            if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
                image_embeds = self.prepare_ip_adapter_image_embeds(
                    ip_adapter_image,
                    ip_adapter_image_embeds,
                    device,
                    batch_size * num_images_per_prompt,
                    self.do_classifier_free_guidance,
                )

            # 4. Prepare timesteps
            timesteps, num_inference_steps = retrieve_timesteps(
                self.scheduler, num_inference_steps, device, timesteps, sigmas
            )

            # 5. Prepare latent variables
            num_channels_latents = self.unet.config.in_channels
            latents = self.prepare_latents(
                batch_size * num_images_per_prompt,
                num_channels_latents,
                height,
                width,
                prompt_embeds.dtype,
                device,
                generator,
                latents,
            )

            # # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
            # extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

            # 6.1 Add image embeds for IP-Adapter
            added_cond_kwargs = (
                {"image_embeds": image_embeds}
                if (ip_adapter_image is not None or ip_adapter_image_embeds is not None)
                else None
            )

            # 6.2 Optionally get Guidance Scale Embedding
            timestep_cond = None
            if self.unet.config.time_cond_proj_dim is not None:
                guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
                timestep_cond = self.get_guidance_scale_embedding(
                    guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
                ).to(device=device, dtype=latents.dtype)

        ########## helper functions for denoising steps ##########
        def _prepare_latent_with_guidance(latents, t):
            latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            return latent_model_input

        def _post_process_latent_with_guidance(noise_pred):
            # perform guidance
            if self.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

            if self.do_classifier_free_guidance and self.guidance_rescale > 0.0:
                # Based on 3.4. in https://arxiv.org/pdf/2305.08891.pdf
                noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=self.guidance_rescale)

            return noise_pred

        def gaussian():
            return torch.randn(latents.shape, generator=generator, device=device, dtype=latents.dtype)

        def _spec_denoise(tidx, xt, mu0_t, nstep, unet_count):
            assert isinstance(tidx, int)

            # 0. if the mu0_t is not available, compute
            if mu0_t is None:
                # print(f"step: {tidx}, recompute mu0")
                timestep = timesteps[tidx]

                with stopwatch.time("model_single"):
                    noise_pred = self.unet(
                        # _prepare_latent_with_guidance(latents, timestep),
                        _prepare_latent_with_guidance(xt, timestep),
                        timestep,
                        encoder_hidden_states=prompt_embeds,
                        timestep_cond=timestep_cond,
                        cross_attention_kwargs=self.cross_attention_kwargs,
                        added_cond_kwargs=added_cond_kwargs,
                        return_dict=False,
                    )[0]
                    noise_pred = _post_process_latent_with_guidance(noise_pred)
                    mu0_t = self.scheduler.pred_original_mean(noise_pred, timestep, xt)
                    unet_count[0] += 1
                    # torch.cuda.synchronize()

            # do not speculate the last step (noise_level=0) to make things simpler
            nstep = min(nstep, len(timesteps) - tidx)
            # print(f"step: {nstep}")

            with stopwatch.time("model_batch.speculate"):
                # 1. sequentially compute previous xt (speculated)
                list_spec_prev_mu = []
                list_g = []
                list_prev_xt = []
                for i in range(nstep):
                    timestep = timesteps[tidx + i]

                    spec_prev_mu = self.scheduler.pred_prev_mean(mu0_t, timestep, xt)
                    g = gaussian()
                    xt = spec_prev_mu + self.scheduler.step_noise_level(timestep) * g

                    list_spec_prev_mu.append(spec_prev_mu)
                    list_g.append(g)
                    list_prev_xt.append(xt)

            with stopwatch.time("model_batch.clear&submit"):
                # async_unet.clear_futures()

                unet_count[0] += 1
                noise_pred_futures = []
                for i in range(nstep):
                    timestep = timesteps[tidx + i]
                    inputs = dict(
                        sample=_prepare_latent_with_guidance(list_prev_xt[i], timestep),
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds,
                        timestep_cond=timestep_cond,
                        cross_attention_kwargs=self.cross_attention_kwargs,
                        added_cond_kwargs=added_cond_kwargs,
                        return_dict=False,
                    )
                    noise_pred_futures.append(async_unet.submit(inputs))

            with stopwatch.time("model_batch.post_submit"):
                # 3. accept or reject
                forward_step = 0
                list_mu0_from_prev_xt = []

                for i in range(nstep):
                    noise_pred = noise_pred_futures[i].result()[0]

                    timestep = timesteps[tidx + i]
                    noise_pred = noise_pred.to("cuda:0")
                    noise_pred = _post_process_latent_with_guidance(noise_pred)

                    mu0_from_prev_xt = self.scheduler.pred_original_mean(
                        noise_pred, timestep, list_prev_xt[i]
                    )
                    list_mu0_from_prev_xt.append(mu0_from_prev_xt)

                    forward_step += 1
                    if i == 0:
                        # print(f"step: {i + tidx}, accepted because it is true")
                        # automatically accept the first one
                        ret_xt = list_prev_xt[0]
                        ret_mu0_t = list_mu0_from_prev_xt[0]
                    else:
                        spec_mu = list_spec_prev_mu[i]
                        real_mu = self.scheduler.pred_prev_mean(
                            list_mu0_from_prev_xt[i - 1], timestep, list_prev_xt[i - 1]
                        )
                        noise_level = self.scheduler.step_noise_level(timestep)
                        if noise_level == 0:
                            prob = 0
                        else:
                            diff = (spec_mu - real_mu) / noise_level
                            prob = torch.exp(-(diff * (diff + 2 * list_g[i])).sum() / 2.0)

                        if torch.rand(1, generator=generator, device=generator.device) < prob:
                            # print(f"step: {i + tidx}, accepted")
                            ret_xt = list_prev_xt[i]
                            ret_mu0_t = list_mu0_from_prev_xt[i]
                        else:
                            # print(f"step: {i + tidx}, rejected")
                            while True:
                                g = gaussian()
                                if noise_level == 0:
                                    prob = 0
                                else:
                                    diff = (real_mu - spec_mu) / noise_level
                                    prob = torch.exp(-(diff * (diff + 2 * g)).sum() / 2.0)

                                if torch.rand(1, generator=generator, device=generator.device) > prob:
                                    ret_xt = real_mu + noise_level * g
                                    break

                            ret_mu0_t = None
                            break

            return ret_xt, ret_mu0_t, forward_step
        ########## end of helper functions for denoising steps ##########

        # 7. Denoising loop
        with stopwatch.time("denoise"):
            num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
            self._num_timesteps = len(timesteps)

            unet_call_count = [0]
            i = 0
            mu0_t = None
            while i < len(timesteps):
                t = timesteps[i]
                latents, mu0_t, forward_step = _spec_denoise(
                    i, latents, mu0_t, spec_len, unet_call_count
                )
                # print(i, forward_step)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    if callback is not None and i % callback_steps == 0:
                        step_idx = i // getattr(self.scheduler, "order", 1)
                        callback(step_idx, t, latents)

                i += forward_step

        # print(f"unet called {unet_call_count[0]} times")

        with stopwatch.time("post"):
            if not output_type == "latent":
                image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False, generator=generator)[0]
                image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)
            else:
                image = latents
                has_nsfw_concept = None

            if has_nsfw_concept is None:
                do_denormalize = [True] * image.shape[0]
            else:
                do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]
            image = self.image_processor.postprocess(image, output_type=output_type, do_denormalize=do_denormalize)

            # Offload all models
            self.maybe_free_model_hooks()

            if not return_dict:
                return (image, has_nsfw_concept)

            return SpecDDPMPipelineOutput(images=image, nsfw_content_detected=has_nsfw_concept, num_step=unet_call_count[0])


@torch.no_grad()
def main(args):
    prompt = "beutiful castle, matte painting"
    model = "stabilityai/stable-diffusion-2"
    device = "cuda"

    dtype = torch.float16
    seed = 42
    generator = torch.Generator(device=device).manual_seed(seed)
    scheduler = SpeculativeDDPMScheduler.from_pretrained(model, subfolder="scheduler", timestep_spacing="trailing")
    pipe = SpeculativeDDPMPipeline.from_pretrained(model, scheduler=scheduler, torch_dtype=dtype)
    pipe = pipe.to(device)

    # async_unet = AsyncModelWrapper(pipe.unet, devices=["cuda:0"] * 2)#, "cuda:2", "cuda:3", "cuda:4"])
    devices = [f"cuda:{i}" for i in range(args.num_gpu)]
    print(f"devices: {devices}")

    async_unet = AsyncModelWrapper(pipe.unet, devices=devices)

    stopwatch = Stopwatch()
    output = pipe(
        [prompt],
        num_inference_steps=50,
        generator=generator,
        async_unet=async_unet,
        stopwatch=stopwatch,
        spec_len=args.spec_len,
    )
    stopwatch.summary()
    print("Warm up done")

    stopwatch = Stopwatch()

    unet_called = []
    if args.num_gen == 1:
        output = pipe(
            [prompt],
            num_inference_steps=1000,
            generator=generator,
            async_unet=async_unet,
            stopwatch=stopwatch,
            spec_len=args.spec_len
        )
        unet_called.append(output.num_step)
        output.images[0].save(f"images/seed{seed}_speclen{args.spec_len}.png")
    else:
        prompts = [
            "A woman stands in the dining area at the table.",
            "A large bear that is sitting on grass.",
            "A bed and a mirror in a small room.",
            "An upside down stop sign by the road.",
            "three teddy bears giving each other a hug",
            "a person on skis makes her way through the snow",
            "A kitchen with a refrigerator, stove and oven with cabinets.",
            "A couple of men play baseball and the batter runs for base.",
            "This woman has just returned a volley in tennis",
            "The people are posing for a group photo.",
        ]
        for i in range(args.num_gen):
            output = pipe(
                [prompts[i]],
                num_inference_steps=1000,
                generator=generator,
                async_unet=async_unet,
                stopwatch=stopwatch,
                spec_len=args.spec_len
            )
            unet_called.append(output.num_step)
            output.images[0].save(f"images/seed{seed}_speclen{args.spec_len}_gen{i}.png")

    stopwatch.summary()
    print(unet_called)
    print(f"Unet called: {np.mean(unet_called):.2f} times, speed up: {1000/np.mean(unet_called):.2f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_gen", type=int, default=1)
    parser.add_argument("--spec_len", type=int, default=4)
    parser.add_argument("--num_gpu", type=int, default=1)
    args = parser.parse_args()

    main(args)

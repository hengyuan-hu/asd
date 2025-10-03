import os
import argparse
import time
from collections import defaultdict

import numpy as np
import torch
from torchvision.datasets import CocoCaptions
import open_clip
from diffusers import DDPMScheduler
from diffusers import StableDiffusionPipeline

from spec_ddpm_inf import SpeculativeDDPMPipeline, SpeculativeDDPMScheduler
from async_wrapper import AsyncModelWrapper
from spec_ddpm_k import SpeculativeDDPMPipeline as ParallelSpeculativeDDPMPipeline
from spec_ddpm_k import SpeculativeDDPMScheduler as ParallelSpeculativeDDPMScheduler
from stopwatch import Stopwatch

# isable tqdm globally
from tqdm import tqdm
from functools import partialmethod

tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

device = torch.device("cuda")


def setup_coco():
    # Change these to path of local COCO dataset:
    coco_root = "data/val2017"
    coco_ann_file = "data/annotations/captions_val2017.json"

    model, _, transform = open_clip.create_model_and_transforms("ViT-g-14", pretrained="laion2b_s34b_b88k")
    tokenizer = open_clip.get_tokenizer("ViT-g-14")
    model.to(device).eval()

    dataset = CocoCaptions(
        root=coco_root,
        annFile=coco_ann_file,
        # transform=transforms,
        target_transform=lambda texts: texts,
    )

    return dataset, model, transform, tokenizer


class ClipEval:
    def __init__(self, model, transform, tokenizer):
        self.model = model
        self.model.eval()
        self.transform = transform
        self.tokenizer = tokenizer

    @torch.no_grad()
    def compute_score(self, text, image):
        image_features = self.model.encode_image(self.transform(image).unsqueeze(0).to(device))
        text_features = self.model.encode_text(self.tokenizer(text).to(device))

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        clip_score = (100.0 * image_features @ text_features.T).sum(dim=-1)
        return clip_score.item()


def show_dataset(dataset):
    print("dataset len:", len(dataset))

    for i, (image, text) in enumerate(dataset):
        print(text)
        save_path = f"vis/coco/dataset_image{i}.png"
        print(f"saving to {save_path}")
        image.save(save_path)

        if i > 10:
            break


def get_caption(dataset, seed=42):
    rng = np.random.default_rng(seed)
    sampled_captions = []
    for _, text_list in dataset:
        sampled = rng.choice(text_list)
        sampled_captions.append(sampled)

    return sampled_captions


def generate_images_and_eval_clip(
    pipe, captions, num_image, clip_eval, save_dir, seed=42, steps=1000, async_unet=None
):
    generator = torch.Generator(device=device).manual_seed(seed)
    stopwatch = Stopwatch()
    stat = defaultdict(list)

    scores = []
    num_steps = []
    for i in range(num_image):
        prompt = captions[i]
        print(f"{i}: {prompt}")

        t = time.time()
        if isinstance(pipe, ParallelSpeculativeDDPMPipeline):
            output = pipe(
                [prompt],
                num_inference_steps=steps,
                generator=generator,
                stopwatch=stopwatch,
                async_unet=async_unet,
                spec_len=len(async_unet.devices),
            )
        elif isinstance(pipe, SpeculativeDDPMPipeline):
            output = pipe([prompt], num_inference_steps=steps, generator=generator, stopwatch=stopwatch)
        else:
            output = pipe([prompt], num_inference_steps=steps, generator=generator)
        time_taken = time.time() - t

        image = output.images[0]
        save_path = os.path.join(save_dir, f"image{i}.png")
        print(f"saving to {save_path}")
        image.save(save_path)

        score = clip_eval.compute_score(prompt, image)
        scores.append(score)
        if isinstance(pipe, SpeculativeDDPMPipeline) or isinstance(pipe, ParallelSpeculativeDDPMPipeline):
            num_step = output.num_step
        else:
            num_step = 1000

        num_steps.append(num_step)
        print(f"score: {score:.4f}, avg score so far: {np.mean(scores):.4f}, step: {num_step}, time: {time_taken:.1f}s")

        stat["score"].append(score)
        stat["step"].append(num_step)

    for k, v in stat.items():
        print(k, ":", np.mean(v))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="pspec")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--num_gen", type=int, default=1)
    parser.add_argument("--spec_len", type=int, default=2)
    parser.add_argument("--save_dir", type=str, default="eval/pspec_len2")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    coco_dataset, clip_model, clip_transform, clip_tokenizer = setup_coco()
    clip_eval = ClipEval(clip_model, clip_transform, clip_tokenizer)

    captions = get_caption(coco_dataset)
    captions = captions[args.skip:]
    print("num captions:", len(captions))
    for i in range(20):
        print(i, ":", captions[i])

    dtype = torch.float16
    model = "stabilityai/stable-diffusion-2"

    async_unet = None
    if args.method == "ddpm":
        scheduler: DDPMScheduler = DDPMScheduler.from_pretrained(
            model, subfolder="scheduler", timestep_spacing="trailing"
        )
        pipe = StableDiffusionPipeline.from_pretrained(model, scheduler=scheduler, torch_dtype=dtype)
        pipe = pipe.to(device)
    elif args.method == "spec":
        scheduler = SpeculativeDDPMScheduler.from_pretrained(model, subfolder="scheduler", timestep_spacing="trailing")
        pipe = SpeculativeDDPMPipeline.from_pretrained(model, scheduler=scheduler, torch_dtype=dtype)
        pipe = pipe.to(device)
    elif args.method == "pspec":
        scheduler = ParallelSpeculativeDDPMScheduler.from_pretrained(
            model, subfolder="scheduler", timestep_spacing="trailing"
        )
        pipe = ParallelSpeculativeDDPMPipeline.from_pretrained(model, scheduler=scheduler, torch_dtype=dtype)
        pipe = pipe.to(device)
        async_unet = AsyncModelWrapper(pipe.unet, devices=["cuda:0"] * args.spec_len)

    generate_images_and_eval_clip(
        pipe, captions, args.num_gen, clip_eval, save_dir=args.save_dir, steps=1000,async_unet=async_unet
    )


if __name__ == "__main__":
    main()

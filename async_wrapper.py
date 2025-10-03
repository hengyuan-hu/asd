import torch
import torch.nn as nn
import concurrent.futures
import copy


class AsyncModelWrapper:
    def __init__(self, model: nn.Module, devices):
        """
        Initialize the async wrapper with a single model and multiple devices.

        Args:
            model (nn.Module): The original PyTorch model.
            devices (list): A list of device strings (e.g., ['cuda:0', 'cuda:1']).
        """
        # Create a copy of the model on each device
        self.devices = devices
        self.model_copies = [copy.deepcopy(model).to(device) for device in devices]

        # Ensure each model copy is in eval mode (for inference)
        for m in self.model_copies:
            m.eval()

        # Executor to run tasks asynchronously
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(devices))

        # Simple round-robin device assignment
        self._next_device_idx = 0

    def _run_inference(self, model, device, inputs):
        """
        Internal helper to run the forward pass on a single device.
        """
        with torch.no_grad():
            # inputs = inputs.to(device)
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    # print(f"move {k} to {device}")
                    inputs[k] = v.to(device)
            # print(inputs.device)
            outputs = model(**inputs)
            # Move result back to CPU (or keep on device if you prefer)
            return outputs

    def submit(self, inputs: dict):
        """
        Submit an inference task for asynchronous execution.

        Args:
            inputs (torch.Tensor): The input tensor.

        Returns:
            Future: A concurrent.futures.Future object whose .result()
                    method returns the inference output.
        """
        # Pick a device using round-robin scheduling
        device_idx = self._next_device_idx
        self._next_device_idx = (self._next_device_idx + 1) % len(self.devices)

        # Get the model copy and device
        model = self.model_copies[device_idx]
        device = self.devices[device_idx]
        # print("to be run on device: ", device)

        # Submit a task to the executor, returning a Future immediately
        future = self.executor.submit(self._run_inference, model, device, inputs)
        return future


def test():
    import time
    from spec_ddpm2 import SpeculativeDDPMPipeline, SpeculativeDDPMScheduler

    model = "stabilityai/stable-diffusion-2"
    dtype = torch.float16
    # generator = torch.Generator(device=device).manual_seed(43)
    scheduler = SpeculativeDDPMScheduler.from_pretrained(model, subfolder="scheduler", timestep_spacing="trailing")
    pipe = SpeculativeDDPMPipeline.from_pretrained(model, scheduler=scheduler, torch_dtype=dtype)

    model = pipe.unet
    device = next(model.parameters()).device
    print("model device", device)

    # devices = ["cuda:1"]
    # devices = ["cuda:0", "cuda:1"]
    # devices = ["cuda:0", "cuda:1"]
    devices = ["cuda:0", "cuda:0"]
    # devices = ["cuda:0", "cuda:1", "cuda:2"]
    wrapper = AsyncModelWrapper(model, devices)

    bsize = 1
    latents = torch.rand(bsize, 4, 96, 96).cuda().half()
    latent_model_input = torch.cat([latents] * 2)  # assume classifier guidance
    # latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
    prompt_embeds = torch.rand(bsize * 2, 77, 1024).cuda().half()
    t = torch.tensor(1).cuda()

    inputs = dict(
        sample=latent_model_input,
        timestep=t,
        encoder_hidden_states=prompt_embeds,
        timestep_cond=None,  # timestep_cond,
        cross_attention_kwargs=None,
        added_cond_kwargs=None,
        return_dict=False,
    )

    # warm up
    for i in range(10):
        t = time.time()
        wrapper.submit(inputs.copy()).result()[0]
        torch.cuda.synchronize(devices[i % len(devices)])
        print(f"warm up: {i}, time takes to get result: {1000 * (time.time() - t)} ms")
    print("-------------------------------")

    for i in range(10):
        print(i)
        t = time.time()

        futs = []
        for device in devices:
            futs.append(wrapper.submit(inputs.copy()))

        print(f"time takes to create {len(futs)} futures: {1000 * (time.time() - t):.4f} ms")

        t = time.time()
        outputs = []
        for i, fut in enumerate(futs):
            outputs.append(fut.result()[0])
            torch.cuda.synchronize(device=devices[i])

        print(f"time takes to get result: {1000 * (time.time() - t):.4f} ms")
        print("-------------------------------")


if __name__ == "__main__":
    test()

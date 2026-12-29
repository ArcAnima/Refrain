"""One seed and one complete set of sampler settings for A/B/C."""


class RefrainCompare:
    CATEGORY = "Refrain"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("A", "B", "C")
    FUNCTION = "sample"
    DESCRIPTION = (
        "Render A, B and C in order using ComfyUI's KSampler and VAE Decode. "
        "Each starts from the same latent and seed. Use Studio for a single image."
    )

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import KSampler

        original = KSampler.INPUT_TYPES()["required"]
        inputs = {name: ("MODEL",) for name in ("model_a", "model_b", "model_c")}
        inputs.update({k: v for k, v in original.items() if k != "model"})
        inputs["vae"] = ("VAE",)
        return {"required": inputs}

    def sample(
        self,
        model_a,
        model_b,
        model_c,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        denoise,
        vae,
    ):
        from nodes import KSampler, VAEDecode

        images = []
        for model in (model_a, model_b, model_c):
            (sample,) = KSampler().sample(
                model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise
            )
            (image,) = VAEDecode().decode(vae, sample)
            images.append(image)
        return tuple(images)

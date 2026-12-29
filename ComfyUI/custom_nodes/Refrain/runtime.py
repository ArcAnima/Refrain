"""Encode only the active reference pictures."""

import comfy.utils


def encode_image(model, vae, image):
    """Keep the aspect ratio within one megapixel on a 16-pixel grid."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("Each Refrain reference socket expects one RGB image.")
    h, w = image.shape[1:3]
    scale = min(1.0, (1024 * 1024 / (w * h)) ** 0.5)
    width, height = max(16, int(w * scale) // 16 * 16), max(16, int(h * scale) // 16 * 16)
    pixels = comfy.utils.common_upscale(
        image.movedim(-1, 1), width, height, "lanczos", "disabled"
    ).movedim(1, -1)
    latent = vae.encode(pixels[..., :3])
    if latent.ndim == 4:
        latent = latent.unsqueeze(2)
    return model.get_model_object("process_latent_in")(latent).detach().cpu()

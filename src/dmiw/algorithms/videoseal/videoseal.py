import torch
from pydantic import Field
from ..base import BaseAlgorithm, BaseAlgorithmSettings
from typing import Literal
from pathlib import Path
from dmiw.utils import TorchImg, resize_torch_img, overlay_difference
from .cfg import setup_model_from_checkpoint

DEFAULT_MODEL_PATH = (
    Path(__file__).parent.parent.parent.parent.parent / "models" / "videoseal"
)
MODEL_FILES = {
    "isp_128": "isp_trained_128.pth",
    "pixelseal": "pixelseal.pth",
    "videoseal_1.0": "y_256b_img.pth",
}


class VideoSealSettings(BaseAlgorithmSettings):
    model_folder: Path = Field(
        DEFAULT_MODEL_PATH,
        description="Путь к директории с весами моделей метода Videoseal",
    )
    algorithm_name: Literal["videoseal"] = "videoseal"
    model: Literal["pixelseal", "isp_128", "videoseal_1.0"] = Field(
        "isp_128", description="Тип модели алгоритма Videoseal"
    )


class VideoSeal(BaseAlgorithm):
    def __init__(
        self,
        model_folder: Path,
        model: str,
        wm_strength: float,
        device: str,
        interpolation_before: str,
        interpolation_after: str,
    ):
        super().__init__()
        self.device = device
        self.wm_strength = wm_strength * 0.2
        self.interpolation_before = interpolation_before
        self.interpolation_after = interpolation_after

        model_file = MODEL_FILES[model]
        self.model = setup_model_from_checkpoint(
            str((model_folder / model_file).resolve())
        )
        self.model = self.model.to(device)
        self.model.eval()
        self.model.compile()

    def embed(self, image, key):
        image = image.to(self.device)
        key = key.to(self.device)
        cover = resize_torch_img(
            image,
            [self.model.img_size, self.model.img_size],
            mode=self.interpolation_before,
        )
        cover_norm = cover.unsqueeze(0)
        cover_input = cover_norm
        if self.model.embedder.yuv:
            cover_input = self.model.rgb2yuv(cover_norm)[:, 0:1]
        with torch.no_grad():
            preds_w = self.model.embedder(cover_input, key.unsqueeze(0))

        if self.model.attenuation is not None:
            self.model.attenuation.to(self.device)
            hmaps = self.model.attenuation.heatmaps(cover_norm)
            preds_w = hmaps * preds_w
        marked_img = cover + preds_w
        return overlay_difference(
            image,
            cover,
            marked_img,
            self.wm_strength,
            resize_mode=self.interpolation_after,
        ).cpu()

    def extract(self, image: torch.Tensor) -> torch.Tensor:
        return (self.extract_scores(image) > 0).to(torch.float32)

    def extract_scores(self, image: torch.Tensor) -> torch.Tensor:
        stego = resize_torch_img(
            TorchImg(image),
            [self.model.img_size, self.model.img_size],
            mode=self.interpolation_before,
        )
        stego_norm = stego.unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model.detector(stego_norm)
        # The detector's first output is the watermark mask.
        return logits.detach()[0, 1:].to(device="cpu", dtype=torch.float32)

"""Model C: deterministic autoencoder based on U-Net, trained from scratch.

The network reconstructs the normal images, and its bottleneck vector z is the embedding used by
the anomaly detector (notebooks/anomalias.ipynb). Config: conf/model/unet_ae.yaml, combinations
in conf/experiment/unet_ae/.

Architecture with a 224x224 input and base_channels = c (every block is two 3x3 conv + BN + ReLU):

    encoder level   resolution   channels
    enc0            224 x 224    c
    enc1            112 x 112    2c
    enc2             56 x 56     4c
    enc3             28 x 28     8c
    enc4             14 x 14     8c
    bottom            7 x 7      8c  -> 1x1 conv to bottleneck_channels -> flatten -> Linear -> z

The decoder mirrors it: Linear -> 7x7 map -> five stages that double the resolution with a transposed
convolution (14, 28, 56, 112, 224) -> 1x1 conv to the 3 channels of the image. The output has no
activation, because the target is the image normalized with the ImageNet mean and std.

Skip connections. In a full U-Net the decoder receives the encoder map of every resolution, so it can
copy the input without going through the bottleneck and z learns nothing useful (in Tarea 03 the full
U-Net reached an AUROC close to 0.5). Two hyperparameters control how much passes outside z:

- skips: resolutions whose encoder map is concatenated in the decoder. [] gives a plain autoencoder
  and [224, 112, 56, 28, 14] the full U-Net.
- skip_dropout: probability, for each training image, of zeroing all of its skip maps. Those images
  have to be reconstructed from z alone, so the bottleneck is always forced to carry the content of
  the image while the skips can still add detail.

During validation and test the module also logs loss_z, the reconstruction error when the skips are
zeroed. Comparing it with loss shows how much of the reconstruction depends on z.

W&B: besides the scalars (train/loss, val/loss, val/loss_z, test/loss, test/loss_z), every
log_images_every epochs the module logs to its W&B run an image "val/reconstrucciones" with the same
num_log_images validation images (evenly spaced over the validation set, which is ordered by category, so
with 10 images there is about one per category) in three rows: original, reconstruction and
reconstruction from z alone.
"""
import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.loggers import WandbLogger
from torchvision.utils import make_grid

from src.models.common import build_optimizers

INPUT_SIZE = 224
LEVEL_RESOLUTIONS = (224, 112, 56, 28, 14)  # resolution of each encoder level (possible skips)
CHANNEL_MULTIPLIERS = (1, 2, 4, 8, 8)       # channels of each level, as multiples of base_channels


class ConvBlock(nn.Sequential):
    """Basic U-Net block: two 3x3 convolutions, each one followed by BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UNetAutoencoder(nn.Module):
    """U-Net encoder and decoder joined by a dense bottleneck of dimension z_dim."""

    def __init__(self, z_dim=128, base_channels=32, bottleneck_channels=32, skips=(14,), skip_dropout=0.0):
        super().__init__()
        unknown = set(skips) - set(LEVEL_RESOLUTIONS)
        if unknown:
            raise ValueError(f"skips {sorted(unknown)} are not encoder resolutions {LEVEL_RESOLUTIONS}")
        if not 0.0 <= skip_dropout < 1.0:
            raise ValueError("skip_dropout must be in [0, 1)")
        self.z_dim = z_dim
        self.skips = sorted(set(skips), reverse=True)
        self.skip_dropout = skip_dropout
        self.channels = [base_channels * m for m in CHANNEL_MULTIPLIERS]
        bottom_size = INPUT_SIZE // 2 ** len(self.channels)  # 7
        flat = bottleneck_channels * bottom_size ** 2

        # Encoder: enc0 works at 224, every next level starts with a 2x2 max pool
        self.pool = nn.MaxPool2d(2)
        self.encoder = nn.ModuleList()
        in_channels = 3
        for channels in self.channels:
            self.encoder.append(ConvBlock(in_channels, channels))
            in_channels = channels
        self.bottom = ConvBlock(self.channels[-1], self.channels[-1])

        # Dense bottleneck: the 7x7 map is reduced to a vector z and expanded back
        self.to_z = nn.Sequential(
            nn.Conv2d(self.channels[-1], bottleneck_channels, 1),
            nn.Flatten(),
            nn.Linear(flat, z_dim),
        )
        self.from_z = nn.Sequential(
            nn.Linear(z_dim, flat),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (bottleneck_channels, bottom_size, bottom_size)),
            nn.Conv2d(bottleneck_channels, self.channels[-1], 1),
            nn.ReLU(inplace=True),
        )

        # Decoder: from 7x7 up to 224x224, the levels in reverse order
        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        in_channels = self.channels[-1]
        for resolution, channels in reversed(list(zip(LEVEL_RESOLUTIONS, self.channels))):
            self.up.append(nn.ConvTranspose2d(in_channels, channels, 2, stride=2))
            block_in = 2 * channels if resolution in self.skips else channels
            self.decoder.append(ConvBlock(block_in, channels))
            in_channels = channels
        self.head = nn.Conv2d(self.channels[0], 3, 1)

    def encode(self, x):
        """Return z [B, z_dim] and the encoder maps used as skips, keyed by resolution."""
        features = {}
        for i, block in enumerate(self.encoder):
            x = block(x if i == 0 else self.pool(x))
            if LEVEL_RESOLUTIONS[i] in self.skips:
                features[LEVEL_RESOLUTIONS[i]] = x
        z = self.to_z(self.bottom(self.pool(x)))
        return z, features

    def decode(self, z, features):
        """Reconstruct the image from z and the skip maps (a zero map means "no information")."""
        x = self.from_z(z)
        for up, block, resolution in zip(self.up, self.decoder, reversed(LEVEL_RESOLUTIONS)):
            x = up(x)
            if resolution in self.skips:
                x = torch.cat([x, features[resolution]], dim=1)
            x = block(x)
        return self.head(x)

    @staticmethod
    def zero_skips(features):
        return {r: torch.zeros_like(f) for r, f in features.items()}

    def forward(self, x):
        z, features = self.encode(x)
        if self.training and self.skip_dropout > 0 and features:
            # The same mask for every skip of an image: either it gets all of them or none
            keep = torch.rand(x.size(0), 1, 1, 1, device=x.device) >= self.skip_dropout
            features = {r: f * keep.to(f.dtype) for r, f in features.items()}
        return self.decode(z, features)


def denormalize(images, mean, std):
    """Undo the ImageNet normalization of a [B, 3, H, W] tensor, clamped to [0, 1]."""
    mean = torch.tensor(mean, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=images.device).view(1, 3, 1, 1)
    return (images.float() * std + mean).clamp(0, 1)


class UNetAutoencoderModule(L.LightningModule):
    """LightningModule of model C. It reconstructs the normal images with the mean squared error.

    The arguments are the keys of conf/model/unet_ae.yaml. optimizer and scheduler are
    functools.partial objects built by Hydra (_partial_: true).
    """

    def __init__(self, name, z_dim, base_channels, bottleneck_channels, skips, skip_dropout,
                 optimizer, scheduler=None, log_images_every=5, num_log_images=10):
        super().__init__()
        # logger=False: src/training.py already logs the full config to W&B.
        # The optimizer and scheduler are partials, they are rebuilt from the config, not from the checkpoint.
        self.save_hyperparameters(logger=False, ignore=["optimizer", "scheduler"])
        self.net = UNetAutoencoder(z_dim, base_channels, bottleneck_channels, skips, skip_dropout)
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self._val_images = None  # first validation images, reconstructed in W&B during training

    def forward(self, x):
        return self.net(x)

    def get_embedding(self, x):
        """Bottleneck vector [B, z_dim], the embedding of the anomaly detector."""
        return self.net.encode(x)[0]

    @torch.no_grad()
    def reconstruct(self, x):
        """Reconstruction with the skips and with z alone (skips zeroed), both [B, 3, H, W]."""
        z, features = self.net.encode(x)
        return self.net.decode(z, features), self.net.decode(z, self.net.zero_skips(features))

    def shared_step(self, batch, stage):
        x = batch["image"]
        if stage == "train":
            loss = F.mse_loss(self(x).float(), x)
            metrics = {"train/loss": loss}
        else:
            z, features = self.net.encode(x)
            loss = F.mse_loss(self.net.decode(z, features).float(), x)
            if features:
                loss_z = F.mse_loss(self.net.decode(z, self.net.zero_skips(features)).float(), x)
            else:
                loss_z = loss  # without skips the reconstruction already comes only from z
            metrics = {f"{stage}/loss": loss, f"{stage}/loss_z": loss_z}
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.shared_step(batch, "val")

    def on_validation_epoch_end(self):
        """Log the reconstructions of the same validation images to W&B (epoch 1 and every N epochs)."""
        every = self.hparams.log_images_every
        epoch = self.current_epoch + 1
        if (not every or self.trainer.sanity_checking or not isinstance(self.logger, WandbLogger)
                or (epoch != 1 and epoch % every)):
            return
        if self._val_images is None:
            val_set = self.trainer.datamodule.val_set
            positions = torch.linspace(0, len(val_set) - 1, self.hparams.num_log_images).round().long().unique()
            self._val_images = torch.stack([val_set[int(i)]["image"] for i in positions])
        x = self._val_images.to(self.device)
        recon, recon_z = self.reconstruct(x)
        hp = self.trainer.datamodule.hparams
        rows = torch.cat([denormalize(t, hp.mean, hp.std) for t in (x, recon, recon_z)])
        grid = make_grid(rows.cpu(), nrow=len(x), padding=2, pad_value=1.0)
        # uint8 [H, W, 3]: W&B reads a float tensor as 0-255 and the image would come out black
        grid = (grid.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
        self.logger.log_image("val/reconstrucciones", [grid], caption=[
            f"epoca {epoch}: fila 1 original, fila 2 reconstruccion, fila 3 reconstruccion solo desde z"])

    def test_step(self, batch, batch_idx):
        self.shared_step(batch, "test")

    def configure_optimizers(self):
        return build_optimizers(self.parameters(), self.optimizer_factory, self.scheduler_factory)

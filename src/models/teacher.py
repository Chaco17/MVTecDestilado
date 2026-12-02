"""Teacher of model B: the full ResNet-18 pretrained on ImageNet with its weights frozen, and a small
classifier over the 10 categories that is the only trained part (fine tuning of the head only).

Config: conf/model/cnn_teacher.yaml. Its trained checkpoint is the teacher of src/models/distill.py.
"""
import lightning as L
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from src.models.common import build_optimizers

STAGES = ("conv1", "conv2_x", "conv3_x", "conv4_x", "conv5_x")


def classifier_head(in_features, num_classes, hidden_dim=256, dropout=0.3):
    """Small FC classifier: in_features -> hidden_dim -> num_classes with ReLU and dropout."""
    return nn.Sequential(nn.Linear(in_features, hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),
                         nn.Linear(hidden_dim, num_classes))


class ResNet18Teacher(nn.Module):
    """Full ResNet-18 with frozen ImageNet weights and a trainable classifier head.

    The stages keep the names of the paper (conv1 to conv5_x) so they can be compared with the student,
    which has the same conv1, conv2_x and conv3_x. The embedding is the average pooling of conv5_x (512).
    """

    embedding_dim = 512

    def __init__(self, num_classes, weights="IMAGENET1K_V1", hidden_dim=256, dropout=0.3):
        super().__init__()
        resnet = resnet18(weights=weights)
        self.conv1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.conv2_x = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.conv3_x = resnet.layer2
        self.conv4_x = resnet.layer3
        self.conv5_x = resnet.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = classifier_head(self.embedding_dim, num_classes, hidden_dim, dropout)
        for name in STAGES:  # frozen backbone: only the head is trained
            getattr(self, name).requires_grad_(False)
            # eval from the start: Lightning restores the mode each module had when training began, so a
            # frozen stage created in train mode would update its BatchNorm statistics with our images
            getattr(self, name).eval()

    def backbone_modules(self):
        return [getattr(self, name) for name in STAGES]

    def forward_features(self, x):
        """Output of every stage, keyed by its name."""
        features = {}
        for name in STAGES:
            x = getattr(self, name)(x)
            features[name] = x
        return features

    def get_embedding(self, x):
        return self.pool(self.forward_features(x)["conv5_x"]).flatten(1)

    def forward(self, x):
        return self.head(self.get_embedding(x))


def freeze_batchnorm(modules):
    """Put frozen modules back in eval mode, so their BatchNorm keeps the ImageNet statistics."""
    for module in modules:
        module.eval()


class TeacherModule(L.LightningModule):
    """LightningModule of the teacher. It trains only the classifier head with cross entropy.

    The arguments are the keys of conf/model/cnn_teacher.yaml.
    """

    def __init__(self, name, num_classes, weights, head, optimizer, scheduler=None):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["optimizer", "scheduler"])
        self.net = ResNet18Teacher(num_classes, weights=weights, **head)
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler

    def train(self, mode=True):
        """Lightning calls model.train() every epoch. The frozen backbone must stay in eval mode."""
        super().train(mode)
        freeze_batchnorm(self.net.backbone_modules())
        return self

    def forward(self, x):
        return self.net(x)

    def get_embedding(self, x):
        return self.net.get_embedding(x)

    def shared_step(self, batch, stage):
        x, y = batch["image"], batch["category"]
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log_dict({f"{stage}/loss": loss, f"{stage}/acc": acc}, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self.shared_step(batch, "test")

    def configure_optimizers(self):
        # Only the classifier head is optimized, the ResNet-18 stays frozen
        return build_optimizers(self.net.head.parameters(), self.optimizer_factory, self.scheduler_factory)

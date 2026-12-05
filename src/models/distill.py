"""Model B student: the same network as model A, trained by distillation from the model B teacher
(the frozen ResNet-18 with its trained classifier, src/models/teacher.py).

The loss combines three terms:

    loss = (1 - alpha) * CE(student, category)
         + alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T))      Hinton et al. (2015)
         + beta * sum_l mean_{b,h,w} 1/2 || F_t / ||F_t|| - F_s / ||F_s|| ||^2   STFPM, Wang et al. (2021)

The Hinton term transfers the predictions of the teacher (its soft probabilities over the categories).
The STFPM term transfers its intermediate feature maps at conv2_x and conv3_x, the stages the student
shares with the teacher. Each STFPM term equals 1 - cos(F_t, F_s) per position.

Config: conf/model/cnn_distill.yaml (inherits from cnn_scratch.yaml).
"""
import lightning as L
import torch
import torch.nn.functional as F

from src.models.cnn import CNNClassifier
from src.models.common import build_optimizers
from src.models.teacher import ResNet18Teacher, freeze_batchnorm
from src.utils import resolve_path


def stfpm_loss(student_features, teacher_features):
    """STFPM loss of one stage: features [B, C, H, W] normalized along C, 1/2 squared L2 per position,
    averaged over the positions and the images. It is computed in float32 (mixed precision is on)."""
    s = F.normalize(student_features.float(), dim=1)
    t = F.normalize(teacher_features.float(), dim=1)
    return 0.5 * (t - s).pow(2).sum(dim=1).mean()


def hinton_loss(student_logits, teacher_logits, temperature):
    """KL divergence between the softened teacher and student distributions, times T^2 so its gradients
    keep the same scale as the cross entropy when T changes (Hinton et al., 2015)."""
    t = temperature
    return F.kl_div(F.log_softmax(student_logits.float() / t, dim=1), F.softmax(teacher_logits.float() / t, dim=1),
                    reduction="batchmean") * t * t


def load_teacher(num_classes, weights, head, checkpoint):
    """Model B teacher with the classifier trained in its own run (checkpoint of TeacherModule)."""
    teacher = ResNet18Teacher(num_classes, weights=weights, **head)
    state = torch.load(resolve_path(checkpoint), map_location="cpu", weights_only=True)["state_dict"]
    teacher.load_state_dict({k.removeprefix("net."): v for k, v in state.items() if k.startswith("net.")})
    return teacher


class DistillModule(L.LightningModule):
    """LightningModule of the model B student.

    The arguments are the keys of conf/model/cnn_distill.yaml:
    teacher   {"weights", "head", "checkpoint"}: architecture and trained checkpoint of the teacher
    distill   {"temperature", "alpha", "feature_weight", "layers"}: hyperparameters of the loss
    The rest are the same as model A.
    """

    # Stages with the same shape in student and teacher (conv1 is left out, as in STFPM)
    COMPARABLE_LAYERS = ("conv2_x", "conv3_x")

    def __init__(self, name, num_classes, head, optimizer, teacher, distill, scheduler=None, z_dim=None):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["optimizer", "scheduler"])
        self.net = CNNClassifier(num_classes, z_dim=z_dim, **head)  # student, random weights
        self.teacher = load_teacher(num_classes, **teacher)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.temperature = distill["temperature"]
        self.alpha = distill["alpha"]
        self.feature_weight = distill["feature_weight"]
        self.layers = list(distill["layers"])
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler

    def train(self, mode=True):
        """Lightning calls model.train() every epoch. The teacher must stay in eval mode, otherwise its
        BatchNorm and dropout would change its outputs."""
        super().train(mode)
        freeze_batchnorm([self.teacher])
        return self

    def forward(self, x):
        return self.net(x)

    def get_embedding(self, x):
        return self.net.get_embedding(x)

    def shared_step(self, batch, stage):
        x, y = batch["image"], batch["category"]
        student = self.net.backbone.forward_features(x)
        logits = self.net.head(self.net.projection(self.net.pool(student["conv3_x"]).flatten(1)))
        with torch.no_grad():
            teacher = self.teacher.forward_features(x)
            teacher_logits = self.teacher.head(self.teacher.pool(teacher["conv5_x"]).flatten(1))

        ce = F.cross_entropy(logits, y)
        kd = hinton_loss(logits, teacher_logits, self.temperature)
        # STFPM of every shared stage is logged, also when it is not trained, to compare the runs
        per_layer = {name: stfpm_loss(student[name], teacher[name]) for name in self.COMPARABLE_LAYERS}
        stfpm = sum(per_layer[name] for name in self.layers)
        loss = (1 - self.alpha) * ce + self.alpha * kd + self.feature_weight * stfpm
        acc = (logits.argmax(dim=1) == y).float().mean()
        agreement = (logits.argmax(dim=1) == teacher_logits.argmax(dim=1)).float().mean()
        metrics = {f"{stage}/loss": loss, f"{stage}/ce": ce, f"{stage}/kd": kd, f"{stage}/distill": stfpm,
                   f"{stage}/acc": acc, f"{stage}/agreement": agreement}
        metrics.update({f"{stage}/distill_{name}": value for name, value in per_layer.items()})
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self.shared_step(batch, "test")

    def configure_optimizers(self):
        # Only the student is optimized, the teacher stays frozen
        return build_optimizers(self.net.parameters(), self.optimizer_factory, self.scheduler_factory)

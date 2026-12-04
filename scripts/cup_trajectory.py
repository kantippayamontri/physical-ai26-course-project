"""LeRobot behavior cloning from an opening wrist image and the measured wrist angle."""
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamConfig
from lerobot.policies.pretrained import PreTrainedPolicy


@PreTrainedConfig.register_subclass("cuptrajectory")
@dataclass
class CupTrajectoryConfig(PreTrainedConfig):
    trajectory_length: int = 595
    settle_steps: int = 30
    normalization_mapping: dict[str, NormalizationMode] = field(default_factory=lambda: {
        key: NormalizationMode.IDENTITY for key in ("VISUAL", "STATE", "ACTION")
    })

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return list(range(self.trajectory_length))

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return AdamConfig()

    def get_scheduler_preset(self):
        return None

    def validate_features(self):
        if self.image_features["observation.images.wrist"].shape != (3, 480, 640):
            raise ValueError("Cup detection uses the native 640 by 480 wrist camera")
        if self.robot_state_feature.shape != (9,) or self.action_feature.shape != (8,):
            raise ValueError("Expected nine joint states and eight action values")


def wrist_features(image, joint_angle):
    """Cup centroids above the visible fingers, followed by measured panda_joint7."""
    red, green, blue = image[:, :375, :].detach().cpu().numpy()
    features = []
    for mask in ((blue - red > .08) & (blue - green > .055),
                 (red - green > .16) & (blue - green > .12)):
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count <= 1 or stats[1:, -1].max() < 20:
            features.extend([np.nan, np.nan])
        else:
            features.extend(centers[1 + stats[1:, -1].argmax()])
    return [*features, float(joint_angle)]


class CupTrajectoryPolicy(PreTrainedPolicy):
    config_class = CupTrajectoryConfig
    name = "cuptrajectory"

    def __init__(self, config):
        super().__init__(config)
        config.validate_features()
        self.coefficients = torch.nn.Parameter(torch.zeros(6, config.trajectory_length, 8))
        self.register_buffer("center", torch.zeros(5))
        self.register_buffer("scale", torch.ones(5))
        self.register_buffer("home", torch.zeros(8))
        self.register_buffer("lower", torch.full((7,), -torch.inf))
        self.register_buffer("upper", torch.full((7,), torch.inf))
        self.reset()

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        self.step = 0
        self.plan = None

    def predict_action_chunk(self, batch, **kwargs):
        wrist = batch["observation.images.wrist"]
        angles = batch["observation.state"][:, 6].detach().cpu().tolist()
        features = self.center.new_tensor([wrist_features(image, q) for image, q in zip(wrist, angles, strict=True)])
        z = torch.nan_to_num((features - self.center) / self.scale).clamp(-3.5, 3.5)
        design = torch.cat((torch.ones_like(z[:, :1]), z), dim=1)
        return torch.einsum("bf,fta->bta", design, self.coefficients)

    def forward(self, batch):
        err = (self.predict_action_chunk(batch) - batch["action"]).square()
        valid = ~batch["action_is_pad"] if "action_is_pad" in batch else torch.ones_like(err[..., 0], dtype=torch.bool)
        return err[valid].mean(), {}

    def select_action(self, batch, **kwargs):
        index = self.step - self.config.settle_steps
        self.step += 1
        if index < 0:
            return self.home.expand(batch["observation.state"].shape[0], -1)
        if self.plan is None:
            prediction = self.predict_action_chunk(batch)
            arm = prediction[..., :7].clamp(self.lower, self.upper)
            gripper = torch.where(prediction[..., 7:] < 0, -1.0, 1.0)
            self.plan = torch.cat((arm, gripper), dim=-1)
        return self.plan[:, min(index, self.config.trajectory_length - 1)]

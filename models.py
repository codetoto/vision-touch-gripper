"""원본 main_script.py와 같은 파라미터 이름/구조. 추론 전용.

학습 입력은 RGB/255, 224x224 PIL bilinear. ImageNet 정규화를 추가하지 않는다.
회귀 출력 채널은 [roughness, hardness, friction]의 학습 데이터 z-score다.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.segmentation import deeplabv3_resnet50, fcn_resnet50


class Backbone(nn.Module):
    def __init__(self, arch, channels):
        super().__init__()
        factory = {"deeplabv3_resnet50": deeplabv3_resnet50,
                   "fcn_resnet50": fcn_resnet50}[arch]
        self.m = factory(weights=None, weights_backbone=None, num_classes=channels)

    def forward(self, x):
        return self.m(x)["out"]


class Head(nn.Module):
    def __init__(self, channels, output_channels, embedding):
        super().__init__()
        if embedding:
            self.log_scale = nn.Parameter(torch.tensor(2.0))
        self.m = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, output_channels, 1),
        )

    def forward(self, x):
        y = self.m(x)
        return F.normalize(y, dim=1) * self.log_scale.exp() if hasattr(self, "log_scale") else y


class PixelModel(nn.Module):
    def __init__(self, arch, channels, output_channels, embedding):
        super().__init__()
        self.backbone = Backbone(arch, channels)
        self.head = Head(channels, output_channels, embedding)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_model(path, arch, embedding, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"체크포인트가 없습니다: {path} (README.md의 Drive 링크 참고)")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    channels = int(state["head.m.0.weight"].shape[0])
    out_channels = int(state["head.m.3.weight"].shape[0])
    if embedding != ("head.log_scale" in state):
        raise ValueError("분할용 파일과 물성 회귀용 파일이 뒤바뀌었습니다.")
    if not embedding and out_channels != 3:
        raise ValueError(f"회귀 출력은 3채널이어야 합니다: {out_channels}")
    model = PixelModel(arch, channels, out_channels, embedding)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    meta = {"file": path.name, "arch": arch, "epoch": checkpoint.get("epoch"),
            "val_loss": checkpoint.get("val_loss"), "out_channels": out_channels}
    return model, meta

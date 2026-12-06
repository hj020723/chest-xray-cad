"""Torchvision backbones with a multi-label classification head."""

from torch import nn
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    densenet121,
    efficientnet_b0,
)

from cxr_cad.constants import NUM_CLASSES, SUPPORTED_MODELS


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a classifier that returns one raw logit per disease."""
    name = model_name.lower()
    if name == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        # Keep EfficientNet dropout ahead of the replacement linear layer.
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}. Choose from {SUPPORTED_MODELS}.")
    if freeze_backbone:
        model.requires_grad_(False)
        model.classifier.requires_grad_(True)
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return total and trainable parameter counts."""
    return (
        sum(parameter.numel() for parameter in model.parameters()),
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    )


def get_parameter_groups(model: nn.Module, backbone_lr: float = 1e-4, classifier_lr: float = 5e-4):
    """Return backbone and classifier groups in optimizer checkpoint order."""
    classifier_params = [
        parameter for parameter in model.classifier.parameters() if parameter.requires_grad
    ]
    classifier_param_ids = {id(parameter) for parameter in classifier_params}
    backbone_params = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in classifier_param_ids
    ]
    return [
        {"params": params, "lr": learning_rate}
        for params, learning_rate in (
            (backbone_params, backbone_lr),
            (classifier_params, classifier_lr),
        )
        if params
    ]

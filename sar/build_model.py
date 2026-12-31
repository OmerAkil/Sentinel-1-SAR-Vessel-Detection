"""Construct the unchanged upstream B4 CircleNet architecture without Hydra."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "vendor"))


def build_model():
    from pytorch_toolbelt.modules.encoders import TimmB4Encoder
    from reference_circlenet.models.centernet_unet import CenterNetUNetModel
    from reference_circlenet.models.heads.decoupled_head import DecoupledHeadGroupNormLateShuffle

    encoder = TimmB4Encoder(pretrained=False, layers=[1, 2, 3, 4], activation="silu")
    encoder.change_input_channels(2)
    head = DecoupledHeadGroupNormLateShuffle(
        channels=256,
        classifier_dim=128,
        objectness_dim=128,
        size_dim=64,
        offset_dim=16,
        dropout_rate=0.1,
        activation="silu",
        num_blocks=3,
    )
    return CenterNetUNetModel(
        encoder=encoder,
        decoder_features=[256, 384, 512],
        head=head,
        box_coder=None,
        activation="silu",
        num_extra_blocks=0,
        block_type="IRBlock",
        upsample_type="shuffle",
    )

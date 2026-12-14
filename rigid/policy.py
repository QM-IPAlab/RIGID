"""OpenVLA-OFT policy components shared by training and evaluation."""

import json

import torch
from peft import PeftModel
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import (
    PrismaticImageProcessor,
    PrismaticProcessor,
)
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
from prismatic.vla.constants import ACTION_DIM, PROPRIO_DIM
from transformers import AutoTokenizer


def load_processor(base):
    return PrismaticProcessor(
        PrismaticImageProcessor.from_pretrained(base),
        AutoTokenizer.from_pretrained(base, trust_remote_code=False),
    )


def load_base(base, device):
    model = OpenVLAForActionPrediction.from_pretrained(
        base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device)
    model.vision_backbone.set_num_images_in_input(2)
    return model


def make_heads(dim):
    proprio = ProprioProjector(llm_dim=dim, proprio_dim=PROPRIO_DIM)
    action = L1RegressionActionHead(
        input_dim=dim, hidden_dim=dim, action_dim=ACTION_DIM
    )
    return proprio, action.to(torch.bfloat16)


def load_heads(checkpoint, dim):
    heads = make_heads(dim)
    for name, module in zip(("proprio_projector", "action_head"), heads):
        files = list(checkpoint.glob(f"{name}--*_checkpoint.pt"))
        if len(files) != 1:
            raise ValueError(f"Expected one {name} checkpoint in {checkpoint}")
        state = torch.load(files[0], map_location="cpu", weights_only=True)
        module.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return heads


def load_policy(base, checkpoint, device):
    model = load_base(base, device)
    model = PeftModel.from_pretrained(
        model, str(checkpoint / "lora_adapter"), torch_dtype=torch.bfloat16
    ).to(torch.bfloat16)
    model.get_base_model().norm_stats = json.loads(
        (checkpoint / "dataset_statistics.json").read_text()
    )
    proprio, action = load_heads(checkpoint, model.llm_dim)
    return (
        model.eval(),
        load_processor(base),
        proprio.to(device, torch.bfloat16).eval(),
        action.to(device).eval(),
    )

"""Fine-tune one RIGID policy per LIBERO suite with torchrun."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from . import SUITES
from .alignment import Alignment, Teacher
from .paths import use_spatial_forcing


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default=SUITES[0])
    parser.add_argument("--base", type=Path, default=Path("ckpts/openvla-7b"))
    parser.add_argument("--teacher", type=Path, default=Path("ckpts/model.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/libero"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=8, help="Examples per GPU")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--shuffle-buffer", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.shuffle_buffer) < 1:
        parser.error("Batch size, step count and shuffle buffer must be positive")
    return args


def batches(args, processor, image_sizes):
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset

    tokenizer = processor.tokenizer
    transform = RLDSBatchTransform(
        ActionTokenizer(tokenizer),
        tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=True,
        use_proprio=True,
    )
    dataset = RLDSDataset(
        args.data,
        args.suite + "_no_noops",
        transform,
        resize_resolution=tuple(image_sizes),
        shuffle_buffer_size=args.shuffle_buffer,
        image_aug=True,
    )
    collate = PaddedCollatorForActionPrediction(
        tokenizer.model_max_length, tokenizer.pad_token_id, padding_side="right"
    )
    return DataLoader(
        dataset, batch_size=args.batch_size, collate_fn=collate, num_workers=0
    )


class Student(nn.Module):
    """Keep all trainable components in a single distributed forward pass."""

    def __init__(self, base, head_dim):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        from .policy import make_heads

        config = LoraConfig(
            r=32,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        self.vla = get_peft_model(base, config)
        self.alignment = Alignment(base.llm_dim, head_dim)
        self.proprio, self.action = make_heads(base.llm_dim)

    def forward(self, batch, weights, offset):
        from prismatic.training.train_utils import (
            get_current_action_mask,
            get_next_actions_mask,
        )
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK

        labels = batch["labels"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.vla(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"].bfloat16(),
                labels=labels,
                output_hidden_states=True,
                proprio=batch["proprio"],
                proprio_projector=self.proprio,
                use_film=False,
            )
        # The projected sequence ends with one proprioceptive token. Use the
        # one-token shift of the training implementation for visual features.
        prefix = out.projector_features.size(1)
        tokens = out.hidden_states[24][:, 2 : 2 + prefix - 1]
        geometry = self.alignment(tokens, weights, offset)
        text = out.hidden_states[-1][:, prefix:-1]
        mask = get_current_action_mask(labels[:, 1:]) | get_next_actions_mask(
            labels[:, 1:]
        )
        features = text[mask].reshape(
            labels.size(0), NUM_ACTIONS_CHUNK * ACTION_DIM, -1
        )
        prediction = self.action.predict_action(features.bfloat16())
        action = nn.functional.l1_loss(prediction, batch["actions"].bfloat16())
        return action, geometry


class EMA:
    """Track the trainable parameters in FP32 on the saving rank."""

    def __init__(self, params):
        self.params = params
        self.shadow = [p.detach().float().clone() for p in params]

    @torch.no_grad()
    def update(self):
        for avg, p in zip(self.shadow, self.params):
            avg.mul_(0.999).add_(p.float(), alpha=0.001)

    @torch.no_grad()
    def save(self, student, directory, step, statistics):
        from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

        directory.mkdir(exist_ok=False, parents=True)
        previous = [p.clone() for p in self.params]
        try:
            if step >= 1000:
                for p, avg in zip(self.params, self.shadow):
                    p.copy_(avg)
            student.vla.save_pretrained(directory / "lora_adapter")
            for name, module in [
                ("action_head", student.action),
                ("proprio_projector", student.proprio),
            ]:
                torch.save(
                    module.state_dict(), directory / f"{name}--{step}_checkpoint.pt"
                )
            save_dataset_statistics(statistics, directory)
        finally:
            for p, value in zip(self.params, previous):
                p.copy_(value)


def lr_factor(step):
    if step < 1000:
        return step / 1000
    return 0.1 if step >= 20000 else 1.0


def train(args, device):
    import tensorflow as tf
    from vggt.utils.load_fn import preprocess_normed_images

    from .policy import load_base, load_processor

    rank = dist.get_rank()
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tf.random.set_seed(seed)
    processor = load_processor(args.base)
    base = load_base(args.base, device)
    teacher = Teacher(args.teacher).eval().to(device)
    student = Student(base, teacher.head_dim).to(device).train()
    net = DistributedDataParallel(
        student, device_ids=[device.index], find_unused_parameters=True
    )
    lora = [p for p in student.vla.parameters() if p.requires_grad]
    heads = [
        p
        for m in (student.action, student.alignment, student.proprio)
        for p in m.parameters()
    ]
    params = lora + heads
    optimizer = torch.optim.AdamW(
        [
            {"params": lora, "weight_decay": 0.0},
            {"params": heads, "weight_decay": 0.01},
        ],
        lr=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    if rank == 0:
        ema = EMA(params)
    loader = batches(args, processor, base.config.image_sizes)
    for step, batch in enumerate(loader, start=1):
        images = preprocess_normed_images(
            batch["pixel_values"], processor.image_processor, 2
        )
        weights, offset = teacher(images.to(device))
        inputs = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        optimizer.zero_grad(set_to_none=True)
        action, geometry = net(inputs, weights, offset)
        loss = action + 0.5 * geometry
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if rank == 0:
            if step >= 1000:
                ema.update()
            if step == 1 or step % 10 == 0:
                print(
                    f"step={step} action={action.item():.5f} geometry={geometry.item():.5f}",
                    flush=True,
                )
        if step % 10000 == 0 or step == args.steps:
            if rank == 0:
                directory = args.output / f"{args.suite}--{step}_chkpt"
                ema.save(student, directory, step, loader.dataset.dataset_statistics)
            dist.barrier()
        if step == args.steps:
            break


def main():
    args = arguments()
    use_spatial_forcing()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

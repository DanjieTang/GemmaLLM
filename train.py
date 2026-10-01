"""Train on coding tasks, image annotations, Wikipedia, or legacy token arrays."""

import argparse
from collections.abc import Callable, Iterator
from itertools import cycle, islice
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import ConcatDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from generate import generate
from lazy_dataloader import (
    RESPONSE_MARKER, AnnotationDataset, CodingDataset, WikipediaDataset,
    prepare_annotation_dataset, prepare_coding_dataset, prepare_dataset,
    prepare_mixed_dataset, prepare_wikipedia_dataset,
)
from model import VLM


def parse_bool(value: str) -> bool:
    """Accept explicit boolean values from sweep commands and the CLI."""
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def build_parser() -> argparse.ArgumentParser:
    """Build the shared training CLI, allowing other trainers to add options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coding_dir", type=Path, default=None,
                        help="Prepared coding-only corpus; excludes other data sources.")
    parser.add_argument("--train_on_prompt", type=parse_bool, nargs="?", const=True,
                        default=False, help="With --coding_dir, also train on prompt tokens "
                                            "through '### Response' instead of only the "
                                            "response and EOS; accepts true/false.")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Parent of paired dataset folders (default: data).")
    parser.add_argument("--wikipedia_dir", type=Path, default=None,
                        help="Wikipedia shard root; combine with --data_root for mixed training.")
    parser.add_argument("--wikipedia_languages", nargs="+", default=["all"],
                        help="Wikipedia language folders, or all (default: all).")
    parser.add_argument("--train_folders", nargs="+", default=["train", "OpenImageV7_train"])
    parser.add_argument("--val_folders", nargs="+", default=["val", "OpenImageV7_val"])
    parser.add_argument("--tokenizer_path", default=str(Path.home() / "models/gemma-4-E2B-it"))
    parser.add_argument("--train_path", default=None,
                        help="Legacy rectangular token array; requires --val_path.")
    parser.add_argument("--val_path", default=None,
                        help="Legacy validation array; requires --train_path.")
    parser.add_argument("--train_image_paths", default=None)
    parser.add_argument("--val_image_paths", default=None)
    parser.add_argument("--embeddings_path", default="data/gemma-4-31B-it-embeddings.pt")
    parser.add_argument("--clip_model_id", default="openai/clip-vit-large-patch14")
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--num_layer", type=int, default=3)
    parser.add_argument("--max_context_length", type=int, default=256)
    parser.add_argument("--pad_to_max_length", type=parse_bool, nargs="?", const=True,
                        default=False, help="Pad every batch to --max_context_length "
                                            "instead of its longest sample; accepts true/false.")
    parser.add_argument("--projection_dim", type=int, default=512)
    parser.add_argument("--expansion_factor", type=int, default=16)
    parser.add_argument("--head_dim", type=int, default=64)
    parser.add_argument("--q_head", type=int, default=8)
    parser.add_argument("--kv_head", type=int, default=4)
    parser.add_argument("--dropout_ratio", type=float, default=0.1)
    parser.add_argument("--theta", type=int, default=10000,
                        help="Base used for rotary position embeddings.")
    parser.add_argument("--use_moe", type=parse_bool, nargs="?", const=True,
                        default=False, help="Enable MoE; accepts true/false.")
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--load_balancing_loss_weight", type=float, default=1e-2)
    parser.add_argument("--fine_tuning", type=parse_bool, nargs="?", const=True,
                        default=False, help="Train only LoRA parameters; accepts true/false.")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--init_checkpoint", type=Path, default=None,
                        help="Load model weights before training (matching architecture required).")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit examples per source per split for smoke tests.")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Limit batches per training/validation epoch for smoke tests.")
    parser.add_argument("--image_inference_every", type=int, default=0,
                        help="Generate one validation image annotation every N training "
                             "iterations across epochs; 0 (default) disables previews.")
    parser.add_argument("--text_inference_every", type=int, default=0,
                        help="Continue one validation text sample every N training "
                             "iterations across epochs; 0 (default) disables previews. "
                             "Coding prompts end at '### Response'; other text uses "
                             "its first half.")
    parser.add_argument("--inference_max_new_tokens", type=int, default=256,
                        help="Maximum generated tokens per preview, capped by model context.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--project", default=None)
    parser.add_argument("--entity", default=None)
    parser.add_argument("--run_name", default=None)
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser):
    """Validate shared training settings before loading models or datasets."""
    for name in ("epochs", "batch_size", "max_context_length", "num_layer",
                 "max_samples", "max_steps", "projection_dim", "q_head",
                 "kv_head", "head_dim", "expansion_factor", "theta",
                 "num_experts", "lora_rank", "inference_max_new_tokens"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name} must be positive.")
    if args.num_workers < 0:
        parser.error("--num_workers cannot be negative.")
    if args.image_inference_every < 0:
        parser.error("--image_inference_every cannot be negative.")
    if args.text_inference_every < 0:
        parser.error("--text_inference_every cannot be negative.")
    if not 0 <= args.dropout_ratio <= 1:
        parser.error("--dropout_ratio must be between 0 and 1.")
    if (not math.isfinite(args.load_balancing_loss_weight)
            or args.load_balancing_loss_weight < 0):
        parser.error("--load_balancing_loss_weight must be finite and nonnegative.")
    if args.lora_alpha < 0:
        parser.error("--lora_alpha cannot be negative.")
    if args.use_moe and args.num_experts < 2:
        parser.error("--use_moe requires at least two experts for top-2 routing.")
    if args.projection_dim != args.q_head * args.head_dim:
        parser.error("projection_dim must equal q_head * head_dim.")
    if args.kv_head < 1 or args.q_head % args.kv_head or args.head_dim % 2:
        parser.error("q_head must be divisible by kv_head and head_dim must be even.")
    legacy = args.train_path is not None or args.val_path is not None
    wikipedia = args.wikipedia_dir is not None
    coding = args.coding_dir is not None
    if coding and (legacy or wikipedia or args.data_root is not None
                   or args.train_image_paths or args.val_image_paths):
        parser.error("--coding_dir cannot be combined with other data sources.")
    if args.train_on_prompt and not coding:
        parser.error("--train_on_prompt requires --coding_dir.")
    if wikipedia and (legacy or args.train_image_paths or args.val_image_paths):
        parser.error("--wikipedia_dir cannot be combined with legacy token/image arrays.")
    if args.wikipedia_languages != ["all"]:
        if "all" in args.wikipedia_languages:
            parser.error("Use --wikipedia_languages all alone, or list individual languages.")
        if not wikipedia:
            parser.error("--wikipedia_languages requires --wikipedia_dir.")
        if len(set(args.wikipedia_languages)) != len(args.wikipedia_languages):
            parser.error("--wikipedia_languages must be distinct.")
    if legacy and (args.train_path is None or args.val_path is None):
        parser.error("Legacy training requires both --train_path and --val_path.")
    if legacy and args.pad_to_max_length:
        parser.error("--pad_to_max_length does not apply to legacy fixed-width arrays.")
    if legacy and args.data_root is not None:
        parser.error("Choose --data_root or legacy --train_path/--val_path.")
    if not legacy and not wikipedia and not coding and args.data_root is None:
        args.data_root = "data"
    if args.data_root is not None and (args.train_image_paths or args.val_image_paths):
        parser.error("--data_root discovers image paths; omit image-path manifests.")
    return args


def parse_args(argv: list[str] | None = None):
    parser = build_parser()
    return validate_args(parser.parse_args(argv), parser)


def unpack_batch(batch):
    """Keep support for the original fixed-size NumPy array datasets."""
    if isinstance(batch, (tuple, list)):
        data, image_paths = batch
        return data, [path or None for path in image_paths]
    return batch, [None] * batch.shape[0]


def prepare_batch(batch, device: str) -> dict:
    if isinstance(batch, dict):
        return {key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()}
    tokens, images = unpack_batch(batch)
    tokens = tokens.long().to(device)
    return {"input_ids": tokens[:, :-1], "labels": tokens[:, 1:],
            "attention_mask": None, "image_paths": images}


def iter_validation_images(dataset) -> Iterator[str]:
    """Read paired image paths without loading annotations; support legacy pairs too."""
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            yield from iter_validation_images(child)
    elif isinstance(dataset, (CodingDataset, WikipediaDataset)):
        return
    elif isinstance(dataset, AnnotationDataset):
        for _, image_path in dataset.samples:
            yield image_path
    else:
        for sample in dataset:
            if isinstance(sample, (tuple, list)) and sample[1]:
                yield sample[1]


def iter_validation_texts(dataset) -> Iterator[torch.Tensor]:
    """Yield token IDs of text-only samples lazily; image annotations are skipped."""
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            yield from iter_validation_texts(child)
    elif isinstance(dataset, (CodingDataset, WikipediaDataset)):
        for index in range(len(dataset)):
            yield dataset[index][0]
    elif not isinstance(dataset, AnnotationDataset):
        for sample in dataset:
            if not isinstance(sample, (tuple, list)):
                yield sample
            elif not sample[1]:
                yield sample[0]


def repeat_forever(make_iterator: Callable[[], Iterator]) -> Iterator:
    """Restart an iterator after each pass without caching items like itertools.cycle."""
    while True:
        empty = True
        for item in make_iterator():
            empty = False
            yield item
        if empty:
            return


def split_text_prompt(token_ids: torch.Tensor, tokenizer,
                      max_context_length: int) -> tuple[list[int], str]:
    """Return (prompt IDs, reference text) for a validation text preview.

    Coding tasks are prompted with BOS and everything through RESPONSE_MARKER,
    as at inference; other text is prompted with its first half.
    """
    ids = token_ids.tolist()
    text = tokenizer.decode(ids, skip_special_tokens=True)
    marker = text.find(RESPONSE_MARKER)
    if ids[0] == tokenizer.bos_token_id and marker >= 0:
        end = marker + len(RESPONSE_MARKER)
        prompt = [tokenizer.bos_token_id] + tokenizer.encode(
            text[:end], add_special_tokens=False)
        return prompt[:max_context_length], text[end:]
    half = min(max(1, len(ids) // 2), max_context_length)
    return ids[:half], tokenizer.decode(ids[half:], skip_special_tokens=True)


def print_image_inference(model: VLM, tokenizer, image_path: str, step: int,
                          max_new_tokens: int) -> None:
    """Decode from BOS and the image only; generate restores the training mode."""
    tokens = generate(model, image_path, tokenizer.bos_token_id,
                      tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                      max_new_tokens=max_new_tokens, temperature=0.0)
    annotation = tokenizer.decode(tokens, skip_special_tokens=True)
    with tqdm.external_write_mode():
        print(f"\n[Inference | iteration {step}] Image: {image_path}\n"
              f"Generated annotation: {annotation}", flush=True)


def print_text_inference(model: VLM, tokenizer, token_ids: torch.Tensor, step: int,
                         max_new_tokens: int) -> None:
    """Greedily continue a validation text prompt and show the reference beside it."""
    prompt, reference = split_text_prompt(token_ids, tokenizer, model.max_context_length)
    tokens = generate(model, None, tokenizer.bos_token_id, tokenizer.eos_token_id,
                      pad_token_id=tokenizer.pad_token_id, max_new_tokens=max_new_tokens,
                      temperature=0.0, prompt_ids=prompt)
    with tqdm.external_write_mode():
        print(f"\n[Text inference | iteration {step}]\n"
              f"Prompt: {tokenizer.decode(prompt, skip_special_tokens=True)}\n"
              f"Generated: {tokenizer.decode(tokens, skip_special_tokens=True)}\n"
              f"Reference: {reference}", flush=True)


def build_inference_callbacks(args: argparse.Namespace, model: VLM, tokenizer,
                              loader) -> tuple[Callable[[int], None] | None,
                                               Callable[[int], None] | None]:
    """Return (image, text) preview callbacks over loader.dataset, or None if off."""
    image_callback = text_callback = None
    if args.image_inference_every:
        if args.data_root or args.val_image_paths:
            image_paths = cycle(iter_validation_images(loader.dataset))

            def image_callback(step: int) -> None:
                image_path = next(image_paths, None)
                if image_path is None:
                    tqdm.write("Image inference skipped: no validation images available.")
                    return
                print_image_inference(model, tokenizer, image_path, step,
                                      args.inference_max_new_tokens)
        else:
            print("Image inference disabled: text-only validation has no images.")
    if args.text_inference_every:
        texts = repeat_forever(lambda: iter_validation_texts(loader.dataset))

        def text_callback(step: int) -> None:
            token_ids = next(texts, None)
            if token_ids is None:
                tqdm.write("Text inference skipped: no validation text available.")
                return
            print_text_inference(model, tokenizer, token_ids, step,
                                 args.inference_max_new_tokens)
    return image_callback, text_callback


def run_inference_previews(step: int, image_every: int,
                           image_callback: Callable[[int], None] | None,
                           text_every: int,
                           text_callback: Callable[[int], None] | None) -> None:
    """Run each enabled preview whose interval divides the global training step."""
    for every, callback in ((image_every, image_callback), (text_every, text_callback)):
        if every and step % every == 0 and callback is not None:
            callback(step)


def run_epoch(model, loader, device: str, optimizer=None, scheduler=None,
              max_steps: int | None = None, *, start_step: int = 0,
              image_inference_every: int = 0,
              image_inference_callback: Callable[[int], None] | None = None,
              text_inference_every: int = 0,
              text_inference_callback: Callable[[int], None] | None = None) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    limit = min(len(loader), max_steps) if max_steps else len(loader)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(tqdm(
                islice(loader, limit), total=limit,
                desc="Training" if training else "Validating"), start=start_step + 1):
            batch = prepare_batch(batch, device)
            labels = batch.pop("labels")
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, auxiliary_loss = model(batch.pop("input_ids"), **batch)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   labels.reshape(-1), ignore_index=-100)
            if training:
                (loss + auxiliary_loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            count = (labels != -100).sum().item()
            total_loss += loss.item() * count
            total_tokens += count
            # Release the batch logits before allocating the generation cache.
            del logits, loss, auxiliary_loss
            if training:
                run_inference_previews(step, image_inference_every, image_inference_callback,
                                       text_inference_every, text_inference_callback)
    if total_tokens == 0:
        raise ValueError("Dataset contains no target tokens.")
    return total_loss / total_tokens


def save_training_checkpoint(path: Path, model: VLM, model_config: dict,
                             tokenizer_path: str, special_ids: dict,
                             optimizer, scheduler, epoch: int, loss: float) -> None:
    """Save model construction details so inference requires no architecture flags."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({
        "model_state_dict": model.state_dict(), "model_config": model_config,
        "tokenizer_path": str(Path(tokenizer_path).expanduser().resolve()),
        "special_token_ids": special_ids, "epoch": epoch, "loss": loss,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }, temporary)
    temporary.replace(path)


def main():
    args = parse_args()
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(Path(args.tokenizer_path).expanduser(),
                                              local_files_only=True)
    special_ids = {name: getattr(tokenizer, name) for name in
                   ("bos_token_id", "eos_token_id", "pad_token_id")}
    if any(value is None for value in special_ids.values()):
        raise ValueError("Tokenizer must define BOS, EOS, and PAD IDs.")
    model_config = dict(
        num_layer=args.num_layer, max_context_length=args.max_context_length,
        word_embeddings_tensor=str(Path(args.embeddings_path).expanduser().resolve()),
        projection_dim=args.projection_dim, expansion_factor=args.expansion_factor,
        head_dim=args.head_dim, q_head=args.q_head, kv_head=args.kv_head,
        dropout_ratio=args.dropout_ratio, theta=args.theta,
        use_moe=args.use_moe, num_experts=args.num_experts,
        load_balancing_loss_weight=args.load_balancing_loss_weight,
        fine_tuning=args.fine_tuning, lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        clip_model_id=args.clip_model_id,
    )
    model = VLM(**model_config, device=args.device).to(args.device)
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint.expanduser(),
                                map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    if args.fine_tuning:
        model.begin_fine_tunning()
    if max(tokenizer.get_vocab().values()) >= model.vocabulary_size:
        raise ValueError("Tokenizer IDs exceed the embedding matrix vocabulary.")
    if args.coding_dir is not None:
        train_loader, val_loader = prepare_coding_dataset(
            args.coding_dir, args.batch_size, args.max_context_length,
            model.vocabulary_size, tokenizer, num_workers=args.num_workers,
            max_samples=args.max_samples,
            pad_to_max_length=args.pad_to_max_length,
            train_on_prompt=args.train_on_prompt,
        )
    elif args.wikipedia_dir is not None and args.data_root:
        train_loader, val_loader = prepare_mixed_dataset(
            args.data_root, args.train_folders, args.val_folders,
            args.wikipedia_dir, args.wikipedia_languages, args.batch_size,
            args.max_context_length, model.vocabulary_size, tokenizer,
            num_workers=args.num_workers, max_samples=args.max_samples,
            pad_to_max_length=args.pad_to_max_length,
        )
    elif args.wikipedia_dir is not None:
        train_loader, val_loader = prepare_wikipedia_dataset(
            args.wikipedia_dir, args.wikipedia_languages, args.batch_size,
            args.max_context_length, model.vocabulary_size, tokenizer,
            num_workers=args.num_workers, max_samples=args.max_samples,
            pad_to_max_length=args.pad_to_max_length,
        )
    elif args.data_root:
        train_loader, val_loader = prepare_annotation_dataset(
            args.data_root, args.train_folders, args.val_folders, args.batch_size,
            args.max_context_length, model.vocabulary_size, **special_ids,
            num_workers=args.num_workers, max_samples=args.max_samples,
            pad_to_max_length=args.pad_to_max_length,
        )
    else:
        train_loader, val_loader = prepare_dataset(
            args.train_path, args.val_path, args.batch_size, args.batch_size,
            args.train_image_paths, args.val_image_paths,
        )
    image_callback, text_callback = build_inference_callbacks(
        args, model, tokenizer, val_loader)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(train_loader), args.max_steps) if args.max_steps else len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(total_steps * 0.01)
    def lr_scale(step):
        if step < warmup_steps:
            return max(0.01, (step + 1) / warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_scale)
    run = None
    if args.project is not None and args.entity is not None:
        import wandb
        run = wandb.init(project=args.project, entity=args.entity, name=args.run_name,
                         config={key: str(value) if isinstance(value, Path) else value
                                 for key, value in vars(args).items()})
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, args.device, optimizer, scheduler,
                               args.max_steps, start_step=global_step,
                               image_inference_every=args.image_inference_every,
                               image_inference_callback=image_callback,
                               text_inference_every=args.text_inference_every,
                               text_inference_callback=text_callback)
        global_step += steps_per_epoch
        val_loss = run_epoch(model, val_loader, args.device, max_steps=args.max_steps)
        print(f"Epoch {epoch}: Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f}")
        output = args.output_dir / "latest.pt"
        save_training_checkpoint(output, model, model_config, args.tokenizer_path,
                                 special_ids, optimizer, scheduler, epoch, val_loss)
        print(f"Checkpoint saved: {output}")
        if run:
            run.log({"Training Loss": train_loss, "Val loss": val_loss, "epoch": epoch})
    if run:
        run.finish()


if __name__ == "__main__":
    main()

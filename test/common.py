from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def parse_completion_args(parser: ArgumentParser) -> Namespace:
    parser.add_argument("--prompt", help="Generate once instead of prompting interactively.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--cache", action=BooleanOptionalAction, default=True,
        help="Use the inference cache (default: enabled).",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not 0.0 <= args.temperature <= 1.0:
        parser.error("--temperature must be between 0 and 1")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt must contain text")
    return args


def load_completion_files(
    config: dict, model_name: str
) -> tuple[PreTrainedTokenizerBase, dict[str, torch.Tensor]]:
    save_dir = Path(config["save"]["model_save_dir"])
    checkpoint = save_dir / config["save"]["ckpt"]
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint}. Run train.py --model {model_name} first."
        )

    tokenizer = AutoTokenizer.from_pretrained(save_dir, local_files_only=True)
    tokenizer.truncation_side = "left"
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    return tokenizer, state_dict


def run_completions(
    generate: Callable[..., torch.Tensor],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_seq_len: int,
    args: Namespace,
) -> None:
    if max_seq_len < 2:
        raise ValueError("max_seq_len must leave room for a prompt and a generated token")
    max_new_tokens = min(args.max_new_tokens, max_seq_len - 1)

    while True:
        prompt = args.prompt
        try:
            if prompt is None:
                prompt = input("Enter a prompt (blank to quit): ")
        except EOFError:
            return
        if not prompt.strip():
            return

        token_ids = tokenizer(
            prompt,
            truncation=True,
            max_length=max_seq_len - max_new_tokens,
            return_tensors="pt",
        )["input_ids"].to(device)
        output = generate(
            token_ids,
            TEMPERATURE=args.temperature,
            MAX_SEQ_LEN=token_ids.size(1) + max_new_tokens,
            EOS_TOKEN_ID=tokenizer.eos_token_id,
            USE_CACHE=args.cache,
        )
        completion = tokenizer.decode(output[0].tolist(), skip_special_tokens=True)
        print(f"Completion: {completion}")
        if args.prompt is not None:
            return

"""Merge an M3Diff LoRA checkpoint into its base model."""

import argparse

from llava.mm_utils import get_model_name_from_path
from llava.model.builder import load_pretrained_model


def merge_lora(args: argparse.Namespace) -> None:
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, _, _ = load_pretrained_model(
        args.model_path,
        args.model_base,
        model_name,
        device_map="cpu",
    )

    model.save_pretrained(args.save_model_path)
    tokenizer.save_pretrained(args.save_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path", type=str, required=True, help="Path to the LoRA model checkpoint"
    )
    parser.add_argument("--model-base", type=str, required=True, help="Path to the base model")
    parser.add_argument(
        "--save-model-path", type=str, required=True, help="Path to save the merged model"
    )

    args = parser.parse_args()

    merge_lora(args)

"""
Preprocess the HotpotQA dataset (distractor config) to veRL-compatible parquet format.

Each row schema:
  data_source          str   – "hotpotqa/hotpot_qa" (used for reward routing)
  prompt               list  – [{"role": "user", "content": "<background + question>"}]
  ability              str   – "qa"
  reward_model         dict  – {"style": "rule", "ground_truth": "<answer>"}
  extra_info           dict  – metadata (split, index, type, level, answer)

Usage:
  python scripts/prepare_data.py --save_dir data/hotpotqa
"""

import argparse
import os

import datasets


INSTRUCTION = (
    "Answer the question based on the background above. "
    "Output only the answer, as concisely as possible."
)


def build_background(context: dict) -> str:
    """
    Concatenate all context paragraphs into a Background block.

    context = {
        "title":     ["Title1", "Title2", ...],   # 10 entries
        "sentences": [["s1", "s2"], ["s3"], ...],  # 10 lists of sentences
    }
    """
    parts = []
    for title, sentences in zip(context["title"], context["sentences"]):
        paragraph = " ".join(sentences).strip()
        parts.append(f"[{title}]\n{paragraph}")
    return "Background:\n\n" + "\n\n".join(parts)


def make_map_fn(split: str):
    def process_fn(example: dict, idx: int) -> dict:
        background = build_background(example["context"])
        question = example["question"].strip()
        content = f"{background}\n\nQuestion: {question}\n{INSTRUCTION}"

        return {
            "data_source": "hotpotqa/hotpot_qa",
            "prompt": [{"role": "user", "content": content}],
            "ability": "qa",
            "reward_model": {
                "style": "rule",
                "ground_truth": example["answer"].strip(),
            },
            "extra_info": {
                "split": split,
                "index": idx,
                "answer": example["answer"].strip(),
                "question": question,
                "type": example["type"],
                "level": example["level"],
            },
        }

    return process_fn


def main():
    parser = argparse.ArgumentParser(description="Prepare HotpotQA parquet files for veRL")
    parser.add_argument(
        "--save_dir",
        default="data/hotpotqa",
        help="Directory to save train.parquet and val.parquet",
    )
    parser.add_argument(
        "--config",
        default="distractor",
        choices=["distractor", "fullwiki"],
        help="HotpotQA dataset config to use",
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=None,
        help="Limit training examples (None = all ~90k)",
    )
    parser.add_argument(
        "--val_size",
        type=int,
        default=None,
        help="Limit validation examples (None = all ~7.4k)",
    )
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Loading hotpotqa/hotpot_qa ({args.config})...")
    dataset = datasets.load_dataset("hotpotqa/hotpot_qa", args.config)

    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]

    if args.train_size is not None:
        train_dataset = train_dataset.select(range(args.train_size))
    if args.val_size is not None:
        val_dataset = val_dataset.select(range(args.val_size))

    print(f"Train size: {len(train_dataset)}, Validation size: {len(val_dataset)}")

    print("Processing train split...")
    train_dataset = train_dataset.map(
        function=make_map_fn("train"),
        with_indices=True,
        remove_columns=train_dataset.column_names,
        desc="Processing train",
    )

    print("Processing validation split...")
    val_dataset = val_dataset.map(
        function=make_map_fn("validation"),
        with_indices=True,
        remove_columns=val_dataset.column_names,
        desc="Processing validation",
    )

    train_path = os.path.join(args.save_dir, "train.parquet")
    val_path = os.path.join(args.save_dir, "val.parquet")

    train_dataset.to_parquet(train_path)
    val_dataset.to_parquet(val_path)

    print(f"Saved train → {train_path}")
    print(f"Saved val   → {val_path}")

    # Quick sanity check
    import pandas as pd
    sample = pd.read_parquet(train_path).iloc[0]
    print("\n--- Sample row ---")
    print("data_source :", sample["data_source"])
    print("ability     :", sample["ability"])
    print("ground_truth:", sample["reward_model"]["ground_truth"])
    print("prompt[:200]:", sample["prompt"][0]["content"][:200])


if __name__ == "__main__":
    main()

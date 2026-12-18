
import argparse
import torch

from unsloth import FastVisionModel, get_chat_template
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-VL using LoRA")

    # Model arguments
    parser.add_argument("--model_name", type=str,
                        default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    parser.add_argument("--dataset_name", type=str,
                        default="knc6/microscopygpt-c2db-stem")
    parser.add_argument("--load_in_4bit", action="store_true", default=True)

    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--use_rslora", action="store_true")
    parser.add_argument("--target_modules", type=str, default="all-linear")

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=47)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--max_grad_norm", type=float, default=0.3)
    parser.add_argument("--logging_steps", type=int, default=1)

    # Optimizer and scheduler
    parser.add_argument("--optim", type=str, default="adamw_torch_fused")
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")

    # Other arguments
    parser.add_argument("--seed", type=int, default=7961)
    parser.add_argument("--random_state", type=int, default=7961)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--save_strategy", type=str, default="steps")
    parser.add_argument("--save_steps", type=int, default=10)

    return parser.parse_args()


def convert_to_conversation(sample):
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": sample["question"]},
                {"type": "image", "image": sample["image"]},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": sample["answer"]}
            ],
        },
    ]
    return {"messages": conversation}


def main():

    args = parse_args()

    # Load dataset
    dataset = load_dataset(args.dataset_name)

    converted_dataset = [
        convert_to_conversation(sample)
        for sample in dataset["train"]
    ]

    # Load model
    model, processor = FastVisionModel.from_pretrained(
        args.model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing="unsloth",
    )

    # LoRA configuration
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,

        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        random_state=args.seed,
        loftq_config=None,
        target_modules=args.target_modules,
        use_rslora=args.use_rslora,
    )

    FastVisionModel.for_training(model)

    # Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=converted_dataset,
        processing_class=processor,
        data_collator=UnslothVisionDataCollator(model, processor),

        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,

            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},

            max_grad_norm=args.max_grad_norm,
            warmup_ratio=args.warmup_ratio,
            max_steps=args.max_steps,

            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,

            save_strategy=args.save_strategy,
            save_steps=args.save_steps,

            optim=args.optim,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,

            seed=args.seed,
            output_dir=args.output_dir,
            report_to="none",

            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=args.max_length,
        ),
    )

    trainer_stats = trainer.train()

    print(trainer_stats)


if __name__ == "__main__":
    main()

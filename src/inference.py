"""
Inference script for the Qwen Indian Automotive fine-tuning project.
"""

import torch
from unsloth import FastModel

BASE_MODEL = "unsloth/Qwen3.5-0.8B"

# Update this after downloading your LoRA adapter.
ADAPTER_PATH = "chitrakshsuri/qwen35-indian-cars-lora"

def load_model():
    model, tokenizer = FastModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=2048,
        load_in_4bit=False,
    )

    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    model.eval()
    return model, tokenizer


def ask(model, tokenizer, question):
    messages = [{"role": "user", "content": question}]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.get_input_embeddings().weight.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )

    return answer.strip()


if __name__ == "__main__":
    model, tokenizer = load_model()

    while True:
        question = input("\nYou: ")

        if question.lower() in ("exit", "quit"):
            break

        print("Assistant:", ask(model, tokenizer, question))

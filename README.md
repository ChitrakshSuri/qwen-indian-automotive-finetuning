# 🚗 Qwen Indian Automotive Fine-Tuning

<p align="center">
  <strong>Fine-tuning Qwen3.5-0.8B to understand the Indian automotive market using LoRA and Unsloth.</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/chitrakshsuri/qwen35-indian-cars-lora">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-LoRA%20Adapter-yellow" alt="Hugging Face Model">
  </a>
  <img src="https://img.shields.io/badge/Model-Qwen3.5--0.8B-blue" alt="Base Model">
  <img src="https://img.shields.io/badge/Fine--Tuning-LoRA-green" alt="LoRA">
  <img src="https://img.shields.io/badge/Framework-Unsloth-orange" alt="Unsloth">
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-orange" alt="Google Colab">
</p>

---

## 📌 Overview

Can a small language model be fine-tuned to answer questions about cars available in India?

This project explores that idea by fine-tuning **Qwen3.5-0.8B** on a custom Indian automotive dataset using **Low-Rank Adaptation (LoRA)** and **Unsloth**.

The goal is to build a lightweight model that can answer questions about Indian car models, their specifications, fuel options, engines, transmissions, seating capacity, and market status.

The project also explores the limitations of fine-tuning small language models, particularly when dealing with factual accuracy and changing information.

## 🎯 Project Objectives

- Fine-tune a small language model for a specific knowledge domain.
- Prepare a custom dataset focused on the Indian automotive market.
- Use LoRA to reduce the number of trainable parameters.
- Train efficiently using Google Colab and an NVIDIA Tesla T4 GPU.
- Compare the behaviour of the base model and fine-tuned model.
- Evaluate whether fine-tuning improves domain-specific responses.

## 🧠 Model Details

| Component | Configuration |
|---|---|
| Base model | [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B) |
| Fine-tuning framework | Unsloth |
| Fine-tuning technique | LoRA |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| LoRA dropout | 0 |
| Maximum sequence length | 2048 |
| Quantization during training | Disabled |
| Training platform | Google Colab |
| GPU | NVIDIA Tesla T4 (15.6 GB VRAM) |

## 📊 Dataset

The project uses a custom JSONL dataset containing **411 prompt-completion examples** covering 33 Indian-market car model profiles.

Topics covered include:

- Car body styles and segments
- Engine specifications
- Fuel types
- Transmission options
- Seating capacity
- Model availability and discontinuation
- Basic buyer-oriented comparisons

Dataset format:

```json
{
  "prompt": "What fuel options are available for the Hyundai Creta?",
  "completion": "The recorded fuel options are petrol and diesel."
}
```

Dataset location: `data/india_cars_multimodel_finetuning_dataset_2026.jsonl`

**Dataset note:** This is an experimental seed dataset. Its automotive facts have not all been independently verified. It should not be treated as an authoritative or fully current vehicle specification database.

## ⚙️ Training Configuration

The model was fine-tuned using LoRA with the following training setup:

| Parameter | Value |
|---|---:|
| Epochs | 3 |
| Training steps | 141 |
| Per-device batch size | 2 |
| Gradient accumulation steps | 4 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Training examples | 411 |
| Train/validation split | 90/10 |
| Random seed | 3407 |
| Training hardware | NVIDIA Tesla T4 |

### Training Metrics

| Metric | Result |
|---|---:|
| Final logged training loss | 0.3982 |
| Final validation loss | 0.3027 |
| Mean token accuracy | 0.9045 |
| Training duration | Approximately 3 hours 17 minutes |

These are training-run metrics, not proof of factual accuracy or generalisation to unseen car questions.

## 📉 Observations and Learnings

During evaluation, the fine-tuned model showed that lower training and validation loss does not necessarily translate into reliable factual answers.

Some observed issues included:

- Incorrect answers about discontinued models.
- Confusion between sedan and SUV categories.
- Incorrect fuel and transmission information.
- Hallucinated vehicle variants and specifications.
- Difficulty overriding certain associations learned during pretraining.

One important observation was that the model could still incorrectly claim that the Maruti Suzuki Ciaz was available as a new car, despite the training dataset explicitly containing examples describing its discontinuation.

This highlights an important distinction:

**Fine-tuning can influence model behaviour, but it does not guarantee factual recall.**

For information that changes frequently, such as prices, variants, and availability, combining an LLM with a verified database or RAG pipeline may be more suitable.

## 📁 Repository Structure

```text
qwen-indian-automotive-finetuning/
│
├── data/
│   └── india_cars_multimodel_finetuning_dataset_2026.jsonl
│
├── notebooks/
│   └── fine_tune_qwen_3_5_0_8B.ipynb
│
├── src/
│   ├── inference.py
│   └── evaluate.py
│
├── results/
│   ├── training_metrics.json
│   └── evaluation_results.json
│
├── .gitignore
├── README.md
└── requirements.txt
```

Some planned files may be added as the project develops.

## 🤗 Fine-Tuned Model

The trained LoRA adapter is hosted on Hugging Face:

**[Qwen3.5 Indian Cars LoRA Adapter](https://huggingface.co/chitrakshsuri/qwen35-indian-cars-lora)**

The adapter is not a standalone model. It requires the original Qwen3.5-0.8B base model.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ChitrakshSuri/qwen-indian-automotive-finetuning.git

cd qwen-indian-automotive-finetuning
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For the original training workflow, use a compatible CUDA-enabled environment and the Unsloth installation instructions.

### 3. Load the fine-tuned adapter

The adapter can be loaded from Hugging Face using PEFT:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "unsloth/Qwen3.5-0.8B"
adapter_model = "chitrakshsuri/qwen35-indian-cars-lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_model)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype="auto",
    device_map="auto"
)

model = PeftModel.from_pretrained(model, adapter_model)
```

Model loading compatibility depends on the installed Transformers version and Qwen3.5 architecture support. The original training notebook uses Unsloth's `FastModel` interface.

## 🛠️ Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- Unsloth
- Google Colab
- Hugging Face Hub

## 🔮 Future Improvements

- Expand the dataset with verified automotive specifications.
- Improve dataset diversity and reduce repetitive examples.
- Build a dedicated evaluation benchmark.
- Compare base and fine-tuned model performance systematically.
- Experiment with different LoRA ranks and training configurations.
- Explore Retrieval-Augmented Generation (RAG) for up-to-date automotive information.
- Build an interactive interface for testing the model.

## 👨‍💻 Author

**Chitraksh Suri**

Software Engineer | Generative AI | LLMs | AI Agents

- GitHub: [@ChitrakshSuri](https://github.com/ChitrakshSuri)
- Hugging Face: [@chitrakshsuri](https://huggingface.co/chitrakshsuri)

---

<p align="center">
  Built as a hands-on exploration of fine-tuning small language models for domain-specific tasks.
</p>

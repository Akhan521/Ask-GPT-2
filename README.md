# Ask-GPT-2

I wanted to see how much a small language model could improve at one task with a little fine-tuning. I picked question answering because it's easy to tell whether the model actually answered.

My project fine-tunes DistilGPT-2, a small version of GPT-2, to answer questions using about 1,000 examples from the [Guanaco QA dataset](https://huggingface.co/datasets/mlabonne/guanaco-llama2-1k).

---

## What This Project Covers

-  Fine-tuned `distilgpt2` on a small Q&A dataset
-  Compared outputs before and after fine-tuning
-  Packaged a Colab demo for quick experimentation
-  Deployed model to Hugging Face Hub for public access

---

## Why Fine-Tune It?

GPT-2 was trained to continue text, so it doesn't naturally answer questions. Without fine-tuning, it struggles with structure, relevance and clarity. A small set of question-and-answer examples teaches it to actually answer.

Before fine-tuning, GPT-2 tends to:
- Continue the question as if it's part of a story, rather than answering it
- Give vague or unrelated completions
- Repeat keywords from the prompt without providing meaningful information

---

## What I Learned

- How to fine-tune Hugging Face models using `trl` and `SFTTrainer`
- How to evaluate output differences from training
- How to manage model loading and deployment
- How to structure a reproducible ML workflow for others to try

---

## Try It Yourself

You can play with the base and fine-tuned models in this interactive Colab demo:

[Colab Demo Notebook](https://colab.research.google.com/drive/1mIY6XrOPOAuhILn_oL9H4j_Y_bPvQio-?usp=sharing)  

---

## How It Works

The code is split into a few small files:

- `train.py`: fine-tunes the model using Hugging Face's TRL (Transformer Reinforcement Learning) library
- `inference.py`: run a prompt with either the base or fine-tuned model
- `generate.py`: handles generation configuration, text generation, and sampling
- `model.py`, `data_loader.py`: utilities for loading models and datasets

Upon executing `train.py`, your trained model artifacts will be stored in the `logs/` directory locally.
> If you wish to simply try out my fine-tuned model (no training necessary), you can do so via my publicly-accessible model on Hugging Face Hub.

---

## Limitations & Next Steps

While fine-tuning helps, this is still a small model with limited reasoning power:

- Answers may lack accuracy or depth
- No formal evaluation metrics are included
- Full fine-tuning was used; LoRA or QLoRA could reduce compute costs
- Dataset is small (~1k examples)

Future improvements to my project could explore smarter evaluation, parameter-efficient tuning, or comparing other model architectures.

---
## Getting Started Locally

To run this project on your own machine, follow these steps below:

### Prerequisites

- Python
- Git
- A GPU (recommended for training, not required)
- `pip` or `virtualenv` (recommended)

### Setup Instructions

#### 1. Clone the Repository
```bash
git clone https://github.com/Akhan521/Ask-GPT-2.git
cd Ask-GPT-2
```

#### 2. (Optional) Create + Activate a Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate  # On Mac: source .venv/bin/activate
```

#### 3. Install Project Dependencies
```bash
# All necessary modules for running this project.
pip install -r requirements.txt
```

#### Option A: Fine-Tune Locally
```bash
# This will fine-tune distilgpt2 on the Guanaco QA dataset
# and save your model + tokenizer inside the logs/ directory.
python -m src.train
```

#### Option B: Skip Training - Use Fine-Tuned Model from Hugging Face Hub

You can load my already fine-tuned model directly:
 - This is handled automatically in `inference.py`.


#### 4. Run Inference + Compare Outputs
```bash
# Run prompts against both the base and fine-tuned models
# and compare their generated responses side-by-side.
python -m src.inference
```
- If you're loading your locally fine-tuned model from `logs/`, be sure to set `use_local_finetuned` to `True` in `inference.py`.
---

## Reaching Out

Thank you for reading about my project and sharing your time with me!

- Feel free to reach out via [GitHub](https://github.com/Akhan521) or connect on [LinkedIn](https://www.linkedin.com/in/aamir-khan-aak521/) if you have any feedback for me or would like to chat with me!

- You can also view my portfolio here: [Portfolio](https://aamir-khans-portfolio.vercel.app/)

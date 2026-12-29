# 🧠 MCQ Solver: Multiple-Choice Question Answering with Transformers & LLMs

Fine-tuned **ELECTRA-Large** and **4-bit QLoRA Qwen2.5 (1.5B & 3B)** models to pick the correct answer from five options (A–E), benchmarked against classical and neural baselines, combined in a weighted probability ensemble, and deployed with an interactive **Streamlit** app.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](http://mcq-transformers-solver.streamlit.app/)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/24f2002314/electra-mcq-solver)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

## 🖥️ Demo

![Demo 1: Entering a question and five answer choices](demo/demo1.png)

![Demo 2: Predicted answer and top-three predictions](demo/demo2.png)

---

## 📌 Overview

Given a question and five candidate answers (`A`–`E`), the pipeline predicts the most likely answer and returns ranked predictions with confidence scores. The dataset is predominantly science-focused (physics and biological sciences), and performance is evaluated using **MAP@3** and **Accuracy**.

🏆 **Best validation score: MAP@3 = 0.760604 | Accuracy = 0.659431** (**0.45 ELECTRA-Large + 0.55 Qwen2.5-3B QLoRA** ensemble).

The project progresses from simple heuristics and classical NLP baselines to a custom feed-forward ANN, encoder-based multiple-choice fine-tuning, and 4-bit QLoRA causal LLM fine-tuning.

## 🔬 Approach

1. **EDA & Data Preparation**:
   - Null-value verification, answer-class distribution check (slight bias toward `B`, lowest toward `D`), length-bias analysis, token length profiling (`100–200` chars typical), and stopword-filtered word clouds.
   - Duplicate prompts were intentionally retained after empirically improving leaderboard performance.
   - 80/20 train/validation split (`random_state` fixed).
2. **Feature Engineering**:
   - Prompt/option character lengths, prompt–option word overlap counts, special-option flags (`none/all of the above`), and per-row option length ranks.
3. **Baselines**:
   - **Longest-Length Heuristic**
   - **TF-IDF Similarity** (prompt–option cosine similarity)
   - **Word2Vec Similarity** (lightweight Word2Vec embeddings trained on train text)
   - **Custom ANN (`MCQANN`)** over TF-IDF, Word2Vec, length, and engineered features
4. **Transformer & LLM Fine-Tuning**:
   - **ELECTRA-Large (`AutoModelForMultipleChoice`)**: fine-tuned on an augmented training set (options shuffled and relabelled) with `fp16`, cosine/warmup schedule (`lr=2e-5`, 2 epochs), saved in `models/final-models/electra-best`.
   - **Qwen2.5-1.5B-Instruct (4-bit NF4 QLoRA via PEFT & `bitsandbytes`)**: trained to score `A`–`E` next-token logits (`make_prompt`), adapter saved in `models/final-models/qwen-best`.
   - **Qwen2.5-3B-Instruct (4-bit NF4 QLoRA via PEFT & `bitsandbytes`)**: trained with the same causal-LM `A`–`E` scoring setup, adapter saved in `models/final-models/qwen-4b`.
5. **Final Ensemble (`inference_notebook.ipynb`)**:
   - Weighted probability blend of softmaxed logits: **`0.45 * ELECTRA-Large + 0.55 * Qwen2.5-3B QLoRA`**.

## 📊 Results (80/20 Validation Split)

| Model | Val MAP@3 | Val Accuracy |
|---|---|---|
| **Ensemble (ELECTRA-Large + Qwen2.5-3B)** | **0.760604** | **0.659431** |
| Qwen2.5-3B QLoRA | 0.751372 | 0.643713 |
| Qwen2.5-1.5B QLoRA | 0.731163 | 0.613772 |
| ELECTRA-Large | 0.689122 | 0.564371 |
| Custom ANN (`MCQANN`) | 0.460080 | 0.308383 |
| Longest-Length Heuristic | 0.453967 | 0.304641 |
| Word2Vec Similarity | 0.380863 | 0.220060 |
| TF-IDF Similarity | 0.379865 | 0.230539 |

## 🗂️ Project Structure

```
├── app.py                                   # Streamlit inference app
├── requirements.txt
├── inference_notebook.ipynb                 # Final evaluation & ensemble inference notebook
├── training.ipynb                           # Earlier unified notebook (EDA → baselines → fine-tuning)
├── training/
│   ├── electra_large_training.ipynb         # ELECTRA-Large multiple-choice training notebook
│   └── qwen_1.5b_4b_training.ipynb          # Qwen2.5-1.5B & Qwen2.5-3B QLoRA training notebook
├── milestones/                              # Course milestone notebooks (1–5)
├── demo/                                    # App screenshots
└── models/
    ├── Electra-best-model/                  # Earlier ELECTRA checkpoint
    ├── Roberta-Best-Model/                  # Earlier RoBERTa checkpoint
    └── final-models/                        # Final models used in inference_notebook.ipynb (Git LFS)
        ├── electra-best/                    # Fine-tuned ELECTRA-Large weights & tokenizer
        ├── qwen-best/                       # Qwen2.5-1.5B QLoRA adapter & tokenizer
        └── qwen-4b/                         # Qwen2.5-3B QLoRA adapter & tokenizer
```

## 🚀 Run Locally

```bash
git clone https://github.com/chay123-crypto/mcq-solver-transformers.git
cd mcq-solver-transformers
pip install -r requirements.txt
streamlit run app.py
```

> **Note on `inference_notebook.ipynb`:** Running the 4-bit Qwen2.5 models requires `bitsandbytes>=0.46.1`, `peft`, and a CUDA GPU (`pip install -U bitsandbytes>=0.46.1`).

## 🖥️ Using the App

1. Enter a question and five options (or click **Load Sample Question**).
2. Click **Solve**.
3. Get the predicted answer, its confidence, and the top-3 predictions.

## 🛠️ Tech Stack

Python · PyTorch · Hugging Face Transformers · PEFT (QLoRA) · `bitsandbytes` · scikit-learn · Gensim (Word2Vec) · Pandas / NumPy / Matplotlib · Streamlit · Git LFS

## 📚 Context

Built as the Deep Learning & Generative AI project for the **IIT Madras BS in Data Science** program.

## 👤 Author

**Sai Chaithanya**

---

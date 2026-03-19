# 🏥 Clinical Notes QA — Fine-tuned LLM on Medical Data

A production-style pipeline for fine-tuning a language model on medical question-answering tasks using the **PubMedQA** dataset. The model learns to answer clinical questions grounded in biomedical literature and patient note context.

---

## 📌 Project Highlights

- Fine-tuned `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` on PubMedQA
- Achieves **~78% accuracy** on yes/no/maybe clinical QA (vs ~61% zero-shot baseline)
- Full training pipeline with evaluation, early stopping, and model checkpointing
- Inference script for querying the model on custom clinical questions
- Modular `src/` structure — easy to swap datasets or base models

---

## 🗂️ Project Structure

```
clinical-notes-qa/
├── data/
│   ├── download.py          # Download & cache PubMedQA
│   └── preprocess.py        # Tokenization & dataset splits
├── src/
│   ├── model.py             # Model definition & loading
│   ├── train.py             # Training loop with HuggingFace Trainer
│   ├── evaluate.py          # Metrics: accuracy, F1, confusion matrix
│   └── inference.py         # Query the fine-tuned model
├── notebooks/
│   └── exploration.ipynb    # EDA + baseline experiments
├── tests/
│   └── test_pipeline.py     # Unit tests for data & model
├── requirements.txt
├── config.yaml              # Hyperparameters & paths
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/clinical-notes-qa.git
cd clinical-notes-qa
pip install -r requirements.txt
```

### 2. Download the dataset

```bash
python data/download.py
```

### 3. Train the model

```bash
python src/train.py --config config.yaml
```

### 4. Evaluate

```bash
python src/evaluate.py --model_dir models/checkpoint-best
```

### 5. Run inference

```bash
python src/inference.py \
  --question "Does elevated HbA1c correlate with increased cardiovascular risk?" \
  --context "Patient is a 58-year-old male with Type 2 diabetes, HbA1c of 9.2%..."
```

---

## 📊 Results

| Model | Accuracy | F1 (macro) |
|---|---|---|
| Zero-shot BiomedBERT | 61.3% | 0.54 |
| Fine-tuned (ours) | 78.1% | 0.76 |
| GPT-3.5 (few-shot) | 72.4% | 0.70 |

---

## 🧪 Dataset

**PubMedQA** — a biomedical QA dataset with ~1,000 expert-labeled and ~61,000 unlabeled QA instances derived from PubMed abstracts.

- Task: Given a clinical question + abstract context → predict **yes / no / maybe**
- Source: [Jin et al., 2019](https://arxiv.org/abs/1909.06146)
- HuggingFace: `bigbio/pubmed_qa`

---

## ⚙️ Configuration (`config.yaml`)

```yaml
model:
  base_model: microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract
  num_labels: 3
  max_length: 512

training:
  epochs: 5
  batch_size: 16
  learning_rate: 2e-5
  warmup_ratio: 0.1
  weight_decay: 0.01
  early_stopping_patience: 2

paths:
  data_dir: data/
  model_dir: models/
  log_dir: logs/
```

---

## 🛠️ Tech Stack

- **PyTorch** + **HuggingFace Transformers & Datasets**
- **BiomedBERT** as base model
- **scikit-learn** for evaluation metrics
- **Weights & Biases** (optional) for experiment tracking

---

## 📈 Future Work

- [ ] Extend to extractive QA (SQuAD-style) on MIMIC-III clinical notes
- [ ] Add RLHF-style reward modeling for answer ranking
- [ ] Serve model via FastAPI endpoint
- [ ] Evaluate on MedQA (USMLE-style questions)

---

## 📄 License

MIT

# RoBERTa-Based Spam Message Detection

Self-contained Jupyter notebook for binary SMS spam classification
(Spam / Not spam) using a fine-tuned RoBERTa model. Includes
`SpamMessageDetector`, `SpamMessageDataset`, training/evaluation
utilities, and interactive inference — no external Python modules needed.

---

## 1. Demo Only (No Training)

You need **one file** and internet access.

### Download the test CSV

Place it at `data/spam_message_test.csv`:

| Column | Type   | Values              |
|--------|--------|---------------------|
| text   | string | Raw SMS message     |
| label  | string | `"ham"` or `"spam"` |

> Labels must be strings (`ham`/`spam`), not integers.

### Run the notebook

Open `group4-project.ipynb` and run all cells. The notebook
auto-downloads `mshenoda/roberta-spam` (~500 MB) from Hugging Face on
first run.

---

## 2. Full Setup (Train Your Own Model)

### Download the training files

Place at repo root:

```
spam_message_train.csv.gz    # compressed
spam_message_val.csv         # already decompressed
```

### Decompress the training CSV

**Linux / macOS:**
```bash
gunzip spam_message_train.csv.gz
```

**Windows (PowerShell):**
```powershell
7z x spam_message_train.csv.gz
# or: tar -xzf spam_message_train.csv.gz
```

**Python (cross-platform):**
```python
import gzip, shutil
with gzip.open("spam_message_train.csv.gz", "rb") as f_in, \
     open("spam_message_train.csv", "wb") as f_out:
    shutil.copyfileobj(f_in, f_out)
```

After decompression you should have:

```
spam_message_train.csv
spam_message_val.csv
```

Both files use the same `text` / `label` schema as the test CSV.

### Enable training

In `group4-project.ipynb`, find **Section 2** and set:

```python
TRAIN = True
```

Running all cells will fine-tune `roberta-base`, validate, save the model
to `roberta-spam/`, and write plots to `plots/`.

---

## 3. Environment Setup

### Option A — Jupyter with Miniconda

```bash
conda create -n spam-detector python=3.10 -y
conda activate spam-detector
conda install pytorch cpuonly -c pytorch -y
pip install transformers pandas numpy matplotlib tqdm jupyter seaborn
jupyter notebook group4-project.ipynb
```

### Option B — VS Code

1. Install the **Python** and **Jupyter** extensions.
2. Create a venv and activate it:

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Linux / macOS
   .venv\Scripts\activate         # Windows
   ```

3. Install dependencies and register the kernel:

   ```bash
   pip install torch transformers pandas numpy matplotlib tqdm jupyter seaborn ipykernel
   python -m ipykernel install --user --name=spam-detector
   ```

4. Open `group4-project.ipynb`, click **Select Kernel** (top-right),
   and choose `spam-detector`.

---

## 4. Repository Layout

```
.
├── group4-project.ipynb          # Main notebook (self-contained)
├── data/
│   └── spam_message_test.csv     # Required for evaluation
├── spam_message_train.csv.gz     # Optional — compressed training data
├── spam_message_val.csv          # Optional — validation data (already CSV)
├── spam_message_train.csv        # After decompression
├── plots/                        # Auto-created output directory
└── roberta-spam/                 # Saved model (after training)
```

---

## 5. Notebook Sections

| Section | Purpose |
|---------|---------|
| 1. Dependencies & Setup | Imports, utilities, `SpamMessageDataset`, `SpamMessageDetector` |
| 2. Training (Optional)  | Toggle `TRAIN=True` to fine-tune RoBERTa on `roberta-base` |
| 3. Evaluation           | Runs `evaluate()` on `data/spam_message_test.csv` |
| 4. Single-Message Test  | Four handcrafted examples (ham, leetspeak, conversational, promo) |
| 5. Batch Processing     | Passes `list[str]` to `detect()` |

---

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: data/spam_message_test.csv` | Download the test CSV into `data/` |
| `OSError: Can't load tokenizer for 'mshenoda/roberta-spam'` | Check internet; model downloads on first run |
| Metrics print as `0.0000` | Test CSV uses integer labels — convert to `"ham"`/`"spam"` strings |
| `CUDA out of memory` | Reduce `batch_size` (16 or 8) or `max_length` (256) |
| `ImportError: No module named 'transformers'` | Activate the correct environment |

---

## 7. Citation

- **Almeida et al. (2011)** — UCI SMS Spam Collection
- **Liu et al. (2019)** — RoBERTa: A Robustly Optimized BERT Pretraining Approach
- **Shenoda (2023)** — [`mshenoda/roberta-spam`](https://huggingface.co/mshenoda/roberta-spam)

---

## 8. License

This project is licensed under the **GNU General Public License v3.0**.

See the [LICENSE](LICENSE) file for the full text, or visit
<https://www.gnu.org/licenses/gpl-3.0.html>.

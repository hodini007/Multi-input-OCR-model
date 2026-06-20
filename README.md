# Multimodal OCR Model for Insurance ID Classification

A PyTorch-based multimodal deep learning model that combines image data and insurance type information to classify scanned insurance document IDs as **primary** or **secondary**.

Built for DigiNsure Inc.'s initiative to digitize and label historical insurance claim documents.

---

## Overview

Insurance claim documents scanned from paper often contain IDs that need to be classified. This project trains a multimodal OCR model that takes two inputs simultaneously:

- **Image** — a 64×64 grayscale scan of the document ID
- **Insurance type** — one of `home`, `life`, `auto`, `health`, or `other` (one-hot encoded)

The model outputs a binary classification: **primary ID** or **secondary ID**.

---

## Model Architecture

The `OCRModel` fuses two separate processing branches before making a final prediction:

```
Image (1×64×64)           Insurance Type (5,)
      │                          │
 Conv2d → MaxPool → ReLU    Linear → ReLU
      │    Flatten → Linear       │
      │        (→ 128)       (→ 10)
      └──────────┬────────────────┘
                 │  Concatenate (138,)
            Linear → ReLU
            Linear (→ 2)
                 │
          [primary, secondary]
```

- **Image branch:** Single convolutional layer with max pooling, flattened to a 128-dim embedding
- **Type branch:** Fully connected layer mapping the 5-dim one-hot type vector to 10 dims
- **Classifier:** Two-layer MLP over the concatenated 138-dim feature vector

---

## Requirements

- Python 3.7+
- PyTorch
- NumPy
- Matplotlib

Install dependencies:

```bash
pip install torch numpy matplotlib
```

You will also need the project-specific files:
- `project_utils.py` — provides `ProjectDataset`
- `ocr_insurance_dataset.pkl` — the pre-packaged dataset

---

## Usage

**1. Load and inspect the dataset**

```python
import pickle
from project_utils import ProjectDataset

dataset = pickle.load(open('ocr_insurance_dataset.pkl', 'rb'))
show_dataset_images(dataset, num_images=5)
```

**2. Initialize the model, optimizer, and loss**

```python
model = OCRModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
```

**3. Train**

```python
from torch.utils.data import DataLoader

train_dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

for epoch in range(10):
    for (images, types), labels in train_dataloader:
        optimizer.zero_grad()
        outputs = model(images, types)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item()}")
```

---

## Dataset

Each sample in the dataset contains:

| Field | Description |
|---|---|
| `image` | 1-channel 64×64 grayscale tensor of a scanned document ID |
| `type` | One-hot encoded insurance type (5 classes) |
| `label` | Binary label — primary or secondary ID |

The `type_mapping` and `label_mapping` attributes on the dataset object provide human-readable mappings.

---

## Project Structure

```
├── notebook.ipynb               # Main training notebook
├── project_utils.py             # Dataset class (ProjectDataset)
├── ocr_insurance_dataset.pkl    # Serialized dataset
└── digitizing_team.png          # Project banner image
```

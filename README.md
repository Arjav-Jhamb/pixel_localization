markdown# Pixel Localization using Deep Learning

A deep learning project that uses Convolutional Neural Networks (CNNs) to predict the coordinates of a single white pixel in 50x50 grayscale images.

## Author
**Arjav Jhamb (BT22GCS201)**  
Date: 30/11/2025

## Problem Statement

Given a 50×50 grayscale image with exactly one white pixel (value = 1.0) and all other pixels black (value = 0.0), train a CNN to predict the (x, y) coordinates of that white pixel with sub-pixel accuracy.

## Project Structure
```
pixel_localization/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration and hyperparameters
│   ├── data_generator.py      # Dataset generation
│   ├── model.py               # CNN architecture
│   ├── train.py               # Training loop
│   └── evaluate.py            # Evaluation and metrics
├── notebooks/
│   └── exploration.ipynb      # Main analysis notebook
├── results/
│   ├── models/                # Saved model checkpoints
│   ├── plots/                 # Generated visualizations
│   └── logs/                  # Training logs
├── requirements.txt           # Python dependencies
└── README.md
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone 
cd pixel_localization
```

2. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Jupyter Notebook

Launch the main exploration notebook:
```bash
jupyter notebook notebooks/exploration.ipynb
```

The notebook contains:
- Data generation and visualization
- Model architecture definition
- Training process
- Evaluation and results analysis

### Training the Model

To train the model programmatically:
```python
from src.train import train

train()
```

### Evaluating the Model

To evaluate on the test set:
```python
from src.evaluate import evaluate

evaluate()
```

## Model Architecture

The model uses a simple yet effective CNN architecture:
```
Input: 1×50×50 grayscale image
    ↓
Conv2D(1→16, 3×3) + ReLU + MaxPool(2×2)  →  16×25×25
Conv2D(16→32, 3×3) + ReLU + MaxPool(2×2)  →  32×12×12
    ↓
Flatten → 4,608 features
    ↓
Linear(4608→64) + ReLU
Linear(64→2)  →  Output: (row, col)
```

**Training Configuration:**
- Loss Function: Mean Squared Error (MSE)
- Optimizer: Adam (learning rate = 0.001)
- Batch Size: 64
- Epochs: 20
- Dataset: 8,000 training / 1,000 validation / 1,000 test samples

## Results

The model achieves excellent performance on the test set:

| Metric | Value |
|--------|-------|
| Mean Error | 0.77 pixels |
| Median Error | 0.60 pixels |
| 95th Percentile | 2.05 pixels |
| Standard Deviation | 0.85 pixels |

**Key Findings:**
- Sub-pixel accuracy achieved (mean error < 1 pixel)
- 95% of predictions within 2 pixels of ground truth
- No overfitting observed (validation loss tracks training loss)
- Simple architecture sufficient for spatial localization

## Dataset

The dataset is synthetically generated on-the-fly:
- Each image is 50×50 pixels with a single white pixel
- White pixel position is uniformly sampled
- Perfect ground truth labels (no annotation errors)
- Unlimited data generation capability

**Advantages:**
- No storage overhead
- Guaranteed label accuracy
- Easy to scale dataset size
- Reproducible results

## Key Features

- Clean, modular code structure following PEP8 standards
- Comprehensive documentation and comments
- Detailed visualization of results
- Reproducible experiments with fixed random seeds
- Easy to extend for similar localization tasks

## Dependencies

Main libraries used:
- PyTorch: Deep learning framework
- NumPy: Numerical computations
- Matplotlib: Visualization
- tqdm: Progress bars
- Jupyter: Interactive notebooks

See `requirements.txt` for complete list with versions.

## License

This project is part of an academic assignment.

## Acknowledgments


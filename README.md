# Traffic Sign Recognition with Convolutional Neural Networks

Deep Learning group project — Kavyah, Jai, Eashaan, Gurpreet Singh

We classify cropped photos of traffic signs into **43 classes** using the German Traffic Sign Recognition Benchmark (GTSRB).
We compare a dense baseline with a CNN, run 12 controlled experiments with the techniques from the course (plus follow-up checks
of the final recipe: adding ELU or Xavier initialisation, and removing one part at a time), evaluate transfer
learning with VGG16, and test the final models on the official test set, on damaged images and on 49 photos from outside the dataset.

## Results

| Model | Validation | Official test |
|---|---|---|
| Dense network (baseline) | 81.0% | 78.5% |
| CNN from scratch | 88.0% | 87.0% |
| Improved CNN, 32 × 32 | 96.5% | 96.1% |
| **Improved CNN, 64 × 64** (recommended without a GPU: 9.5× faster on a CPU, 24× smaller) | 97.3% | **97.2%** |
| **VGG16, all layers fine-tuned** (most accurate; recommended with a GPU) | 98.4% | **98.35%** |

All results come from our CPU run (16 cores). Training was also timed on a Tesla T4 GPU (Google Colab): 8–11× faster for the
CNNs, e.g. full VGG16 fine-tuning took 8.3 minutes instead of 92.

## Repository contents

| Path | Contents |
|---|---|
| `Traffic_Sign_Recognition_CNN.ipynb` | The complete project: data analysis, models, experiments, evaluation and conclusions |
| `Traffic_Sign_Recognition_CNN.pptx` | Presentation (14 slides) |
| `Study_Guide_Traffic_Sign_CNN.docx` | Study guide: the project, the code and the theory behind it |
| `Notebook_Walkthrough.docx` | Section-by-section explanation of the notebook: what each part does, uses and outputs, and why we chose it |
| `Presentation_Script.docx` | Who presents which slides, the spoken script and likely questions |
| `Concepts_to_Learn.docx` | The deep-learning concepts used in the project, explained in simple language |
| `Traffic_Sign_Recognition_Proposal.pdf` | Project proposal |
| `figures/` | All charts produced by the notebook |
| `models/` | Trained model weights and result tables (see note below) |
| `own_photos/` | 49 real-world photos from Wikimedia Commons; `labels.csv` lists the true sign, author and licence of each |

## How to run

1. Install Python 3 with `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pillow` and `jupyter`
   (developed with PyTorch 2.14, CPU only).
2. Download GTSRB into `dataset/` (not included here because of its size, 1.2 GB):
   ```python
   from torchvision.datasets import GTSRB
   GTSRB(root="dataset", split="train", download=True)
   GTSRB(root="dataset", split="test", download=True)
   ```
3. Open the notebook and run all cells. Trained models in `models/` are reloaded instead of retrained, so a full run takes about
   15 minutes — except the two VGG16 fine-tuning experiments (D and E), whose 58 MB weight files are not included; they are
   retrained automatically (about 2 hours on a CPU).

## Credits

- Data: J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.
- Pre-trained model: K. Simonyan, A. Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, 2014
  (ImageNet weights from torchvision).
- Real-world photos: Wikimedia Commons; authors and licences in `own_photos/labels.csv`.

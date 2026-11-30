# Traffic Sign Recognition with Convolutional Neural Networks

Deep Learning group project — Kavyah, Jai, Eashaan, Gurpreet Singh

**Business problem:** a driver-assistance system must name the traffic sign its camera has found — correctly (also for rare signs),
in real time and on small in-car hardware. We classify cropped photos of traffic signs into **43 classes** using the German Traffic Sign
Recognition Benchmark (GTSRB). We study the data (including outliers and feature importance), compare a dense baseline with a CNN, tune
the CNN in three stages (12 one-change experiments, combine-and-check, grid search), evaluate transfer learning with VGG16 and ensembles,
and test the final models on the official test set, by subgroup, on damaged images and on 49 photos from outside the dataset.

## Results (official test set)

| Model | Test accuracy | Balanced accuracy | ms / image (T4 GPU) | Size |
|---|---|---|---|---|
| Dense network (baseline) | 76.7% | 70.2% | 0.01 | 6.9 MB |
| CNN from scratch | 85.9% | 79.4% | 0.02 | 2.5 MB |
| Improved CNN, 32 × 32 | 96.1% | 95.1% | 0.02 | 2.5 MB |
| Improved CNN, 64 × 64 (24× smaller than VGG16) | 97.2% | 95.9% | 0.08 | 2.5 MB |
| **VGG16, all layers fine-tuned** (our choice) | **98.66%** | **98.6%** | 0.47 | 61 MB |
| Ensemble: VGG16 + improved CNN 64 × 64 (added after the first test evaluation) | 99.05% | 98.9% | 0.54 | 63.5 MB |

Settings and models were chosen on a validation set split by physical sign; the test set is used only for reporting. For context: human
performance is 98.84% and the 2011 competition winners reached 99.46% (both with the full 39,209-image training set). The final
notebook was run on Google Colab with a Tesla T4 GPU.

## Repository contents

| Path | Contents |
|---|---|
| `FINAL.ipynb` | The complete project: business problem, data analysis, models, tuning, evaluation and conclusions |
| `Traffic_Sign_Recognition_CNN.pptx` | Presentation (16 slides + 3 backup slides) |
| `Presentation_Script.docx` | Who presents which slides, the spoken script and likely questions |
| `Study_Guide_Traffic_Sign_CNN.docx` | Study guide: the project, the code and the theory behind it |
| `Notebook_Walkthrough.docx` | Section-by-section explanation of the notebook: what each part does, uses and outputs, and why we chose it |
| `Concepts_to_Learn.docx` | The deep-learning concepts used in the project, explained in simple language |
| `Traffic_Sign_Recognition_Proposal.pdf` | Project proposal |
| `figures/` | All charts produced by the notebook |
| `models/` | Trained model weights, the saved validation split (`validation_signs.json`) and result tables |
| `own_photos/` | 49 real-world photos from Wikimedia Commons; `labels.csv` lists the true sign, author and licence of each |

## How to run

1. Install Python 3 with `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pillow` and `jupyter`
   (developed with PyTorch 2.14), or open the notebook in Google Colab: the setup cell (§0) checks the GPU, mounts Google Drive and
   downloads the data.
2. Download GTSRB into `dataset/` (not included here because of its size, 1.2 GB):
   ```python
   from torchvision.datasets import GTSRB
   GTSRB(root="dataset", split="train", download=True)
   GTSRB(root="dataset", split="test", download=True)
   ```
3. Run all cells. Trained models in `models/` are reloaded instead of retrained, and the validation split is loaded from
   `models/validation_signs.json`, so it is identical on every computer. The two VGG16 fine-tuning models (D and E, 61 MB each) are
   not included in the repository; without them they are retrained (about 10 minutes on a T4 GPU). Models trained on a GPU are not
   bit-for-bit reproducible, so retrained models give slightly different scores.

## Credits

- Data: J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.
- Pre-trained model: K. Simonyan, A. Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, 2014
  (ImageNet weights from torchvision).
- Benchmark context: D. Cireşan, U. Meier, J. Masci, J. Schmidhuber, *Multi-column deep neural network for traffic sign
  classification*, Neural Networks, 2012.
- Real-world photos: Wikimedia Commons; authors and licences in `own_photos/labels.csv`.

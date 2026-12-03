# retinopathy-cnn-vs-deit-tiny

This project compares a small CNN trained from scratch with a pretrained Vision Transformer (DeiT-tiny) for spotting diabetic retinopathy in retinal photos, then picks one. Both models get the same images, cleaned by a classical OpenCV pipeline, and the same splits. I measured accuracy, parameter count, and CPU latency myself rather than quoting published numbers.

**Recommendation: DeiT-tiny with a frozen backbone.** It reaches 0.966 test accuracy against 0.886 for the CNN and misses fewer DR cases. It still runs at about 36 ms per image on a CPU. The small CNN is about 4× faster and about 160× smaller, so it's the backup for very slow machines.

## Results

Test split: 525 images (256 with DR), used once.

| Model | Test accuracy | Sensitivity (DR recall) | Parameters | Size (MB) | CPU latency, batch of 32 (ms) |
|---|---|---|---|---|---|
| Majority-class baseline | 0.512 | 0.000 | 0 | 0.00 | n/a |
| Small CNN (3 conv layers, from scratch) | 0.886 | 0.906 | 32,162 | 0.13 | 275.9 ± 35.9 |
| **DeiT-tiny** (frozen pretrained backbone, trained head) | **0.966** | **0.945** | 5,524,802 | 21.13 | 1138.2 ± 97.6 |

**What I found**

- **Pretraining beat a small model built from scratch by 8 points.** DeiT-tiny trained only a 386-parameter head on frozen features and still scored 0.966, against 0.886 for the CNN. The accuracy intervals don't overlap (0.95 to 0.98 vs 0.86 to 0.91).
- **DeiT-tiny misses fewer DR cases, but that edge is less certain.** It has a 5.5% miss rate against 9.4%. The sensitivity intervals do overlap (0.92 to 0.97 vs 0.87 to 0.94), so part of that gap may be noise.
- **The CNN wins on speed and size.** It's about 4× faster per batch and 0.13 MB against 21.13 MB.
- **The raw dataset had label conflicts.** 30 groups of byte-identical images carried different grades. I removed those groups and kept one copy of each consistent group before splitting, which dropped 158 of 3,662 files.

## How it works

**Data.** [Diabetic Retinopathy 224x224 (2019 Data)](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data) on Kaggle (version 4) has 3,662 fundus photos at 224×224. It appears to be a resized copy of the APTOS 2019 training set. I mapped the 5 grades to a binary label: grade 0 is No DR and grades 1 to 4 are DR. After duplicate removal, 3,504 images remain (51.3% No DR, 48.7% DR). I picked this dataset over the TFDS `diabetic_retinopathy_detection` set because that one needs a manual download of about 89 GiB, while this one is 239 MB and downloads through the Kaggle API.

**Preprocessing pipeline.** All settings live in `PIPELINE_CONFIG` in [src/preprocess.py](src/preprocess.py).

| Step | Operation | Settings | Why it comes here |
|---|---|---|---|
| 1 | Grayscale | `cv2.COLOR_BGR2GRAY` | `cv2.imread` returns BGR, so the BGR conversion code is required |
| 2 | CLAHE | clip limit 2.0, 8×8 tiles | Boosts local contrast so faint vessels and lesions stand out |
| 3 | Gaussian blur | 5×5 kernel | Smooths the noise CLAHE amplifies, which Canny would otherwise mark as edges |
| 4 | Canny edges | low 40, high 120 | Runs on the smoothed, contrast-enhanced image |
| 5 | Morphological closing | 3×3 kernel | Bridges 1-pixel gaps in the edge lines |

The Canny thresholds come from measuring gradient strength inside the fundus circle on 200 training images. The low threshold sits just above the 75th percentile, so background texture is ignored. The high threshold sits between the 95th and 98th percentiles, so edges start only at strong boundaries like vessels, the optic disc, and lesions.

The models use the CLAHE image, copied to 3 channels and normalized with the training split's mean (0.312) and std (0.191). The blur, Canny, and closing stages are shown in the notebook for inspection, and the models don't use them.

**Models and training.** CPU, batch 32, Adam at learning rate 0.001, cross-entropy loss.

- **Small CNN:** 3 conv layers trained from scratch for 5 epochs.
- **DeiT-tiny:** `deit_tiny_patch16_224` from `timm`. The frozen backbone's features were computed once, and only the head trained, for 20 epochs.

Each model keeps the epoch with the best validation accuracy.

**Latency.** Forward pass only, on one batch of 32 test images, in eval mode with no gradients and 12 PyTorch threads. 3 warmup runs, then the mean ± std of 10 timed runs. DeiT-tiny is timed as the full model on images, not on cached features.

## Keeping the evaluation clean

1. **Duplicates removed before splitting.** Otherwise copies of one image could land in different splits.
2. **Stratified 70/15/15 split** with seed 42: 2,454 train, 525 val, and 525 test, with 48.7 to 48.8% DR in each. The notebook checks that no image ID or file hash appears in two splits.
3. **Per-image preprocessing only.** Each OpenCV step uses only the image it's working on.
4. **Statistics from training data only.** The normalization mean and std come from the training split, and both models get identical inputs.
5. **Test used once.** Models are chosen on validation, and test is used only for the final numbers.

## Limitations

- **It isn't a fair CNN vs ViT contest.** DeiT-tiny started from ImageNet pretraining and the CNN didn't. The CNN also got only 5 epochs and was still improving. A fair match would be a pretrained CNN (for example ResNet-18) with the same frozen-backbone setup.
- **One small test set.** 525 images from one split and one seed. A paired test on the same images (McNemar's) would settle the sensitivity gap.
- **No patient IDs.** Images can't be grouped by patient, so photos of the same person could land in different splits.
- **Binary labels only.** The 5 severity grades are merged into DR or No DR.
- **One machine.** Latency comes from a single development laptop. Both models should be timed on real clinic hardware before deciding.

## Reproduce it

**Setup** (Python 3.10 or newer)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install opencv-python torch torchvision timm tensorflow-datasets numpy pandas matplotlib jupyter kaggle kagglehub
jupyter notebook
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

**Data.** The notebook downloads the dataset with `kagglehub`, pinned to version 4. It goes to the kagglehub cache (`~/.cache/kagglehub/`), not the project folder. Public datasets don't need a Kaggle login. `.gitignore` excludes `kaggle.json`, `access_token`, and `.env`, so a token never gets committed.

```python
import kagglehub

data_dir = kagglehub.dataset_download(
    "sovitrath/diabetic-retinopathy-224x224-2019-data/versions/4"
)
```

**Run.** Open `comparison.ipynb` and run it top to bottom. A full run takes about 11 minutes on a laptop CPU.

## Repo layout

| Path | Role |
|---|---|
| `comparison.ipynb` | Data prep, pipeline stages, training, and the comparison table |
| `src/data.py` | Loading, duplicate removal, binary labels, and the stratified split |
| `src/preprocess.py` | The OpenCV pipeline and PyTorch Dataset |
| `src/models.py` | The small CNN and DeiT-tiny |
| `src/training.py` | Training loop and frozen-feature extraction |
| `src/benchmark.py` | Test metrics, model size, and CPU latency |

## Context

Built as a course project for CST 620 Computer Vision, Week 1. The scenario, a medical imaging startup choosing an architecture for CPU-only clinic computers, is fictional. Built with Claude Code, OpenCV, PyTorch, timm, kagglehub, pandas, matplotlib, and Jupyter.

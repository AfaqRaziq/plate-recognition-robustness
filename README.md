# Number Plate Recognition: Classical Image Processing vs Deep Learning

*Project period: Oct 2026 – Nov 2026*

![Demo](docs/demo.gif)

I wanted to see where hand-built image processing breaks compared with deep learning when reading
car number plates, and whether classical image restoration can win the lost accuracy back. I built
two complete pipelines that read the same images: one from edges, morphology, contours and
template matching, the other from a fine-tuned YOLO detector and OCR. I tested both on CCPD's real
hard cases and on clean images that I degraded step by step with blur, darkness, noise and
rotation, with restoration off and on. There is also a Gradio app where you can move the sliders
and watch each pipeline fail.

## Research questions

1. How much better is a fine-tuned YOLO detector than an edge-and-morphology detector, and under
   which conditions does the gap grow?
2. How fast does recognition accuracy fall as blur, darkness, noise and rotation increase?
3. Do classical restoration methods (deconvolution, low-light enhancement, denoising) recover the
   accuracy, and for which pipeline?

## Results

All numbers come from `results/*.csv`.

**Detector on the held-out test split** (2,000 images, 10 epochs of YOLO11n): mAP@0.5 0.995,
mAP@0.5:0.95 0.780.

**Detection and recognition on CCPD subsets** (500 images each)

| Subset | Classical mAP@0.5 | YOLO mAP@0.5 | Classical plate acc. | Deep plate acc. |
|---|---|---|---|---|
| base (test split) | 0.74 | 1.00 | 20.0% | 26.4% |
| blur | 0.30 | 0.97 | 1.0% | 0.4% |
| db (dark / bright) | 0.17 | 0.95 | 3.2% | 5.6% |
| fn | 0.35 | 0.95 | 3.4% | 8.6% |
| rotate | 0.50 | 0.99 | 6.4% | 27.6% |
| tilt | 0.32 | 1.00 | 0.0% | 10.2% |
| weather | 0.72 | 1.00 | 25.4% | 23.6% |
| challenge | 0.41 | 0.97 | 4.6% | 8.0% |

**What I take from this**

- Detection is where deep learning wins clearly. My YOLO model finds at least 95% of plates in
  every subset, while the edge and morphology detector drops to 28% on `db`.
- Reading is weak in both pipelines. Even on clean test images the deep one gets only 26% of
  plates completely right (47% of characters), so EasyOCR is the part I would replace first.
- Motion blur hurts reading far more than detection. At the strongest blur YOLO still finds 97%
  of plates but none are read correctly. With Wiener deconvolution that goes back up to 13.5%.
- Deskewing helps the classical detector a lot: at 30 degrees its recall goes from 43% to 84%.
- Restoration is not free. CLAHE on darkened images lowered plate accuracy on average for both
  pipelines, and Wiener at the strongest blur dropped classical detection from 51% to 15%.
- NL-means made almost no difference to plate accuracy.

The degradation study uses 200 test images, so a difference of a few points is within noise. The
deblurring is given the true blur kernel, so treat its gain as an upper bound. Timings come from
one Colab T4 session: about 40 ms per image for the deep pipeline and 112 ms for the classical
one, which runs on the CPU, so this is not a like-for-like speed comparison.

![Plate accuracy](results/figures/robustness_plate_accuracy.png)

![Detection recall](results/figures/robustness_detection_recall.png)

![Restoration gain](results/figures/restoration_gain.png)

## Method

```mermaid
flowchart TB
    T[Test image] --> D[Degrade: blur / dark / noise / tilt, 5 levels]
    D --> R[Restore on or off: Wiener, CLAHE, NL-means, deskew]
    R --> A1
    R --> B1
    subgraph A[A: classical]
        A1[Vertical Sobel + Otsu + multi-scale closing] --> A2[Filter by aspect, area, edge density, stroke count]
        A2 --> A3[minAreaRect warp to 240 x 80]
        A3 --> A4[Threshold + connected components]
        A4 --> A5[Template matching]
    end
    subgraph B[B: deep learning]
        B1[YOLO fine-tuned on CCPD] --> B2[Crop + rectify to 240 x 80]
        B2 --> B3[EasyOCR / PaddleOCR / own CRNN]
    end
    A5 --> E[robustness.csv]
    B3 --> E
    E --> F[Curves + failure gallery]
```

I give both pipelines the same degraded (and restored) image so the comparison is fair.

**A: classical pipeline** ([`classical/`](classical))

1. Resize to 720 px wide, grayscale, bilateral filter (removes texture, keeps edges).
2. Vertical Sobel edges (plates are dense in vertical strokes) → Otsu threshold → closing with
   wide rectangles at three sizes (17 × 3, 35 × 7, 60 × 12), so distant and close plates both
   merge into one blob → contours.
3. Keep contours by aspect ratio (2–6; CCPD plates are about 3.14:1), area, edge density and the
   number of edge transitions along the candidate's middle row (at least 24: a row of characters
   has many, grilles and lamps do not); score the rest and keep the best.
4. `cv2.minAreaRect` → perspective warp to 240 × 80 px.
5. CLAHE + Otsu with automatic polarity, border cleared, connected components filtered by size,
   touching characters split at the column with the least ink, and only components sharing the
   row's height and baseline kept (drops frame slivers, rivets and pieces of the province
   character). The 6 rightmost components are read. A second mode, `layout`, cuts the slots of
   the standard plate geometry (GA 36: 440 × 140 mm, 45 × 90 mm characters) instead; it is
   better on exactly rectified plates but worse on the detector's looser boxes.
6. Normalised cross-correlation against mean character templates built from CCPD training crops;
   the first position is restricted to letters.

I picked every threshold above on the validation split, never on test images.

**B: deep learning pipeline** ([`deep/`](deep))

1. YOLO11n fine-tuned on CCPD plate boxes (converted from the file-name annotations).
2. The box is padded, cropped and straightened with the same minimum-area-rectangle warp.
3. EasyOCR restricted to plate characters (used for all results here). The code also has a small
   CRNN (4 conv blocks + 2-layer BiLSTM, CTC loss) as a stretch goal, which I have not trained or
   evaluated yet. PaddleOCR can be swapped in.
4. Optional video mode: ByteTrack (built into Ultralytics) follows each car and the most frequent
   reading per track wins (`python -m deep.track --video in.mp4`).

**C: robustness study** ([`experiments/`](experiments))

| Degradation | Levels | Matching restoration |
|---|---|---|
| Motion blur | kernel 3, 7, 11, 15, 21 px | Wiener deconvolution (or Richardson–Lucy) |
| Darkness | gamma 1.0, 1.5, 2.0, 2.5, 3.0 | CLAHE on lightness (or single-scale Retinex) |
| Gaussian noise | sigma 0, 10, 20, 30, 40 | non-local means |
| Rotation | 0, 7.5, 15, 22.5, 30° | deskew from the median Hough line angle |

For every pipeline × degradation × level × restoration setting the runner logs detection recall,
character accuracy, full-plate accuracy and time to `results/robustness.csv` (and every single
image to `robustness_per_image.csv`). Ground-truth boxes are moved with the rotation so detection
is still scored correctly. Deblurring uses the known blur kernel, so its gain is an upper bound.

I wrote the degradations as plain functions instead of random Albumentations transforms so every
level is exact and repeatable. Albumentations is only used to augment the CRNN training data.

**Metrics**: detection precision, recall, mAP@0.5 and IoU; character accuracy and full-plate
accuracy (a plate only counts if the box is correct, IoU ≥ 0.5); FPS.

## Analysis of failures

The panels in `results/figures/failures/` show every intermediate image. Two examples:

- Classical, blur level 3: the plate is found (IoU 0.80), but the characters merge into each other
  in the binary image, so segmentation cannot separate them.
- Deep, blur level 4: YOLO still boxes the plate (IoU 0.77), but the OCR returns nothing.

![Classical failure](results/figures/failures/classical_motion_blur_L3_00.jpg)

![Deep failure](results/figures/failures/deep_motion_blur_L4_00.jpg)

## Repository layout

```
configs/         every threshold, level and path
data/            CCPD parsing, YOLO conversion, plate crops, character templates, synthetic sample
classical/       preprocess, candidates, rectify, segment, recognise, pipeline
deep/            YOLO detector + training, OCR readers, CRNN + training, video tracking
degrade/         blur, darkness, noise, rotation at fixed levels
restore/         Wiener, Richardson-Lucy, CLAHE, Retinex, NL-means, deskew
experiments/     run_robustness.py, eval_subsets.py, metrics
analysis/        robustness curves, restoration gain, failure gallery
app/             Gradio demo
report/          technical report
results/         CSV results and figures
tests/
```

## Setup

Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

### Data

CCPD2019 (13 GB) is shared through Google Drive / Baidu links on the
[official page](https://github.com/detectRecog/CCPD). Either stream it straight from the
official Google Drive copy, keeping up to N images per folder (35,000 covers the 20k / 2k / 2k
split and every test subset, about 8 GB on disk), or download `CCPD2019.tar.xz` yourself:

```bash
python -m data.download --sample 35000 --max-gb 14   # stream, keep up to 35k images per folder
python -m data.download --archive CCPD2019.tar.xz   # or extract a downloaded archive
python -m data.prepare_yolo                         # YOLO labels for the seeded 20k / 2k / 2k subset
python -m data.prepare_crops                        # rectified plates from the ground-truth corners
python -m data.build_char_templates                 # mean glyphs for the classical recogniser
```

`ccpd_base` is split by a hash of the file name, so the train, validation and test images never
overlap; the other subsets are only used for testing.

### Training (GPU recommended, Colab or Kaggle work fine)

[`notebooks/colab_experiments.ipynb`](notebooks/colab_experiments.ipynb) runs everything below on
a free Colab GPU (data, YOLO, experiments, figures) and saves each result to Google Drive as it is
produced. Locally, step by step:

```bash
python -m deep.train_yolo            # -> weights/plate_yolo.pt, results/yolo_test.csv
python -m deep.train_crnn            # optional stretch goal -> weights/crnn.pt
```

Trained weights are not committed. Run the training commands above to create them in `weights/`.

### Experiments

```bash
make experiments                     # CCPD subsets + degradation study
make plots                           # curves, restoration gain, Markdown tables
make gallery                         # failure panels
```

`--classical-only` runs both experiment scripts without the deep pipeline. `experiment.n_images`
and `data.subset_images` in the config control the run time.

## Demo

```bash
python app/app.py
```

| Tab | What it shows |
|---|---|
| Read plate | Pick or upload a photo and see the plate number; small plates are searched for in zoomed sections (this view only, not used in the results above) |
| Compare | Classical vs deep learning side by side: box, rectified plate, reading, time |
| Degradation lab | Sliders for blur, darkness, noise and rotation, a restoration toggle; both pipelines re-run on the same image |
| Pipeline steps | Every intermediate image of the classical pipeline |
| Results | Robustness curves, subset table, failure gallery |

Without CCPD the app uses a synthetic scene (`python -m data.synthetic`). For Hugging Face Spaces,
set `app_file: app/app.py` in the Space's README header and upload `weights/plate_yolo.pt` and
the character templates with it.

## Tests and code style

```bash
pytest
ruff check . && black --check .
```

## Privacy

- I only use CCPD and synthetic images. Any photos of parked cars I take for an extra test set stay
  in `data/own/` (ignored by git), with faces blurred and no plate number published with a place.

## Limitations

- I do not read the province character, only the 6 letters and digits after it.
- The classical recogniser is tuned to CCPD's font and blue plates. Pakistani plates use different
  fonts, colours and layouts and would need their own templates.
- Synthetic degradations are cleaner than reality: real motion blur is not a perfect horizontal
  line, and deblurring here knows the kernel.
- Deskewing estimates the angle from long lines in the whole image, which a busy background can
  mislead.
- CCPD comes from one city's parking lots; results may not transfer to other countries or
  traffic scenes.

## Future work

Province character / Urdu script recognition, speed estimation and red-light detection, vehicle
make and colour, deployment on a live camera or edge device, blind deconvolution.

## Citation

- **CCPD**: Z. Xu, W. Yang, A. Meng, N. Lu, H. Huang, C. Ying, L. Huang. *Towards End-to-End
  License Plate Detection and Recognition: A Large Dataset and Baseline.* ECCV 2018.

The dataset is not redistributed here; see the CCPD page for its licence terms.

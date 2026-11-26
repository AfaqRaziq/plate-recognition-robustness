---
title: "Where Classical Plate Recognition Breaks: A Robustness Study against Deep Learning"
date: "Oct 2026 – Nov 2026"
---

<!--
Build the PDF with:  pandoc report/report.md -o report/report.pdf --resource-path=.
Every number in this report must come from results/*.csv.
-->

# 1. Introduction

Number plate recognition is usually solved today with a deep detector followed by an OCR model.
Before deep learning, the same task was solved with edge detection, morphology and template
matching. Those methods are fast, need no training data and are easy to inspect, but are known to
be fragile. In this report I measure that fragility instead of assuming it, and ask three
questions:

1. How much better is a fine-tuned YOLO detector than an edge-and-morphology detector, and under
   which conditions does the gap grow?
2. How fast does recognition accuracy fall as blur, darkness, noise and rotation increase?
3. Do classical restoration methods recover the lost accuracy, and for which pipeline?

# 2. Data

CCPD2019 (Xu et al., 2018): photos of parked cars from one city, 720 × 1160 px, with the plate box,
its four corners and the plate characters encoded in each file name. `ccpd_base` is split by a hash
of the file name into training, validation and test images; the condition subsets (blur, db, fn,
rotate, tilt, weather, challenge) are used only for testing. Only the 6 characters after the
province character are read.

# 3. Method

## 3.1 Classical pipeline

Bilateral filtering, vertical Sobel edges, Otsu thresholding and closing with wide rectangular
kernels at three scales produce plate-shaped blobs. Candidates are filtered by aspect ratio, area,
edge density and the number of edge transitions along their middle row, and the best-scoring one
is warped to 240 × 80 px. Characters are separated by thresholding and connected components,
keeping only components that share the row's height and baseline, and are read by normalised
cross-correlation against mean templates built from training crops. All thresholds were chosen on
the validation split.

## 3.2 Deep learning pipeline

YOLO11n fine-tuned on the CCPD plate boxes detects the plate; the padded crop is straightened with
the same minimum-area-rectangle warp and read by EasyOCR restricted to plate
characters. A CRNN with CTC loss is in the code but is not evaluated in this report.

## 3.3 Robustness protocol

Clean test images are degraded with horizontal motion blur, gamma darkening, Gaussian noise and
rotation, each at five levels. Each degraded image is optionally restored with the matching
classical method (Wiener deconvolution, CLAHE, non-local means, Hough-based deskew) and then given
to both pipelines. Ground-truth boxes follow geometric changes.

## 3.4 Metrics

Detection precision, recall, mAP@0.5 and IoU; character accuracy; full-plate accuracy, where a
plate only counts when its box overlaps the ground truth with IoU ≥ 0.5; frames per second.

# 4. Experiments and results

## 4.1 Clean images and CCPD subsets

The fine-tuned detector reaches mAP@0.5 0.995 and mAP@0.5:0.95 0.780 on 2,000 test images.

| Subset | Classical recall | Deep recall | Classical plate acc. | Deep plate acc. |
|---|---|---|---|---|
| base | 81.0% | 100% | 20.0% | 26.4% |
| blur | 41.8% | 97.0% | 1.0% | 0.4% |
| db | 28.4% | 95.6% | 3.2% | 5.6% |
| fn | 49.8% | 96.0% | 3.4% | 8.6% |
| rotate | 57.8% | 99.4% | 6.4% | 27.6% |
| tilt | 42.6% | 99.8% | 0.0% | 10.2% |
| weather | 77.2% | 99.8% | 25.4% | 23.6% |
| challenge | 50.8% | 97.8% | 4.6% | 8.0% |

Each subset has 500 images. Detection is far better with YOLO everywhere. Full-plate accuracy is
low for both pipelines, which makes recognition the weak stage.

## 4.2 Degradation curves

![Plate accuracy against severity](../results/figures/robustness_plate_accuracy.png)

![Detection recall against severity](../results/figures/robustness_detection_recall.png)

## 4.3 Restoration

Averaged over levels, restoration added 0.109 (deep) and 0.048 (classical) plate accuracy under
motion blur, and about 0.05 under rotation for both. It cost 0.043 (deep) and 0.070 (classical)
under darkness, and did almost nothing for noise.

![Accuracy gained by restoration](../results/figures/restoration_gain.png)

## 4.4 Failure analysis

With blur level 3 the classical pipeline still finds the plate (IoU 0.80), but the characters merge
in the binary image and cannot be segmented. With blur level 4 YOLO still finds the plate
(IoU 0.77), but the OCR returns no text.

![](../results/figures/failures/classical_motion_blur_L3_00.jpg)

![](../results/figures/failures/deep_motion_blur_L4_00.jpg)

# 5. Limitations

The data comes from one city, I do not read the province character, the synthetic degradations are
idealised, the deconvolution knows the blur kernel and deskewing uses one global angle. The
degradation study uses 200 images, so small differences are within noise.

# 6. Conclusion

1. YOLO is much better at detection. Its recall stays at or above 95.6% on every subset, while the
   classical detector falls to 28.4% on `db`, 41.8% on `blur` and 42.6% on `tilt`.
2. Motion blur is the most damaging for reading: deep plate accuracy falls from 26% to 0% at the
   strongest level, and classical from 17.5% to 0.5%. Noise and darkness did not lower deep
   reading. Rotation mostly hurt classical detection (recall 80% to 43%).
3. Only partly. Deconvolution and deskewing help, CLAHE on dark images made reading worse and
   NL-means made little difference.

# References

Z. Xu, W. Yang, A. Meng, N. Lu, H. Huang, C. Ying, L. Huang. Towards End-to-End License Plate
Detection and Recognition: A Large Dataset and Baseline. ECCV 2018.

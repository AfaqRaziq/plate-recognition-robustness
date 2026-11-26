"""Gradio demo: Read plate, Compare, Degradation lab, Pipeline steps, Results.

python app/app.py
"""

import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import degrade  # noqa: E402
import restore  # noqa: E402
from data.ccpd import parse_name, subset_sample  # noqa: E402
from pipelines import build_pipelines  # noqa: E402
from utils.config import load_config, resolve  # noqa: E402
from utils.image_io import read_image  # noqa: E402

CFG = load_config()
PIPELINES = build_pipelines(CFG, deep=False)
DEEP_ERROR = None
try:
    from deep.pipeline import DeepPipeline

    PIPELINES["deep"] = DeepPipeline(CFG)
except Exception as exc:  # weights or OCR package missing
    DEEP_ERROR = str(exc)

# applied in this order; restorations run in the reverse order
LAB_ORDER = ["motion_blur", "darkness", "noise", "rotation"]
RESTORE_ORDER = ["noise", "motion_blur", "darkness", "rotation"]


def list_samples() -> dict[str, Path]:
    folder = resolve(CFG["paths"]["samples"])
    if not any(folder.glob("*.jpg")):
        from data import synthetic

        synthetic.main()
    samples = {p.stem: p for p in sorted(folder.glob("*.jpg"))}
    if resolve(CFG["paths"]["ccpd"]).exists():
        for subset in CFG["data"]["subsets"]:
            for i, s in enumerate(subset_sample(CFG, subset)[:3]):
                samples[f"{subset}_{i}"] = s.path
    return samples


SAMPLES = list_samples()


def ground_truth(path: Path) -> str | None:
    if path.stem.startswith("synthetic_"):
        return path.stem.split("_", 1)[1]
    sample = parse_name(path)
    return sample.text if sample else None


def load(choice: str, upload):
    """Uploaded image (RGB from Gradio) wins over the sample dropdown. Returns BGR + truth."""
    if upload is not None:
        return cv2.cvtColor(upload, cv2.COLOR_RGB2BGR), None
    path = SAMPLES[choice]
    return read_image(path), ground_truth(path)


def rgb(img):
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)


def run_one(name: str, img: np.ndarray, truth: str | None):
    """(annotated image, rectified plate, markdown verdict) for one pipeline."""
    if name not in PIPELINES:
        return None, None, f"**Deep pipeline unavailable:** {DEEP_ERROR}"
    result = PIPELINES[name].run(img)
    shown = img.copy()
    if result.quad is not None:
        cv2.polylines(shown, [result.quad.astype(np.int32)], True, (0, 200, 0), 4)
    if result.quad is None:
        verdict = "🔴 No plate found"
    elif truth is None:
        verdict = "Reading shown below (no ground truth for this image)"
    elif result.text == truth:
        verdict = "🟢 Correct"
    else:
        verdict = f"🔴 Wrong reading (truth {truth})"
    text = result.text or "—"
    md = f"### {text}\n{verdict}  \nTime: {result.ms:.0f} ms"
    return rgb(shown), rgb(result.plate), md


def compare(choice, upload):
    img, truth = load(choice, upload)
    return (*run_one("classical", img, truth), *run_one("deep", img, truth))


def zoom_search(pipe, img):
    """For plates too small to find in the full frame: detect on enlarged, overlapping
    sections and read the most confident one. None if no section has a plate."""
    h, w = img.shape[:2]
    best = None
    for frac in (0.6, 0.4):
        th, tw = int(h * frac), int(w * frac)
        for y in (0, (h - th) // 2, h - th):
            for x in (0, (w - tw) // 2, w - tw):
                tile = cv2.resize(
                    img[y : y + th, x : x + tw], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
                )
                found = pipe.detector.predict(tile)
                if found and (best is None or found[1] > best[0]):
                    best = (found[1], tile, x, y)
    if best is None:
        return None
    _, tile, x, y = best
    result = pipe.run(tile)
    if result.quad is not None:
        result.quad = result.quad / 2 + (x, y)
    return result


def read_plate(choice, upload):
    """Simple view: one photo in, one plate number out."""
    img, _ = load(choice, upload)
    pipe = PIPELINES.get("deep", PIPELINES["classical"])
    result = pipe.run(img)
    zoomed = False
    if result.quad is None and "deep" in PIPELINES:
        far = zoom_search(pipe, img)
        if far:
            result, zoomed = far, True
    shown = img.copy()
    if result.quad is not None:
        cv2.polylines(shown, [result.quad.astype(np.int32)], True, (0, 200, 0), 4)
    if result.quad is None:
        md = "## No plate found\nTry a closer, sharper photo."
    elif not result.text:
        md = "## Plate found, but not readable\nTry a closer, sharper photo."
    # a small, distant plate is often misread with high confidence, so never present it as sure
    # ponytail: hand-set cut-off, tune on the validation split
    elif zoomed or result.text_conf < 0.5:
        md = (
            "## Plate found, but it cannot be read reliably\n"
            "Please read the number from the plate image below.  \n"
            "Automatic reading is built for close-up Chinese plates."
        )
    else:
        md = f"# {result.text}\nPlease check it against the plate. The reader can be wrong."
    return rgb(shown), rgb(result.plate), md


def degrade_image(img, levels, restoration: bool):
    for kind, level in zip(LAB_ORDER, levels, strict=True):
        if level > 0:
            img, _ = degrade.apply(
                img, kind, CFG["degrade"][kind][int(level) - 1], seed=CFG["seed"]
            )
    if restoration:
        active = dict(zip(LAB_ORDER, levels, strict=True))
        for kind in RESTORE_ORDER:
            if active[kind] > 0:
                value = CFG["degrade"][kind][int(active[kind]) - 1]
                img, _ = restore.apply(img, kind, value, CFG["restore"])
    return img


def lab(choice, upload, blur, dark, noise, rotation, restoration):
    img, truth = load(choice, upload)
    img = degrade_image(img, [blur, dark, noise, rotation], restoration)
    return (rgb(img), *run_one("classical", img, truth), *run_one("deep", img, truth))


def steps(choice, upload):
    img, _ = load(choice, upload)
    result = PIPELINES["classical"].run(img, debug=True)
    return [(rgb(v), k) for k, v in result.stages.items()]


def results_tab():
    results = resolve(CFG["paths"]["results"])
    figures = [
        (str(results / "figures" / f), f.replace("_", " ").removesuffix(".png"))
        for f in (
            "robustness_plate_accuracy.png",
            "robustness_detection_recall.png",
            "restoration_gain.png",
        )
        if (results / "figures" / f).exists()
    ]
    subsets = results / "subsets.csv"
    table = (
        pd.read_csv(subsets)
        if subsets.exists()
        else pd.DataFrame({"info": ["Run `make experiments` to produce results/subsets.csv"]})
    )
    failures = sorted((results / "figures" / "failures").glob("*.jpg"))
    return figures, table, [(str(p), p.stem) for p in failures]


with gr.Blocks(title="Number plate recognition: classical vs deep learning") as demo:
    gr.Markdown(
        "# Number plate recognition: classical vs deep learning\n"
        "Pick a sample or upload a photo to read its plate. The other tabs compare the two "
        "pipelines and show where each one breaks."
    )
    if PIPELINES["classical"].matcher is None:
        gr.Markdown(
            "> Character templates not found, so the classical pipeline detects and segments "
            "but does not read. Build them with `python -m data.build_char_templates`."
        )
    with gr.Row():
        choice = gr.Dropdown(list(SAMPLES), value=next(iter(SAMPLES)), label="Input image")
        upload = gr.Image(type="numpy", label="…or upload", height=160)

    def pipeline_columns():
        outputs = []
        with gr.Row():
            for title in ("A · Classical", "B · Deep learning"):
                with gr.Column():
                    gr.Markdown(f"**{title}**")
                    outputs += [
                        gr.Image(label="Detected plate", height=320),
                        gr.Image(label="Rectified plate", height=90),
                        gr.Markdown(),
                    ]
        return outputs

    with gr.Tab("Read plate"):
        with gr.Row():
            with gr.Column(scale=2):
                found = gr.Image(label="Your photo", height=420)
            with gr.Column(scale=1):
                number = gr.Markdown()
                crop = gr.Image(label="Plate", height=200)
        read_inputs, read_outputs = [choice, upload], [found, crop, number]
        # runs by itself, no button to find
        choice.change(read_plate, read_inputs, read_outputs)
        upload.change(read_plate, read_inputs, read_outputs)
        demo.load(read_plate, read_inputs, read_outputs)

    with gr.Tab("Compare"):
        run = gr.Button("Run both pipelines", variant="primary")
        compare_out = pipeline_columns()
        run.click(compare, [choice, upload], compare_out)

    with gr.Tab("Degradation lab"):
        with gr.Row():
            with gr.Column(scale=1):
                sliders = [
                    gr.Slider(
                        0, 5, value=0, step=1, label=f"{k.replace('_', ' ').capitalize()} level"
                    )
                    for k in LAB_ORDER
                ]
                restoration = gr.Checkbox(label="Apply restoration")
                lab_run = gr.Button("Run both pipelines", variant="primary")
                gr.Markdown(
                    "Level 0 is off. Move a slider and both pipelines re-run on the same image."
                )
            with gr.Column(scale=2):
                degraded = gr.Image(label="Degraded input", height=320)
        lab_inputs = [choice, upload, *sliders, restoration]
        lab_outputs = [degraded, *pipeline_columns()]
        lab_run.click(lab, lab_inputs, lab_outputs)
        for slider in sliders:
            slider.release(lab, lab_inputs, lab_outputs)
        restoration.change(lab, lab_inputs, lab_outputs)

    with gr.Tab("Pipeline steps"):
        steps_run = gr.Button("Show classical pipeline stages", variant="primary")
        gallery = gr.Gallery(label="Edges → closing → candidates → plate → segmentation", columns=3)
        steps_run.click(steps, [choice, upload], gallery)

    with gr.Tab("Results"):
        refresh = gr.Button("Load results")
        curves = gr.Gallery(label="Robustness curves", columns=3)
        table = gr.Dataframe(label="CCPD condition subsets")
        failures = gr.Gallery(label="Failure gallery", columns=2)
        refresh.click(results_tab, None, [curves, table, failures])
        demo.load(results_tab, None, [curves, table, failures])


if __name__ == "__main__":
    demo.launch()

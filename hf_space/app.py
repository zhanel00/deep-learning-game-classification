"""Which game is on the screen? Gradio demo of the DSSC5113 course project.

Upload a photo or a screenshot of a game screen. The model (ConvNeXt-T fine-tuned on web screenshots of 11 games)
returns the 3 most likely games. Below the confidence threshold it abstains ("not sure / maybe another game").
Preprocessing is the same as in training/evaluation: EXIF rotation, grey bottom-right corner, resize 256,
centre crop 224, ImageNet normalisation. The text-based auto-rotation of the project (EasyOCR) is left out here.
"""
import json
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageOps
from torch import nn
from torchvision import models, transforms

HERE = Path(__file__).parent
WEIGHTS = HERE / "model.pt"                 # downloaded from the model repo at start-up if missing
MODEL_REPO = "Zhanel00/dssc5113-game-cls"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
CLASSES, NAMES = CONFIG["classes"], CONFIG["display_names"]
TEMPERATURE, TAU = CONFIG["temperature"], CONFIG["tau"]

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MASK_X0, MASK_Y0, MASK_COLOR = 0.84, 0.88, (124, 116, 104)
TRANSFORM = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                transforms.Normalize(MEAN, STD)])


def load_model():
    path = WEIGHTS
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(MODEL_REPO, "model.pt")
    m = models.convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(CLASSES))
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


MODEL = load_model()


def prepare(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    ImageDraw.Draw(img).rectangle([int(MASK_X0 * w), int(MASK_Y0 * h), w, h], fill=MASK_COLOR)
    return img


@torch.inference_mode()
def classify(img):
    if img is None:
        return {}, ""
    x = TRANSFORM(prepare(img)).unsqueeze(0)
    prob = torch.softmax(MODEL(x)[0] / TEMPERATURE, 0)
    top = prob.topk(3)
    scores = {NAMES[CLASSES[i]]: float(p) for p, i in zip(top.values, top.indices)}
    best = float(top.values[0])
    if best < TAU:
        verdict = f"Not sure (confidence {best:.2f} < {TAU:.2f}): maybe another game, or try a straighter, closer photo."
    else:
        verdict = f"{NAMES[CLASSES[int(top.indices[0])]]} (confidence {best:.2f})"
    return scores, verdict


examples = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))
demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Photo or screenshot of a game screen"),
    outputs=[gr.Label(num_top_classes=3, label="Top 3"), gr.Textbox(label="Answer")],
    examples=examples or None,
    title="Which game is on the screen?",
    description="ConvNeXt-T trained on web screenshots of 11 games (DSSC5113 course project). "
                "Games: " + ", ".join(NAMES[c] for c in CLASSES) + ".",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()

"""
STEP 6 - BUILD THE WEB PAGE
Packs web/template.html + engine.js + model.json + samples.json + result charts into ONE file:
web/index.html  (open by double-click; no server or internet needed).
"""
import base64, io, pathlib
from PIL import Image

w = pathlib.Path("web")


def img_uri(path, width):
    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


html = (w / "template.html").read_text(encoding="utf-8")
for key, val in {"/*ENGINE*/": (w / "engine.js").read_text(encoding="utf-8"),
                 "/*MODEL*/": (w / "model.json").read_text(encoding="utf-8"),
                 "/*SAMPLES*/": (w / "samples.json").read_text(encoding="utf-8"),
                 "{{IMG_ROC}}": img_uri("results/roc_pr_curves.png", 1300),
                 "{{IMG_FI}}": img_uri("results/feature_importance.png", 1000),
                 "{{IMG_CM}}": img_uri("results/confusion_matrices.png", 1500)}.items():
    html = html.replace(key, val)
(w / "index.html").write_text(html, encoding="utf-8")
print("Built web/index.html (%.0f KB)" % (len(html) / 1024))

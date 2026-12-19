"""Build a lightweight qualitative HTML gallery from an existing dataset."""
import argparse
import base64
import html
from pathlib import Path

from common import paths


def build(dataset, classes):
    for cls in classes:
        root = paths.synth_dir(dataset, cls)
        if not (root / "index.csv").is_file():
            print(f"Skip {root}: index.csv missing")
            continue
        cards = []
        for edit in sorted(p for p in root.iterdir() if p.is_dir()):
            edit_json = edit / "edit.json"
            if not edit_json.is_file():
                continue
            view = next((p for p in sorted(edit.iterdir()) if p.is_dir() and (p / "image.png").is_file()), None)
            if view is None:
                continue
            imgs = ""
            for filename, label in (("image.png", "Edit"), ("ref.png", "Clean reference"),
                                    ("mask.png", "Soft GT mask"), ("ref_jitter.png", "Jittered reference")):
                image_path = view / filename
                if not image_path.is_file():
                    continue
                encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
                imgs += (f'<figure><img src="data:image/png;base64,{encoded}" '
                         f'alt="{html.escape(label)}"><figcaption>{label}</figcaption></figure>')
            cards.append(f"<section><h2>{html.escape(edit.name)} · {html.escape(view.name)}</h2><div class='grid'>{imgs}</div></section>")
        page = "<!doctype html><meta charset='utf-8'><title>" + html.escape(cls) + " qualitative gallery</title>" + \
               "<style>body{font:16px sans-serif;margin:2rem;background:#f5f5f5}section{background:white;padding:1rem;margin:1rem 0} .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}img{width:100%;height:auto;border:1px solid #ccc}figure{margin:0}figcaption{text-align:center;padding:.3rem}</style>" + \
               f"<h1>{html.escape(dataset)} / {html.escape(cls)}</h1><p>First saved view for each edit. Inspect mask softness, visibility, and rendered plausibility alongside both references.</p>" + "".join(cards)
        (root / "gallery.html").write_text(page, encoding="utf-8")
        print(f"Wrote {root / 'gallery.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--classes", nargs="+", default=list(paths.CLASSES), choices=paths.CLASSES)
    args = parser.parse_args()
    build(args.dataset, args.classes)


if __name__ == "__main__":
    main()

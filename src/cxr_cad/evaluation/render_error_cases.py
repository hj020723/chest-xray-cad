"""Render Grad-CAM overlays for NIH errors and compare new scores with saved predictions."""

import argparse
import base64
import io
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw

from cxr_cad.inference.ensemble import FrozenEnsemble
from cxr_cad.paths import ROOT

COLUMNS = 4
CELL_WIDTH, CELL_HEIGHT = 280, 174
PREVIEW_SIZE = (136, 136)


def render(image_dir, cases, output, device):
    """Explain the disease recorded for each error and reapply its original threshold."""
    model = FrozenEnsemble(device)
    output.mkdir(parents=True, exist_ok=True)
    cases_table = pd.read_csv(cases)
    for error_type, subset in cases_table.groupby("Error"):
        row_count = (len(subset) + COLUMNS - 1) // COLUMNS
        sheet = Image.new("RGB", (COLUMNS * CELL_WIDTH, row_count * CELL_HEIGHT), "white")
        draw = ImageDraw.Draw(sheet)
        for position, (row_index, row) in enumerate(subset.iterrows()):
            image_name = row["Image Index"]
            with Image.open(image_dir / image_name) as original:
                result = model.explain(original, row.Disease)
                overlay_bytes = base64.b64decode(result["overlay_base64"])
                overlay_stem = f"{error_type}_{row.Disease}_{Path(image_name).stem}"
                (output / (overlay_stem + ".png")).write_bytes(overlay_bytes)
                grid_row, grid_column = divmod(position, COLUMNS)
                x, y = grid_column * CELL_WIDTH, grid_row * CELL_HEIGHT
                sheet.paste(original.convert("RGB").resize(PREVIEW_SIZE), (x, y))
                with Image.open(io.BytesIO(overlay_bytes)) as overlay:
                    sheet.paste(overlay.resize(PREVIEW_SIZE), (x + PREVIEW_SIZE[0] + 2, y))
                draw.text((x, y + PREVIEW_SIZE[1] + 1), f"{row.Disease} {image_name}", fill="black")
            cases_table.at[row_index, "Replay_probability"] = result["probability"]
            cases_table.at[row_index, "Replay_positive"] = int(
                result["probability"] >= row.Threshold
            )
        sheet.save(output / (error_type + "_review.jpg"), quality=94)
    cases_table.to_csv(output / "replay.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=ROOT / "reports/validation/error_cases.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/cam_review")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    render(args.image_dir, args.cases, args.output, args.device)

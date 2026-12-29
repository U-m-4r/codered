"""Was every clip filmed as its layout card says?  Compares the vision results with configs/layout_cards.json -> data/extracted/card_check.csv

  python vision/check_cards.py
The plans always use what the video shows, not the card. This only tells us about mix-ups: swapped cubes, wrong bins, wrong pick order, misnamed files.
"""
import json
import numpy as np
import pandas as pd
from common import COLOURS, OUT, ROOT

CARDS = json.loads((ROOT / "configs/layout_cards.json").read_text())
FAR_CM = 4.0        # further than this from the card is worth a look

rows = []
for name, card in CARDS.items():
    f = next(OUT.glob(f"{name}_clip_*.json"), None)
    if f is None:
        rows.append(dict(layout=name, split=card["split"], note="no plan file"))
        continue
    p = json.loads(f.read_text())
    off = {c: float(np.linalg.norm(np.subtract(p["initial_cubes"][c], card["cubes"][c]))) if p["initial_cubes"][c] else np.nan for c in COLOURS}
    order, bins = [k["cube"] for k in p["picks"]], p["bin_order_left_to_right"]
    note = [] if bins == card["bins_left_to_right"] else [f"bins {' '.join(bins)}, card {' '.join(card['bins_left_to_right'])}"]
    note += [] if order == card["pick_order"] else [f"picked {' '.join(order)}, card {' '.join(card['pick_order'])}"]
    note += [f"{c} cube {v:.1f} cm off" for c, v in off.items() if not v <= FAR_CM]
    rows.append(dict(layout=name, split=p["split"], accepted=p["qa"]["accepted"], failed_checks=";".join(p["qa"]["failed_checks"]), **{f"{c}_off_cm": round(v, 1) for c, v in off.items()}, note="; ".join(note)))
d = pd.DataFrame(rows)
d.to_csv(OUT / "card_check.csv", index=False)
print(f"{len(d)} cards, {int(d.accepted.eq(True).sum())} clips pass all checks, {int(d.note.eq('').sum())} filmed as on the card")
print("typical distance from the card, cm:", d[[f"{c}_off_cm" for c in COLOURS]].median().to_dict())
print(d[d.note.ne("") | ~d.accepted.eq(True)].to_string(index=False))

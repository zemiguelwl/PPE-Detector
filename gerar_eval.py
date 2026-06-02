"""
gerar_eval.py — Gerar eval.json para cada modelo no test set
=============================================================
Uso:
    python gerar_eval.py

Gera:
    modelos/epi-detector-v1/eval.json
    modelos/epi-detector-v2/eval.json
    modelos/epi-detector-v3/eval.json
"""

import json
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

MODELS = [
    {
        "name":     "epi-detector-v1",
        "weights":  "modelos/epi-detector-v1/primeiro_modelo.pt",
        "data":     "data.yaml",
        "out":      "modelos/epi-detector-v1/eval.json",
        "val_name": "val",
    },
    {
        "name":     "epi-detector-v2",
        "weights":  "modelos/epi-detector-v2/segundo_modelo.pt",
        "data":     "data.yaml",
        "out":      "modelos/epi-detector-v2/eval.json",
        "val_name": "val-2",
    },
    {
        "name":     "epi-detector-v3",
        "weights":  "modelos/epi-detector-v3/terceiro_modelo.pt",
        "data":     "data.yaml",
        "out":      "modelos/epi-detector-v3/eval.json",
        "val_name": "val-3",
    },
]


def run_eval(cfg):
    print(f"\n{'='*60}")
    print(f"Modelo  : {cfg['name']}")
    print(f"Pesos   : {cfg['weights']}")
    print(f"Dataset : {cfg['data']} (split=test)")
    print(f"{'='*60}")

    model = YOLO(cfg["weights"])
    metrics = model.val(
        data=cfg["data"], split="test", verbose=True,
        name=cfg["val_name"], exist_ok=True,
    )

    names = model.names  # {0: 'bare-hand', 1: 'cutter', ...}

    per_class_ap50 = {}
    if hasattr(metrics, "ap_class_index") and metrics.ap_class_index is not None:
        for i, cls_idx in enumerate(metrics.ap_class_index):
            cls_name = names.get(int(cls_idx), str(cls_idx))
            per_class_ap50[cls_name] = round(float(metrics.box.ap50[i]), 4)

    payload = {
        "model":     cfg["name"],
        "weights":   cfg["weights"],
        "dataset":   cfg["data"],
        "split":     "test",
        "timestamp": datetime.now().isoformat(),
        "metrics": {
            "map50":       round(float(metrics.box.map50),  4),
            "map5095":     round(float(metrics.box.map),    4),
            "precision":   round(float(metrics.box.mp),     4),
            "recall":      round(float(metrics.box.mr),     4),
            "per_class_ap50": per_class_ap50,
        },
    }

    out_path = Path(cfg["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nmAP@0.5    : {payload['metrics']['map50']}")
    print(f"mAP@0.5:95 : {payload['metrics']['map5095']}")
    print(f"Precision  : {payload['metrics']['precision']}")
    print(f"Recall     : {payload['metrics']['recall']}")
    print(f"\nEval JSON guardado: {out_path}")
    return payload


if __name__ == "__main__":
    results = []
    for cfg in MODELS:
        results.append(run_eval(cfg))

    print("\n" + "="*60)
    print("RESUMO")
    print("="*60)
    for r in results:
        m = r["metrics"]
        print(f"{r['model']:<22}  mAP@50={m['map50']:.3f}  mAP@50:95={m['map5095']:.3f}")
    print("\nConcluido.")

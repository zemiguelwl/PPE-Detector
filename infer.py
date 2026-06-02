"""
infer.py — Script de inferência standalone para EPI Detector
=============================================================
Uso:
    python infer.py --model modelos/epi-detector-v1/primeiro_modelo.pt --image foto.jpg
    python infer.py --model modelos/epi-detector-v2/segundo_modelo.pt --image foto.jpg --conf 0.40
    python infer.py --model ... --image ... --output resultado.json

Thresholds (mesmo sistema que epi_detector.py):
    --conf           threshold geral para EPI e person (default: 0.40)
    --tool-conf      threshold para ferramentas no passe principal (default: 0.30)
    --tool-crop-conf threshold para ferramentas no passe de crop (default: 0.20)
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import cv2
from ultralytics import YOLO

# ─── Thresholds (idênticos a epi_detector.py) ─────────────────────────────────
DEFAULT_CONF      = 0.40   # EPI e person
TOOL_CONF         = 0.30   # ferramentas - principal
TOOL_CROP_CONF    = 0.20   # ferramentas - junto ao corpo

TOOL_CLASSES = {"hammer", "drill", "cutter"}

EPI_LABELS = {
    "helmet":    "Capacete",
    "glasses":   "Oculos de protecao",
    "vest":      "Colete refletor",
    "glove":     "Luva",
    "bare-hand": "Mao exposta",
}
TOOL_LABELS = {"hammer": "Martelo", "drill": "Furadeira", "cutter": "X-ato"}
CLASS_COLORS = {
    "helmet":    (72, 194, 72),
    "glasses":   (72, 194, 72),
    "vest":      (72, 194, 72),
    "glove":     (72, 194, 72),
    "bare-hand": (48, 170, 220),
    "hammer":    (210, 140, 30),
    "drill":     (210, 140, 30),
    "cutter":    (210, 140, 30),
    "person":    (155, 155, 155),
}


def parse_args():
    p = argparse.ArgumentParser(description="EPI Detector - inferência em imagem")
    p.add_argument("--model",           required=True, help="Caminho para o ficheiro .pt")
    p.add_argument("--image",           required=True, help="Caminho para a imagem de entrada")
    p.add_argument("--conf",            type=float, default=DEFAULT_CONF,
                   help=f"Threshold geral para EPI e person (default: {DEFAULT_CONF})")
    p.add_argument("--tool-conf",       type=float, default=TOOL_CONF,
                   help=f"Threshold para ferramentas - passe principal (default: {TOOL_CONF})")
    p.add_argument("--tool-crop-conf",  type=float, default=TOOL_CROP_CONF,
                   help=f"Threshold para ferramentas - passe de crop (default: {TOOL_CROP_CONF})")
    p.add_argument("--output",          default=None,
                   help="Caminho para guardar JSON com resultados (opcional)")
    return p.parse_args()


# ─── Crop helpers (idênticos a epi_detector.py) ───────────────────────────────

def _enhance_crop(crop):
    """CLAHE no canal L para aumentar contraste local — distingue ferramentas da roupa."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _tool_near_person(person_bbox, tool_bbox):
    """Verifica se uma ferramenta está na zona de associação da pessoa."""
    pb = person_bbox
    pw = pb[2] - pb[0]
    ph = pb[3] - pb[1]
    mx = max(pw * 0.85, 180)
    my = max(ph * 0.55, 120)
    tool_cx = (tool_bbox[0] + tool_bbox[2]) / 2
    tool_cy = (tool_bbox[1] + tool_bbox[3]) / 2
    return (pb[0] - mx <= tool_cx <= pb[2] + mx and
            pb[1] - my <= tool_cy <= pb[3] + my)


def detect_tools_in_crops(img, model, persons, conf):
    """2.º passe de inferência em crop de cada pessoa para ferramentas junto ao corpo."""
    new_dets = []
    fh, fw = img.shape[:2]
    for pd in persons:
        x1, y1, x2, y2 = [int(v) for v in pd["bbox_xyxy"]]
        pad = 80
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(fw, x2 + pad), min(fh, y2 + pad)
        crop = img[cy1:cy2, cx1:cx2]
        if crop.shape[0] < 32 or crop.shape[1] < 32:
            continue
        crop = _enhance_crop(crop)
        r2 = model.predict(source=crop, conf=conf, verbose=False)[0]
        for box in r2.boxes:
            cls_name = r2.names[int(box.cls)]
            if cls_name not in TOOL_CLASSES:
                continue
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            new_dets.append({
                "class":      cls_name,
                "confidence": round(float(box.conf), 4),
                "bbox_xyxy":  [round(bx1 + cx1, 1), round(by1 + cy1, 1),
                               round(bx2 + cx1, 1), round(by2 + cy1, 1)],
                "bbox_wh":    [round(bx2 - bx1, 1), round(by2 - by1, 1)],
            })
    return new_dets


# ─── Anotação visual ──────────────────────────────────────────────────────────

def annotate(img, detections):
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
        cls = d["class"]
        conf = d["confidence"]
        col = CLASS_COLORS.get(cls, (200, 200, 200))
        label = EPI_LABELS.get(cls) or TOOL_LABELS.get(cls) or cls.replace("-", " ").title()
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        text = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 8, y1), col, -1)
        cv2.putText(img, text, (x1 + 4, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    model_path = Path(args.model)
    image_path = Path(args.image)

    if not model_path.exists():
        print(f"ERRO: modelo nao encontrado: {model_path}")
        sys.exit(1)
    if not image_path.exists():
        print(f"ERRO: imagem nao encontrada: {image_path}")
        sys.exit(1)

    conf       = args.conf
    tool_conf  = args.tool_conf
    crop_conf  = args.tool_crop_conf

    print(f"Modelo        : {model_path}")
    print(f"Imagem        : {image_path}")
    print(f"Conf EPI      : {conf:.0%}")
    print(f"Conf Tools    : {tool_conf:.0%}")
    print(f"Conf Crop     : {crop_conf:.0%}")
    print()

    model = YOLO(str(model_path))

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"ERRO: nao foi possivel carregar a imagem: {image_path}")
        sys.exit(1)

    # Passe principal - YOLO recebe o threshold mais baixo dos dois para não filtrar ferramentas
    results = model.predict(source=img, conf=min(conf, tool_conf), verbose=False)
    r = results[0]

    # Filtro por classe: ferramentas usam tool_conf, o resto usa conf
    detections = []
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_name = r.names[int(box.cls)]
        conf_val = float(box.conf)
        thr = tool_conf if cls_name in TOOL_CLASSES else conf
        if conf_val < thr:
            continue
        detections.append({
            "class":      cls_name,
            "confidence": round(conf_val, 4),
            "bbox_xyxy":  [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "bbox_wh":    [round(x2 - x1, 1), round(y2 - y1, 1)],
        })

    # 2.º passe em crop por cada pessoa sem ferramenta na sua zona de associação
    persons = [d for d in detections if d["class"] == "person"]
    persons_no_tool = [
        p for p in persons
        if not any(
            d["class"] in TOOL_CLASSES and _tool_near_person(p["bbox_xyxy"], d["bbox_xyxy"])
            for d in detections
        )
    ]
    if persons_no_tool:
        crop_dets = detect_tools_in_crops(img, model, persons_no_tool, crop_conf)
        detections.extend(crop_dets)

    detections.sort(key=lambda d: d["confidence"], reverse=True)

    # Imprimir resultados no terminal
    if not detections:
        print("Nenhuma deteção encontrada.")
    else:
        print(f"{'Classe':<16} {'Confiança':>10}  {'BBox (x1,y1,x2,y2)'}")
        print("-" * 68)
        for d in detections:
            bbox_str = "({:.0f},{:.0f},{:.0f},{:.0f})".format(*d["bbox_xyxy"])
            print(f"{d['class']:<16} {d['confidence']:>9.1%}  {bbox_str}")
        print()
        print(f"Total de deteções: {len(detections)}")

    # Guardar imagem anotada
    annotated = annotate(img.copy(), detections)
    out_img = image_path.with_stem(image_path.stem + "_annotated")
    cv2.imwrite(str(out_img), annotated)
    print(f"\nImagem anotada guardada: {out_img}")

    # Guardar JSON se pedido
    if args.output:
        payload = {
            "model":      str(model_path),
            "image":      str(image_path),
            "thresholds": {
                "conf":           conf,
                "tool_conf":      tool_conf,
                "tool_crop_conf": crop_conf,
            },
            "timestamp":  datetime.now().isoformat(),
            "image_size": {"width": img.shape[1], "height": img.shape[0]},
            "detections": detections,
            "summary": {
                "total":    len(detections),
                "by_class": {},
            },
        }
        for d in detections:
            payload["summary"]["by_class"].setdefault(d["class"], 0)
            payload["summary"]["by_class"][d["class"]] += 1

        out_json = Path(args.output)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Resultados JSON guardados: {out_json}")


if __name__ == "__main__":
    main()

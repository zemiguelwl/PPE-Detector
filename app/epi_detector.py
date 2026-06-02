"""
epi_detector.py - Sistema de Detecao de EPI em Tempo Real
==========================================================
Corre com: python epi_detector.py

Controlos:
  M  - Alternar modo (Operacional / Diagnostico)
  S  - Selecionar modelo (cicla pelos .pt disponíveis)
  +  - Aumentar threshold de confianca
  -  - Diminuir threshold de confianca
  E  - Exportar detecoes do frame atual para JSON
  F  - Fullscreen / janela normal
  Q  - Sair
"""

import argparse
import cv2
import json
import time
import numpy as np
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACAO
# ─────────────────────────────────────────────────────────────────────────────

CAMERA_ID = 0
DEFAULT_CONF = 0.40
TOOL_CONF      = 0.30   # threshold mais baixo para ferramentas (mais difíceis de detetar)
TOOL_CROP_CONF = 0.20   # threshold do segundo passe em crop (ferramentas junto ao corpo)

MODE_OPERATIONAL = 0
MODE_DIAGNOSTIC  = 1

TOOL_REQUIREMENTS = {
    "hammer": ["vest", "helmet", "glasses"],
    "drill":  ["vest", "helmet", "glasses", "glove"],
    "cutter": ["vest", "glove"],
}

HAND_CLASSES = {"bare-hand", "glove"}
TOOL_CLASSES = set(TOOL_REQUIREMENTS.keys())
EPI_CLASSES  = {"helmet", "glasses", "vest", "glove"}

EPI_BODY_ZONES = {
    "helmet":  (0.00, 0.32),
    "glasses": (0.00, 0.38),
    "vest":    (0.12, 0.72),
}

PROXIMITY_PX = 180

EPI_LABELS  = {"helmet": "Capacete", "glasses": "Oculos",
               "vest": "Colete",     "glove":   "Luvas"}
TOOL_LABELS = {"hammer": "Martelo", "drill": "Furadeira", "cutter": "X-ato"}

# ─────────────────────────────────────────────────────────────────────────────
# DESCOBERTA DE MODELOS
# ─────────────────────────────────────────────────────────────────────────────

KNOWN_MODELS = [
    ("Primeiro Modelo", "modelos/epi-detector-v1/primeiro_modelo.pt"),
    ("Segundo Modelo",  "modelos/epi-detector-v2/segundo_modelo.pt"),
    ("Terceiro Modelo", "modelos/epi-detector-v3/terceiro_modelo.pt"),
]


def discover_models():
    """Devolve lista de (nome, path) apenas para os modelos conhecidos que existem."""
    found = []
    for name, path in KNOWN_MODELS:
        p = Path(path)
        if p.exists():
            found.append((name, str(p)))
    return found if found else [("modelo", "model.pt")]


# ─────────────────────────────────────────────────────────────────────────────
# PALETA
# ─────────────────────────────────────────────────────────────────────────────
class C:
    OK        = ( 72, 194,  72)
    FAIL      = ( 48,  48, 210)
    WARN      = ( 48, 170, 220)
    TOOL      = (210, 140,  30)
    NEUTRAL   = (155, 155, 155)
    WHITE     = (255, 255, 255)
    BLACK     = (  0,   0,   0)
    SB_BG     = ( 18,  22,  30)
    PANEL_BG  = ( 24,  28,  38)
    CARD_BG   = ( 32,  36,  48)
    DIVIDER   = ( 50,  54,  70)
    ACCENT    = (200, 150,  50)
    ACCENT2   = ( 80, 180, 240)
    HDR_BG    = ( 14,  18,  26)
    LIVE      = ( 60, 210,  80)
    DIM       = ( 80,  80,  95)

FONT  = cv2.FONT_HERSHEY_SIMPLEX
FONTB = cv2.FONT_HERSHEY_DUPLEX

stats = {"total": 0, "frames": 0, "conf": 0, "nconf": 0, "t0": time.time()}

# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRIA
# ─────────────────────────────────────────────────────────────────────────────

def ctr(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)

def dist(a, b):
    ax, ay = ctr(a); bx, by = ctr(b)
    return ((ax-bx)**2+(ay-by)**2)**0.5

def overlap(a, b):
    return not (a[2]<b[0] or b[2]<a[0] or a[3]<b[1] or b[3]<a[1])

def vpos(obj, person):
    cy = (obj[1]+obj[3])/2
    ph = person[3]-person[1]
    return (cy-person[1])/ph if ph else 0.5

def pin(cx, cy, b):
    return b[0]<=cx<=b[2] and b[1]<=cy<=b[3]

# ─────────────────────────────────────────────────────────────────────────────
# SEGUNDO PASSE - CROP DA PESSOA
# ─────────────────────────────────────────────────────────────────────────────

def _enhance_crop(crop):
    """CLAHE no canal L para aumentar contraste local - ajuda a distinguir ferramentas da roupa."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def detect_tools_in_crops(frame, model, persons, conf=TOOL_CROP_CONF):
    """Corre inferência em crop de cada pessoa para apanhar ferramentas junto ao corpo."""
    new_dets = []
    fh, fw = frame.shape[:2]
    tool_ids = [k for k, v in model.names.items() if v in TOOL_CLASSES]
    if not tool_ids:
        return new_dets
    for pd in persons:
        x1, y1, x2, y2 = pd["bbox"]
        pad = 80
        cx1 = max(0, int(x1) - pad)
        cy1 = max(0, int(y1) - pad)
        cx2 = min(fw, int(x2) + pad)
        cy2 = min(fh, int(y2) + pad)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.shape[0] < 32 or crop.shape[1] < 32:
            continue
        crop = _enhance_crop(crop)
        r2 = model.predict(source=crop, conf=conf, verbose=False, device="cpu")[0]
        for box in r2.boxes:
            cls_name = model.names[int(box.cls)]
            if cls_name not in TOOL_CLASSES:
                continue
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            new_dets.append({
                "class":      cls_name,
                "confidence": float(box.conf),
                "bbox":       [bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1],
            })
    return new_dets


# ─────────────────────────────────────────────────────────────────────────────
# COMPLIANCE
# ─────────────────────────────────────────────────────────────────────────────

def assoc(pb, dets):
    pw = pb[2] - pb[0]
    ph = pb[3] - pb[1]
    # EPI zone: perto do corpo
    exp = [pb[0]-180, pb[1]-200, pb[2]+180, pb[3]+300]
    # Tool zone
    mx = max(pw * 0.85, 180)   
    my = max(ph * 0.55, 120)  
    tool_zone = [pb[0] - mx, pb[1] - my, pb[2] + mx, pb[3] + my]
    result = []
    for d in dets:
        if d["class"] == "person":
            continue
        cx, cy = ctr(d["bbox"])
        if d["class"] in TOOL_CLASSES:
            if tool_zone[0] <= cx <= tool_zone[2] and tool_zone[1] <= cy <= tool_zone[3]:
                result.append(d)
        else:
            if pin(cx, cy, exp):
                result.append(d)
    return result

def active_tool(assoc_dets, all_dets=None, pb=None):
    tools = [d for d in assoc_dets if d["class"] in TOOL_CLASSES]

    # Fallback: procura em todo o frame a ferramenta mais próxima desta pessoa
    if not tools and all_dets and pb:
        frame_tools = [d for d in all_dets if d["class"] in TOOL_CLASSES]
        if frame_tools:
            px = (pb[0] + pb[2]) / 2
            py = pb[1] + (pb[3] - pb[1]) * 0.65  # zona das mãos (65% do corpo)
            def dist_to_hands(t):
                tx, ty = ctr(t["bbox"])
                return ((tx - px) ** 2 + (ty - py) ** 2) ** 0.5
            nearest = min(frame_tools, key=dist_to_hands)
            person_h = pb[3] - pb[1]
            if dist_to_hands(nearest) < person_h * 1.8:
                tools = [nearest]

    if not tools: return None
    hands = [d for d in assoc_dets if d["class"] in HAND_CLASSES]
    if hands:
        near = [t for t in tools
                if any(dist(t["bbox"],h["bbox"])<PROXIMITY_PX or overlap(t["bbox"],h["bbox"]) for h in hands)]
        if near:
            return max(near, key=lambda d: d["confidence"])
        # bare-hand visível mas não perto de nenhuma ferramenta → ferramenta está no fundo, não em uso
        if any(h["class"] == "bare-hand" for h in hands):
            return None
    return max(tools, key=lambda d: d["confidence"])

def glove_ok(gd, pb, assoc_dets):
    gb = gd["bbox"]
    for d in assoc_dets:
        if d["class"]=="bare-hand":
            if overlap(gb,d["bbox"]) or dist(gb,d["bbox"])<PROXIMITY_PX*0.8: return True
    for d in assoc_dets:
        if d["class"] in TOOL_CLASSES:
            if dist(gb,d["bbox"])<PROXIMITY_PX: return True
    return vpos(gb, pb) >= 0.35

def epi_ok(cls, det, pb, assoc_dets):
    if cls == "glove": return glove_ok(det, pb, assoc_dets)
    if cls not in EPI_BODY_ZONES: return True
    vp = vpos(det["bbox"], pb)
    mn, mx = EPI_BODY_ZONES[cls]
    return mn <= vp <= mx

def compliance(pd, assoc_dets, all_dets=None):
    pb = pd["bbox"]
    td = active_tool(assoc_dets, all_dets, pb)
    tn = td["class"] if td else None
    req = TOOL_REQUIREMENTS.get(tn, []) if tn else []
    if not req:
        return {"tool": tn, "required": [], "status": {}, "compliant": None}
    bare = any(d["class"]=="bare-hand" for d in assoc_dets)
    st = {}
    for epi in req:
        cands = [d for d in assoc_dets if d["class"]==epi]
        if epi=="glove" and bare and not cands:
            st[epi] = {"present":False,"worn":False,"reason":"Mao exposta"}
        elif not cands:
            st[epi] = {"present":False,"worn":False,"reason":"Ausente"}
        else:
            best = max(cands, key=lambda d: d["confidence"])
            w = epi_ok(epi, best, pb, assoc_dets)
            st[epi] = {"present":True,"worn":w,"reason":"OK" if w else "Mal colocado"}
    return {"tool":tn,"required":req,"status":st,"compliant":all(v["worn"] for v in st.values())}

# ─────────────────────────────────────────────────────────────────────────────
# EXPORTACAO JSON
# ─────────────────────────────────────────────────────────────────────────────

def build_frame_json(dets, persons, comps, model_name, conf_threshold, frame_shape):
    persons_out = []
    for pd, comp in zip(persons, comps):
        persons_out.append({
            "bbox": [round(v, 1) for v in pd["bbox"]],
            "confidence": round(pd["confidence"], 4),
            "tool_detected": comp["tool"],
            "required_epi": comp["required"],
            "compliant": comp["compliant"],
            "epi_status": {
                k: {"present": v["present"], "worn": v["worn"], "reason": v["reason"]}
                for k, v in comp["status"].items()
            },
        })

    all_dets = []
    for d in dets:
        all_dets.append({
            "class":      d["class"],
            "confidence": round(d["confidence"], 4),
            "bbox":       [round(v, 1) for v in d["bbox"]],
        })

    return {
        "timestamp":      datetime.now().isoformat(),
        "model":          model_name,
        "conf_threshold": conf_threshold,
        "image_size":     {"width": frame_shape[1], "height": frame_shape[0]},
        "detections":     all_dets,
        "persons":        persons_out,
        "summary": {
            "total_detections": len(dets),
            "persons_detected": len(persons),
            "compliant":        sum(1 for c in comps if c["compliant"] is True),
            "non_compliant":    sum(1 for c in comps if c["compliant"] is False),
            "no_tool":          sum(1 for c in comps if c["compliant"] is None),
        },
    }


def export_json(payload, path="inferencia_export.json"):
    out = Path(path)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"JSON exportado: {out}")

# ─────────────────────────────────────────────────────────────────────────────
# DESENHO UTILITARIO
# ─────────────────────────────────────────────────────────────────────────────

def t(img, s, pos, sc=0.44, col=C.WHITE, th=1, f=FONT):
    cv2.putText(img, s, pos, f, sc, C.BLACK, th+2, cv2.LINE_AA)
    cv2.putText(img, s, pos, f, sc, col,    th,   cv2.LINE_AA)

def fill(img, x1, y1, x2, y2, col, alpha=1.0):
    if alpha < 1.0:
        ov = img.copy()
        cv2.rectangle(ov,(x1,y1),(x2,y2),col,-1)
        cv2.addWeighted(ov,alpha,img,1-alpha,0,img)
    else:
        cv2.rectangle(img,(x1,y1),(x2,y2),col,-1)

def pill(img, s, x, y, bg, tc=C.BLACK, sc=0.42, f=FONTB):
    (tw,th),_ = cv2.getTextSize(s,f,sc,1)
    px,py = 6,4
    cv2.rectangle(img,(x,y-th-py*2),(x+tw+px*2,y),bg,-1)
    cv2.putText(img,s,(x+px,y-py),f,sc,tc,1,cv2.LINE_AA)

def cbox(img, x1, y1, x2, y2, col, th=2, cl=18):
    cv2.rectangle(img,(x1,y1),(x2,y2),col,1)
    for cx,cy,sx,sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(img,(cx,cy),(cx+sx*cl,cy),col,th+1)
        cv2.line(img,(cx,cy),(cx,cy+sy*cl),col,th+1)

def missing_indicator(img, pb, epi_cls):
    x1,y1,x2,y2 = [int(v) for v in pb]
    pw,ph = x2-x1, y2-y1
    zmap = {"helmet":(0.00,0.30),"glasses":(0.05,0.38),"vest":(0.25,0.68),"glove":(0.60,0.95)}
    if epi_cls not in zmap: return
    zt,zb = zmap[epi_cls]
    ey1,ey2 = int(y1+ph*zt), int(y1+ph*zb)
    ex1,ex2 = int(x1+pw*0.15), int(x2-pw*0.15)
    fill(img,ex1,ey1,ex2,ey2,C.FAIL,0.15)
    d = 8
    for i in range(ex1,ex2,d*2):
        cv2.line(img,(i,ey1),(min(i+d,ex2),ey1),C.FAIL,1)
        cv2.line(img,(i,ey2),(min(i+d,ex2),ey2),C.FAIL,1)
    for i in range(ey1,ey2,d*2):
        cv2.line(img,(ex1,i),(ex1,min(i+d,ey2)),C.FAIL,1)
        cv2.line(img,(ex2,i),(ex2,min(i+d,ey2)),C.FAIL,1)
    lbl = EPI_LABELS.get(epi_cls,epi_cls).upper()+" AUSENTE"
    pill(img,lbl,ex1,ey1,C.FAIL,C.WHITE,sc=0.34)

# ─────────────────────────────────────────────────────────────────────────────
# RENDER - MODO OPERACIONAL
# ─────────────────────────────────────────────────────────────────────────────

def render_op(disp, dets, persons, comps):
    for pd,comp in zip(persons,comps):
        x1,y1,x2,y2 = [int(v) for v in pd["bbox"]]
        if comp["compliant"] is None:
            col,lbl,sub = C.NEUTRAL,"TRABALHADOR",""
        elif comp["compliant"]:
            col = C.OK; lbl = "CONFORME"
            sub = TOOL_LABELS.get(comp["tool"],"") if comp["tool"] else ""
        else:
            col = C.FAIL; lbl = "NAO CONFORME"
            miss = [EPI_LABELS.get(k,k) for k,v in comp["status"].items() if not v["worn"]]
            tool_str = TOOL_LABELS.get(comp["tool"], comp["tool"]) if comp["tool"] else ""
            parts = ([tool_str] if tool_str else []) + (["Falta: "+", ".join(miss)] if miss else [])
            sub = "  |  ".join(parts)
        if comp["compliant"] is False and comp["status"]:
            for epi, info in comp["status"].items():
                if not info["worn"]:
                    missing_indicator(disp, pd["bbox"], epi)
        cbox(disp,x1,y1,x2,y2,col)
        pill(disp,lbl,x1,y1,col,C.WHITE if col==C.FAIL else C.BLACK,sc=0.50)
        if sub:
            t(disp,sub,(x1+4,y2+18),sc=0.36,col=col)

# ─────────────────────────────────────────────────────────────────────────────
# RENDER - MODO DIAGNOSTICO
# ─────────────────────────────────────────────────────────────────────────────

def render_diag(disp, dets, persons, comps):
    worn_map = {}
    for pd,comp in zip(persons,comps):
        if not comp or not comp["status"]: continue
        for epi_cls,info in comp["status"].items():
            for d in assoc(pd["bbox"],dets):
                if d["class"]==epi_cls:
                    worn_map[id(d)] = info["worn"]

    for d in dets:
        if d["class"] in TOOL_CLASSES:
            x1,y1,x2,y2 = [int(v) for v in d["bbox"]]
            cv2.rectangle(disp,(x1,y1),(x2,y2),C.TOOL,2)
            pill(disp,f"{TOOL_LABELS.get(d['class'],d['class'])}  {d['confidence']:.0%}",
                 x1,y1,C.TOOL,C.BLACK,sc=0.40)

    for d in dets:
        if d["class"] in EPI_CLASSES:
            x1,y1,x2,y2 = [int(v) for v in d["bbox"]]
            worn = worn_map.get(id(d),True)
            col = C.OK if worn else C.WARN
            cv2.rectangle(disp,(x1,y1),(x2,y2),col,2)
            lbl = f"{EPI_LABELS.get(d['class'],d['class'])}  {d['confidence']:.0%}"
            (tw,th),_ = cv2.getTextSize(lbl,FONT,0.36,1)
            cv2.rectangle(disp,(x1,y2),(x1+tw+10,y2+th+8),col,-1)
            cv2.putText(disp,lbl,(x1+5,y2+th+3),FONT,0.36,C.BLACK,1,cv2.LINE_AA)

    for d in dets:
        if d["class"]=="bare-hand":
            x1,y1,x2,y2 = [int(v) for v in d["bbox"]]
            cv2.rectangle(disp,(x1,y1),(x2,y2),C.WARN,1)
            t(disp,"Mao exposta",(x1,y1-6),sc=0.34,col=C.WARN)

    for pd,comp in zip(persons,comps):
        x1,y1,x2,y2 = [int(v) for v in pd["bbox"]]
        if comp["compliant"] is None: col,lbl = C.NEUTRAL,"TRABALHADOR"
        elif comp["compliant"]:        col,lbl = C.OK,"CONFORME"
        else:                          col,lbl = C.FAIL,"NAO CONFORME"
        cbox(disp,x1,y1,x2,y2,col)
        pill(disp,lbl,x1,y1,col,C.WHITE if col==C.FAIL else C.BLACK,sc=0.46)
        if comp["status"]:
            missing = [epi for epi,info in comp["status"].items() if not info["present"]]
            if missing:
                px = x2 + 6
                py = y1
                for epi_cls in missing:
                    lbl = EPI_LABELS.get(epi_cls, epi_cls).upper()
                    (tw, th), _ = cv2.getTextSize(lbl, FONTB, 0.38, 1)
                    pad_x, pad_y = 6, 4
                    bx2 = px + tw + pad_x * 2
                    by2 = py + th + pad_y * 2
                    cv2.rectangle(disp, (px, py), (bx2, by2), C.FAIL, -1)
                    cv2.putText(disp, lbl, (px + pad_x, by2 - pad_y),
                                FONTB, 0.38, C.WHITE, 1, cv2.LINE_AA)
                    py = by2 + 3
        if comp["tool"]:
            t(disp,f"Ferramenta: {TOOL_LABELS.get(comp['tool'],comp['tool'])}",
              (x1+4,y2+16),sc=0.36,col=C.TOOL)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER DA CAMARA
# ─────────────────────────────────────────────────────────────────────────────

def draw_header(disp, fps, mode, model_name):
    h,w = disp.shape[:2]
    fill(disp,0,0,w,38,C.HDR_BG,0.88)
    cv2.line(disp,(0,38),(w,38),C.DIVIDER,1)
    ts = datetime.now().strftime("%H:%M:%S")
    fill(disp,8,6,90,30,C.CARD_BG)
    cv2.rectangle(disp,(8,6),(90,30),C.DIVIDER,1)
    cv2.putText(disp,ts,(14,24),FONTB,0.44,C.ACCENT,1,cv2.LINE_AA)
    cv2.putText(disp,"Camara Principal",(100,24),FONTB,0.46,C.WHITE,1,cv2.LINE_AA)
    cv2.putText(disp,f"{w}x{h} @ {fps:.0f}fps",(290,24),FONT,0.34,C.DIM,1,cv2.LINE_AA)
    # Model name in center
    (mw,_),_ = cv2.getTextSize(model_name,FONT,0.32,1)
    mx = w//2 - mw//2
    cv2.putText(disp,model_name,(mx,24),FONT,0.32,C.ACCENT,1,cv2.LINE_AA)
    mode_s = "MODO OPERACIONAL" if mode==MODE_OPERATIONAL else "MODO DIAGNOSTICO"
    mode_c = C.ACCENT2 if mode==MODE_OPERATIONAL else C.ACCENT
    (tw,_),_ = cv2.getTextSize(mode_s,FONTB,0.38,1)
    cv2.putText(disp,mode_s,(w-tw-14,24),FONTB,0.38,mode_c,1,cv2.LINE_AA)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def draw_sidebar(fh, dets, persons, comps, conf, fps, mode, sw, model_name, model_idx, model_count):
    sb = np.full((fh,sw,3),C.SB_BG,dtype=np.uint8)

    fill(sb,0,0,sw,62,C.HDR_BG)
    cv2.line(sb,(0,62),(sw,62),C.DIVIDER,1)
    cv2.circle(sb,(26,31),10,C.ACCENT2,-1)
    cv2.putText(sb,"EPI",(20,35),FONTB,0.34,C.BLACK,1,cv2.LINE_AA)
    cv2.putText(sb,"CCTV Monitor",(44,24),FONTB,0.50,C.WHITE,1,cv2.LINE_AA)
    cv2.putText(sb,"Sistema de Detecao AI",(44,42),FONT,0.32,C.NEUTRAL,1,cv2.LINE_AA)

    y = 80

    def section(title):
        nonlocal y
        cv2.putText(sb,title,(14,y),FONTB,0.35,C.DIM,1,cv2.LINE_AA)
        y += 16
        cv2.line(sb,(14,y),(sw-14,y),C.DIVIDER,1)
        y += 14

    section("ESTADO DO SISTEMA")
    up = int(time.time()-stats["t0"])
    rows = [("Detecao","ATIVA",C.LIVE),
            ("FPS",f"{fps:.1f}",C.WHITE),
            ("Uptime",f"{up//3600:02d}:{(up%3600)//60:02d}:{up%60:02d}",C.WHITE)]
    for lbl,val,vc in rows:
        cv2.putText(sb,lbl,(14,y),FONT,0.38,C.NEUTRAL,1,cv2.LINE_AA)
        if vc==C.LIVE:
            cv2.circle(sb,(sw-50,y-5),4,C.LIVE,-1)
            cv2.putText(sb,val,(sw-42,y),FONTB,0.38,C.LIVE,1,cv2.LINE_AA)
        else:
            cv2.putText(sb,val,(sw-58,y),FONTB,0.38,vc,1,cv2.LINE_AA)
        y += 20
    y += 6

    # Modelo ativo
    section("MODELO ATIVO")
    short_name = model_name[:22] + ".." if len(model_name) > 24 else model_name
    cv2.putText(sb,short_name,(14,y),FONTB,0.36,C.ACCENT2,1,cv2.LINE_AA)
    y += 16
    nav = f"S: ciclar  ({model_idx+1}/{model_count})"
    cv2.putText(sb,nav,(14,y),FONT,0.30,C.DIM,1,cv2.LINE_AA)
    y += 22

    section("MODO DE VISUALIZACAO")
    for mid,mk,mn,md in [(MODE_OPERATIONAL,"M1","Operacional","Conformidade rapida"),
                          (MODE_DIAGNOSTIC, "M2","Diagnostico", "Detalhes completos")]:
        active = mid==mode
        bg = C.ACCENT2 if active else C.CARD_BG
        tc = C.BLACK   if active else C.WHITE
        fill(sb,14,y,sw-14,y+36,bg)
        cv2.rectangle(sb,(14,y),(sw-14,y+36),C.ACCENT2 if active else C.DIVIDER,1)
        cv2.putText(sb,mk,(20,y+14),FONTB,0.38,tc if active else C.ACCENT,1,cv2.LINE_AA)
        cv2.putText(sb,mn,(44,y+14),FONTB,0.42,tc,1,cv2.LINE_AA)
        cv2.putText(sb,md,(44,y+27),FONT,0.30,C.HDR_BG if active else C.DIM,1,cv2.LINE_AA)
        y += 42
    y += 6

    section("CONTROLOS")
    cv2.putText(sb,"Threshold",(14,y),FONT,0.36,C.NEUTRAL,1,cv2.LINE_AA)
    cv2.putText(sb,f"{conf:.0%}",(sw-40,y),FONTB,0.42,C.WHITE,1,cv2.LINE_AA)
    y += 16
    bw = sw-28
    fill(sb,14,y,14+bw,y+7,C.CARD_BG)
    fill(sb,14,y,14+int(bw*conf),y+7,C.ACCENT2)
    cv2.rectangle(sb,(14,y),(14+bw,y+7),C.DIVIDER,1)
    y += 16
    for k,d in [("M","Modo"),("S","Modelo"),("+ / -","Threshold"),("E","Export JSON"),("F","Fullscreen"),("Q","Sair")]:
        kw = max(28, len(k)*10)
        fill(sb,14,y-12,14+kw,y+4,C.CARD_BG)
        cv2.rectangle(sb,(14,y-12),(14+kw,y+4),C.DIVIDER,1)
        cv2.putText(sb,k,(18,y),FONTB,0.32,C.ACCENT,1,cv2.LINE_AA)
        cv2.putText(sb,d,(14+kw+6,y),FONT,0.32,C.NEUTRAL,1,cv2.LINE_AA)
        y += 18
    y += 6

    section("DETECAO EM TEMPO REAL")
    cv2.putText(sb,f"Pessoas: {len(persons)}",(14,y),FONT,0.36,C.NEUTRAL,1,cv2.LINE_AA)
    y += 18
    if not persons:
        cv2.putText(sb,"Aguardando...",(14,y),FONT,0.36,C.DIM,1,cv2.LINE_AA)
        y += 18
    else:
        for i,(pd,comp) in enumerate(zip(persons,comps)):
            if comp["compliant"] is None:
                cc,cl,cs = C.NEUTRAL,"Sem ferramenta",""
            elif comp["compliant"]:
                cc = C.OK; cl = "Conforme"
                cs = TOOL_LABELS.get(comp["tool"],"") if comp["tool"] else ""
            else:
                cc = C.FAIL; cl = "Nao conforme"
                cs = TOOL_LABELS.get(comp["tool"], comp["tool"]) if comp["tool"] else ""
            ch = 42
            fill(sb,14,y,sw-14,y+ch,C.CARD_BG)
            cv2.rectangle(sb,(14,y),(sw-14,y+ch),C.DIVIDER,1)
            cv2.rectangle(sb,(14,y),(18,y+ch),cc,-1)
            cv2.putText(sb,f"Pessoa {i+1}",(24,y+14),FONT,0.36,C.NEUTRAL,1,cv2.LINE_AA)
            cv2.putText(sb,cl,(24,y+30),FONTB,0.42,cc,1,cv2.LINE_AA)
            if cs:
                (tw,_),_ = cv2.getTextSize(cs,FONT,0.30,1)
                cv2.putText(sb,cs,(sw-14-tw-4,y+30),FONT,0.30,C.DIM,1,cv2.LINE_AA)
            y += ch+5
            if y > fh-160: break

    if dets and y < fh-160:
        y += 4
        cv2.line(sb,(14,y),(sw-14,y),C.DIVIDER,1)
        y += 14
        cv2.putText(sb,"DETECOES",(14,y),FONTB,0.34,C.DIM,1,cv2.LINE_AA)
        y += 16
        for d in dets[:6]:
            lbl = (EPI_LABELS.get(d["class"]) or TOOL_LABELS.get(d["class"])
                   or d["class"].replace("-"," ").title())
            bw2 = sw-85
            cv2.putText(sb,lbl,(14,y),FONT,0.34,C.WHITE,1,cv2.LINE_AA)
            cv2.putText(sb,f"{d['confidence']:.0%}",(sw-38,y),FONT,0.32,C.NEUTRAL,1,cv2.LINE_AA)
            fill(sb,14,y+3,14+int(bw2*d["confidence"]),y+8,C.ACCENT)
            y += 18
            if y > fh-70: break

    cv2.line(sb,(0,fh-50),(sw,fh-50),C.DIVIDER,1)
    fill(sb,0,fh-50,sw,fh,C.HDR_BG)
    cv2.putText(sb,"Total detecoes:",(14,fh-32),FONT,0.32,C.DIM,1,cv2.LINE_AA)
    cv2.putText(sb,str(stats["total"]),(sw-50,fh-32),FONTB,0.38,C.WHITE,1,cv2.LINE_AA)
    cv2.putText(sb,"Conf/Nconf:",(14,fh-12),FONT,0.30,C.DIM,1,cv2.LINE_AA)
    cv2.putText(sb,f"{stats['conf']} / {stats['nconf']}",(sw-72,fh-12),FONTB,0.36,C.WHITE,1,cv2.LINE_AA)

    return sb

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="EPI Detector - deteção em tempo real")
    p.add_argument("--model", default=None, help="Caminho direto para um .pt específico")
    p.add_argument("--conf",  type=float, default=DEFAULT_CONF,
                   help=f"Threshold de confiança inicial (default: {DEFAULT_CONF})")
    p.add_argument("--export-json", action="store_true",
                   help="Exportar JSON automaticamente a cada frame (pasta exports/)")
    return p.parse_args()


def main():
    global stats
    args = parse_args()

    models = discover_models()
    if not models:
        print("ERRO: Nenhum ficheiro .pt encontrado.")
        return

    # Se foi passado --model, tentar colocá-lo em primeiro
    if args.model:
        p = Path(args.model)
        if not p.exists():
            print(f"ERRO: modelo nao encontrado: {args.model}")
            return
        # Inserir no início se não estiver já na lista
        if str(p) not in [m[1] for m in models]:
            models.insert(0, (p.stem, str(p)))
        else:
            idx = [m[1] for m in models].index(str(p))
            models = [models[idx]] + models[:idx] + models[idx+1:]

    model_idx = 0
    CONF = args.conf
    CURRENT_MODE = MODE_OPERATIONAL
    stats = {"total": 0, "frames": 0, "conf": 0, "nconf": 0, "t0": time.time()}

    def load_model(idx):
        name, path = models[idx]
        print(f"\nA carregar modelo [{idx+1}/{len(models)}]: {name} - {path}")
        m = YOLO(path)
        print(f"Classes: {list(m.names.values())}")
        return m, name

    model, model_name = load_model(model_idx)

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print(f"ERRO: Nao foi possivel abrir a camara {CAMERA_ID}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    WIN = "EPI Detector"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1560, 820)

    SW   = 260
    fps  = 0.0
    tp   = time.time()
    full = False

    last_dets = []
    last_persons = []
    last_comps = []

    print("\nSistema iniciado.")
    print("M=modo  S=modelo  +/-=conf  E=export JSON  F=fullscreen  Q=sair\n")

    if args.export_json:
        Path("exports").mkdir(exist_ok=True)
        print("Exportacao JSON automatica ativa - pasta: exports/\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao ler frame.")
            break

        results = model.predict(source=frame, conf=min(CONF, TOOL_CONF), verbose=False, device="cpu")
        r = results[0]

        dets = []
        for box in r.boxes:
            cls_name = r.names[int(box.cls)]
            conf_val = float(box.conf)
            thr = TOOL_CONF if cls_name in TOOL_CLASSES else CONF
            if conf_val < thr:
                continue
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            dets.append({"class":cls_name,
                         "confidence":conf_val,
                         "bbox":[x1,y1,x2,y2]})

        persons = [d for d in dets if d["class"]=="person"]

        # Segundo passe em crop por cada pessoa sem ferramenta na sua zona de associação
        persons_no_tool = [p for p in persons
                           if not any(d["class"] in TOOL_CLASSES
                                      for d in assoc(p["bbox"], dets))]
        if persons_no_tool:
            crop_tools = detect_tools_in_crops(frame, model, persons_no_tool)
            dets.extend(crop_tools)

        comps   = [compliance(p, assoc(p["bbox"],dets), dets) for p in persons]

        last_dets, last_persons, last_comps = dets, persons, comps

        stats["frames"] += 1
        stats["total"]  += len(dets)
        for c in comps:
            if c["compliant"] is True:  stats["conf"]  += 1
            elif c["compliant"] is False: stats["nconf"] += 1

        tn = time.time()
        fps = 0.9*fps + 0.1/max(tn-tp,1e-6)
        tp  = tn

        disp = frame.copy()
        draw_header(disp, fps, CURRENT_MODE, model_name)

        if CURRENT_MODE == MODE_OPERATIONAL:
            render_op(disp, dets, persons, comps)
        else:
            render_diag(disp, dets, persons, comps)

        sb = draw_sidebar(disp.shape[0], dets, persons, comps, CONF, fps,
                          CURRENT_MODE, SW, model_name, model_idx, len(models))
        sb = cv2.resize(sb, (SW, disp.shape[0]))
        cv2.imshow(WIN, np.hstack([sb, disp]))

        # Exportação automática por frame
        if args.export_json:
            payload = build_frame_json(dets, persons, comps, model_name, CONF, frame.shape)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19].replace(":", "")
            export_json(payload, f"exports/frame_{ts}.json")

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'),ord('Q')):
            break
        elif key in (ord('m'),ord('M')):
            CURRENT_MODE = 1-CURRENT_MODE
            print(f"Modo: {'Operacional' if CURRENT_MODE==0 else 'Diagnostico'}")
        elif key in (ord('s'),ord('S')):
            model_idx = (model_idx + 1) % len(models)
            model, model_name = load_model(model_idx)
        elif key in (ord('+'),ord('=')):
            CONF = min(0.90, CONF+0.05); print(f"Conf: {CONF:.0%}")
        elif key == ord('-'):
            CONF = max(0.10, CONF-0.05); print(f"Conf: {CONF:.0%}")
        elif key in (ord('e'),ord('E')):
            payload = build_frame_json(last_dets, last_persons, last_comps,
                                       model_name, CONF, frame.shape)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            export_json(payload, f"inferencia_{ts}.json")
        elif key in (ord('f'),ord('F')):
            full = not full
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSessao encerrada | Frames: {stats['frames']} | Detecoes: {stats['total']}")
    print(f"Conformes: {stats['conf']} | Nao conformes: {stats['nconf']}")


if __name__ == "__main__":
    main()

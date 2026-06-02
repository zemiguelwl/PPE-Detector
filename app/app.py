"""
app.py - EPI Detector: Launcher Principal
==========================================
"""

import copy
import sys
import json
import subprocess
import threading
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# ── Paths ──────────────────────────────────────────────────────────────────────
APP_DIR      = Path(__file__).parent.resolve()
PROJECT_ROOT = APP_DIR.parent.resolve()
sys.path.insert(0, str(APP_DIR))

from epi_detector import (
    assoc, compliance, build_frame_json, detect_tools_in_crops, render_diag,
    TOOL_CONF, TOOL_CROP_CONF, DEFAULT_CONF,
    TOOL_CLASSES, EPI_CLASSES, EPI_LABELS, TOOL_LABELS,
)
from ultralytics import YOLO

# ── Modelos ────────────────────────────────────────────────────────────────────
_MODELS_DEF = [
    (
        "Primeiro Modelo (v1)  ·  mAP@50: 0.803",
        "modelos/epi-detector-v1/primeiro_modelo.pt",
        "Arquitetura: YOLOv8s  ·  Dataset: ppe-detector-9 (1482imgs)",
    ),
    (
        "Segundo Modelo (v2)   ·  mAP@50: 0.814",
        "modelos/epi-detector-v2/segundo_modelo.pt",
        "Arquitetura: YOLOv8s  ·  Dataset: ppe-detector-10 (2 140 imgs)",
    ),
    (
        "Terceiro Modelo (v3)  ·  mAP@50: 0.798",
        "modelos/epi-detector-v3/terceiro_modelo.pt",
        "Arquitetura: YOLOv8s  ·  Dataset: ppe-detector-11 (3 421 imgs)",
    ),
]


def _avail():
    return [
        (name, str(PROJECT_ROOT / rel), info)
        for name, rel, info in _MODELS_DEF
        if (PROJECT_ROOT / rel).exists()
    ]


# ── Paleta ────────────────────────────────────────────
BG     = "#12161E"
PANEL  = "#181C26"
CARD   = "#20242E"
BORDER = "#32364A"
ACCENT = "#C89632"
A2     = "#50B4F0"
TXT    = "#FFFFFF"
DIM    = "#808090"
OK_C   = "#48C248"
FAIL_C = "#D03030"
WARN_C = "#DCB040"

_PT = {
    "bare-hand": "Mão exposta",     "cutter":  "X-ato",
    "drill":     "Furadeira",       "glasses": "Óculos de proteção",
    "glove":     "Luva",            "hammer":  "Martelo",
    "helmet":    "Capacete",        "person":  "Pessoa / Trabalhador",
    "vest":      "Colete refletor",
}

# ── Utilitários ──────────────────────────────────────────────────────

def _sec(parent, text, bg=CARD):
    """Título de secção com linha separadora abaixo."""
    tk.Label(parent, text=text, bg=bg, fg=DIM,
             font=("Segoe UI", 8, "bold")).pack(anchor="w")
    tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", pady=(2, 0))


def _btn(parent, text, cmd, bg=A2, fg="#000000", **kw):
    return tk.Button(
        parent, text=text, command=cmd,
        bg=bg, fg=fg, activebackground=bg, activeforeground=fg,
        relief="flat", padx=10, pady=6,
        font=("Segoe UI", 10, "bold"), cursor="hand2", **kw,
    )


# ══════════════════════════════════════════════════════════════════════════════
# LAUNCHER
# ══════════════════════════════════════════════════════════════════════════════

class LauncherApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("EPI Detector - Monitorização de Segurança Industrial")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._models  = _avail()
        self._proc    = None
        self._img_win = None
        self._cache: dict[str, YOLO] = {}

        self._model_var = tk.StringVar(
            value=self._models[-1][0] if self._models else "Sem modelos disponíveis"
        )
        self._conf_var = tk.DoubleVar(value=DEFAULT_CONF)
        self._json_var = tk.BooleanVar(value=False)

        self._setup_style()
        self._build()
        self.update_idletasks()
        w, h = self.winfo_width(), self.winfo_height()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")

    # ── Estilo ttk ─────────────────────────────────────────────────────────────
    def _setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        for w in (".", "TFrame", "TLabel", "TCheckbutton"):
            s.configure(w, background=BG, foreground=TXT)
        s.configure("TScale", background=BG, troughcolor=CARD, sliderlength=16)
        s.configure(
            "TCombobox",
            fieldbackground=CARD, background=CARD,
            foreground=TXT, arrowcolor=ACCENT, selectbackground=ACCENT,
        )
        s.map("TCombobox", fieldbackground=[("readonly", CARD)])
        s.configure(
            "Treeview",
            background=CARD, fieldbackground=CARD,
            foreground=TXT, rowheight=22, font=("Segoe UI", 9),
        )
        s.configure(
            "Treeview.Heading",
            background=PANEL, foreground=ACCENT,
            font=("Segoe UI", 9, "bold"), relief="flat",
        )
        s.map("Treeview",
              background=[("selected", ACCENT)],
              foreground=[("selected", "#000000")])

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build(self):
        # Header
        hdr = tk.Frame(self, bg=PANEL)
        hdr.pack(fill="x")
        tk.Frame(hdr, bg=BORDER, height=1).pack(side="bottom", fill="x")
        tk.Label(hdr, text="EPI Detector", bg=PANEL, fg=TXT,
                 font=("Segoe UI", 14, "bold")).pack(side="left", padx=16, pady=(10, 4))
        tk.Label(hdr, text="Sistema de Monitorização de Segurança Industrial",
                 bg=PANEL, fg=DIM,
                 font=("Segoe UI", 9)).pack(side="left", pady=(14, 4))

        # Body
        body = tk.Frame(self, bg=BG, padx=18, pady=14)
        body.pack(fill="both", expand=True)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="y", padx=(0, 14))
        self._build_model(left)
        self._build_config(left)

        tk.Frame(body, bg=BORDER, width=1).pack(side="left", fill="y", pady=2)

        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self._build_modes(right)
        self._build_classes(right)

        # Footer
        foot = tk.Frame(self, bg=PANEL)
        foot.pack(fill="x", side="bottom")
        tk.Frame(foot, bg=BORDER, height=1).pack(side="top", fill="x")
        tk.Label(foot, text="UC Inteligência Artificial  ·  Eng. Informática  ·  2025/2026",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(side="left", padx=12, pady=5)
        tk.Label(foot, text="YOLOv8s  ·  9 classes",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(side="right", padx=12)

    def _build_model(self, parent):
        card = tk.Frame(parent, bg=CARD, padx=12, pady=10)
        card.pack(fill="x", pady=(0, 10))
        _sec(card, "MODELO ATIVO")

        self._combo = ttk.Combobox(
            card, textvariable=self._model_var,
            values=[m[0] for m in self._models],
            state="readonly", width=42, font=("Segoe UI", 9),
        )
        self._combo.pack(fill="x", pady=(8, 0))
        self._combo.bind("<<ComboboxSelected>>", self._on_model_change)

        self._info_lbl = tk.Label(card, text="", bg=CARD, fg=DIM,
                                  font=("Segoe UI", 8), justify="left")
        self._info_lbl.pack(anchor="w", pady=(4, 0))
        self._on_model_change()

    def _on_model_change(self, *_):
        sel = self._model_var.get()
        for name, _, info in self._models:
            if name == sel:
                self._info_lbl.config(text=info)
                return

    def _build_config(self, parent):
        card = tk.Frame(parent, bg=CARD, padx=12, pady=10)
        card.pack(fill="x")
        _sec(card, "CONFIGURAÇÃO")

        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x", pady=(8, 0))
        tk.Label(row, text="Threshold de confiança",
                 bg=CARD, fg=TXT, font=("Segoe UI", 9)).pack(side="left")
        self._conf_lbl = tk.Label(row, text=f"{DEFAULT_CONF:.0%}",
                                  bg=CARD, fg=ACCENT,
                                  font=("Segoe UI", 9, "bold"), width=5)
        self._conf_lbl.pack(side="right")

        ttk.Scale(
            card, from_=0.10, to=0.90, orient="horizontal",
            variable=self._conf_var,
            command=lambda v: self._conf_lbl.config(text=f"{float(v):.0%}"),
        ).pack(fill="x", pady=(4, 6))

        tk.Checkbutton(
            card, text="Exportar JSON automático (modo vídeo)",
            variable=self._json_var,
            bg=CARD, fg=DIM, selectcolor=CARD, activebackground=CARD,
            font=("Segoe UI", 8),
        ).pack(anchor="w")

    def _build_modes(self, parent):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="x", pady=(0, 12))
        _sec(frame, "MODO DE OPERAÇÃO", bg=BG)

        # Botão Vídeo (Frame clicável)
        self._vid_frame = tk.Frame(frame, bg=A2, cursor="hand2")
        self._vid_frame.pack(fill="x", pady=(8, 6), ipady=6)
        self._vid_lbl = tk.Label(
            self._vid_frame, text="Captura em Vídeo",
            bg=A2, fg="#000000", font=("Segoe UI", 12, "bold"),
        )
        self._vid_lbl.pack()
        self._vid_sub = tk.Label(
            self._vid_frame, text="Deteção em tempo real via webcam",
            bg=A2, fg="#1a1a1a", font=("Segoe UI", 8),
        )
        self._vid_sub.pack()
        for w in (self._vid_frame, self._vid_lbl, self._vid_sub):
            w.bind("<Button-1>", lambda e: self._launch_video())

        # Botão Imagem (Frame clicável)
        img_frame = tk.Frame(frame, bg=CARD, cursor="hand2")
        img_frame.pack(fill="x", ipady=6)
        img_lbl = tk.Label(img_frame, text="Imagem Estática",
                           bg=CARD, fg=TXT, font=("Segoe UI", 12, "bold"))
        img_lbl.pack()
        img_sub = tk.Label(img_frame, text="Inferência em ficheiro de imagem",
                           bg=CARD, fg=DIM, font=("Segoe UI", 8))
        img_sub.pack()
        for w in (img_frame, img_lbl, img_sub):
            w.bind("<Button-1>", lambda e: self._launch_image())

    def _build_classes(self, parent):
        card = tk.Frame(parent, bg=CARD, padx=12, pady=10)
        card.pack(fill="x")
        _sec(card, "CLASSES DETETADAS  (9 classes)")

        grid = tk.Frame(card, bg=CARD)
        grid.pack(fill="x", pady=(6, 0))
        groups = [
            ("EPI",         ["helmet", "glasses", "vest", "glove"], OK_C),
            ("Ferramentas", ["hammer", "drill", "cutter"],           ACCENT),
            ("Indicadores", ["bare-hand", "person"],                 WARN_C),
        ]
        for col, (gname, gcls, gcol) in enumerate(groups):
            gf = tk.Frame(grid, bg=CARD)
            gf.grid(row=0, column=col, sticky="nw", padx=(0, 16))
            tk.Label(gf, text=gname, bg=CARD, fg=gcol,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w")
            for c in gcls:
                tk.Label(gf, text=f"  {_PT[c]}", bg=CARD, fg=DIM,
                         font=("Segoe UI", 8)).pack(anchor="w")

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _sel_path(self):
        sel = self._model_var.get()
        for name, path, _ in self._models:
            if name == sel:
                return path
        return None

    # ── Modo Vídeo ─────────────────────────────────────────────────────────────
    def _launch_video(self):
        if self._proc and self._proc.poll() is None:
            messagebox.showinfo(
                "Sessão activa",
                "A sessão de vídeo já está aberta.\n"
                "Feche a janela OpenCV para iniciar uma nova.",
            )
            return
        path = self._sel_path()
        if not path:
            messagebox.showerror("Modelo não encontrado",
                                 "Nenhum ficheiro .pt disponível.")
            return

        cmd = [
            sys.executable,
            str(APP_DIR / "epi_detector.py"),
            "--model", path,
            "--conf",  f"{self._conf_var.get():.2f}",
        ]
        if self._json_var.get():
            cmd.append("--export-json")

        self._proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))

        # Feedback visual - sessão activa
        for w in (self._vid_frame, self._vid_lbl, self._vid_sub):
            w.config(bg="#1E4A5A")
        self._vid_lbl.config(
            text="  Sessão activa  ·  feche o OpenCV para nova sessão",
            fg=TXT,
        )
        self._vid_sub.config(text="", fg=DIM)
        self._poll_proc()

    def _poll_proc(self):
        if self._proc and self._proc.poll() is None:
            self.after(500, self._poll_proc)
        else:
            # Restaurar botão ao estado original
            for w in (self._vid_frame, self._vid_lbl, self._vid_sub):
                w.config(bg=A2)
            self._vid_lbl.config(text=" Captura em Vídeo", fg="#000000")
            self._vid_sub.config(
                text="Deteção em tempo real via webcam", fg="#1a1a1a"
            )

    # ── Modo Imagem ────────────────────────────────────────────────────────────
    def _launch_image(self):
        if self._img_win and self._img_win.winfo_exists():
            self._img_win.lift()
            return
        path = self._sel_path()
        if not path:
            messagebox.showerror("Modelo não encontrado",
                                 "Nenhum ficheiro .pt disponível.")
            return
        self._img_win = ImageWindow(
            self,
            model_path=path,
            model_name=self._model_var.get(),
            conf=self._conf_var.get(),
            cache=self._cache,
        )


# ══════════════════════════════════════════════════════════════════════════════
# JANELA DE IMAGEM ESTÁTICA
# ══════════════════════════════════════════════════════════════════════════════

class ImageWindow(tk.Toplevel):

    _CW = 620   # canvas width
    _CH = 440   # canvas height

    def __init__(self, master, model_path, model_name, conf, cache):
        super().__init__(master)
        self.title("EPI Detector - Imagem Estática")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._model_path = model_path
        self._model_name = model_name
        self._conf       = conf
        self._cache      = cache

        self._img_path = None
        self._photo    = None  
        self._last_json = None
        self._running   = False

        self._setup_style()
        self._build()
        self.update_idletasks()
        w, h = self.winfo_width(), self.winfo_height()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")

    def _setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        for w in (".", "TFrame", "TLabel"):
            s.configure(w, background=BG, foreground=TXT)
        s.configure(
            "Treeview",
            background=CARD, fieldbackground=CARD,
            foreground=TXT, rowheight=22, font=("Segoe UI", 9),
        )
        s.configure(
            "Treeview.Heading",
            background=PANEL, foreground=ACCENT,
            font=("Segoe UI", 9, "bold"), relief="flat",
        )
        s.map("Treeview",
              background=[("selected", ACCENT)],
              foreground=[("selected", "#000000")])
        s.configure("Vertical.TScrollbar",
                    background=CARD, troughcolor=PANEL, arrowcolor=DIM)

    def _build(self):
        # Barra de info
        bar = tk.Frame(self, bg=PANEL, padx=14, pady=6)
        bar.pack(fill="x")
        tk.Frame(bar, bg=BORDER, height=1).pack(side="bottom", fill="x")
        short = self._model_name.split("·")[0].strip()
        tk.Label(bar, text=f"Modelo: {short}",
                 bg=PANEL, fg=ACCENT, font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(bar, text=f"  |  Conf: {self._conf:.0%}  |  Clique num novo modelo no launcher para atualizar",
                 bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(side="left")

        # Conteúdo
        content = tk.Frame(self, bg=BG, padx=14, pady=12)
        content.pack(fill="both", expand=True)
        self._build_image_panel(content)
        tk.Frame(content, bg=BORDER, width=1).pack(side="left", fill="y", padx=8)
        self._build_results_panel(content)

        # Barra de estado
        self._status = tk.Label(
            self, text="Selecione uma imagem para começar.",
            bg=PANEL, fg=DIM, font=("Segoe UI", 8), anchor="w", padx=10,
        )
        self._status.pack(fill="x", side="bottom")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", side="bottom")

    # ── Painel Esquerdo - Imagem ───────────────────────────────────────────────
    def _build_image_panel(self, parent):
        panel = tk.Frame(parent, bg=BG)
        panel.pack(side="left", fill="y")

        top = tk.Frame(panel, bg=BG)
        top.pack(fill="x", pady=(0, 8))
        _btn(top, "📂  Selecionar Imagem", self._select_image,
             bg=ACCENT, fg="#000000").pack(side="left")
        self._file_lbl = tk.Label(top, text="Nenhuma imagem selecionada",
                                  bg=BG, fg=DIM, font=("Segoe UI", 8))
        self._file_lbl.pack(side="left", padx=8)

        self._canvas = tk.Canvas(
            panel, width=self._CW, height=self._CH,
            bg=CARD, highlightthickness=1, highlightbackground=BORDER,
        )
        self._canvas.pack()
        self._canvas.create_text(
            self._CW // 2, self._CH // 2,
            text="Nenhuma imagem carregada",
            fill=DIM, font=("Segoe UI", 12),
        )

        self._img_info = tk.Label(panel, text="", bg=BG, fg=DIM,
                                  font=("Segoe UI", 8))
        self._img_info.pack(anchor="w", pady=(4, 0))

    # ── Painel Direito - Resultados ────────────────────────────────────────────
    def _build_results_panel(self, parent):
        panel = tk.Frame(parent, bg=BG, width=370)
        panel.pack(side="left", fill="both", expand=True)
        panel.pack_propagate(False)

        self._run_btn = _btn(panel, " Executar Inferência",
                             self._run_inference, bg=OK_C, fg="#000000")
        self._run_btn.pack(fill="x", pady=(0, 10))

        # Deteções
        det_card = tk.Frame(panel, bg=CARD, padx=10, pady=8)
        det_card.pack(fill="x", pady=(0, 8))
        _sec(det_card, "DETEÇÕES  (classe / confiança / bbox)")

        tree_frame = tk.Frame(det_card, bg=CARD)
        tree_frame.pack(fill="x", pady=(6, 0))

        cols = ("Classe", "Confiança", "BBox (x1,y1,x2,y2)")
        self._tree = ttk.Treeview(tree_frame, columns=cols, show="headings",
                                  height=8, selectmode="browse")
        for col, w in zip(cols, (110, 80, 170)):
            self._tree.heading(col, text=col)
            self._tree.column(col, width=w,
                              anchor="w" if col == "Classe" else "center")
        self._tree.pack(side="left", fill="x", expand=True)

        sb = ttk.Scrollbar(tree_frame, orient="vertical",
                           command=self._tree.yview,
                           style="Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self._tree.configure(yscrollcommand=sb.set)

        # Compliance
        comp_card = tk.Frame(panel, bg=CARD, padx=10, pady=8)
        comp_card.pack(fill="both", expand=True, pady=(0, 8))
        _sec(comp_card, "COMPLIANCE POR PESSOA")
        self._comp_frame = tk.Frame(comp_card, bg=CARD)
        self._comp_frame.pack(fill="both", expand=True, pady=(6, 0))
        tk.Label(self._comp_frame, text="-", bg=CARD, fg=DIM,
                 font=("Segoe UI", 9)).pack(anchor="w")

        # Exportar
        self._exp_btn = _btn(panel, "Exportar JSON", self._export_json,
                             bg=CARD, fg=TXT)
        self._exp_btn.pack(fill="x")
        self._exp_btn.config(state="disabled")

    # ── Selecionar Imagem ──────────────────────────────────────────────────────
    def _select_image(self):
        path = filedialog.askopenfilename(
            title="Selecionar imagem",
            filetypes=[
                ("Imagens", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff"),
                ("Todos os ficheiros", "*.*"),
            ],
        )
        if not path:
            return
        self._img_path = path
        fname = Path(path).name
        self._file_lbl.config(
            text=(fname[:42] + "...") if len(fname) > 42 else fname
        )
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Erro", f"Não foi possível abrir:\n{path}")
            return
        h, w = img.shape[:2]
        self._img_info.config(text=f"{w} × {h} px  ·  {Path(path).suffix.upper()}")
        self._display(img)
        self._status.config(
            text=f"Imagem carregada: {fname}  ·  clique em 'Executar Inferência'"
        )
        # Limpar resultados anteriores
        for item in self._tree.get_children():
            self._tree.delete(item)
        for w2 in self._comp_frame.winfo_children():
            w2.destroy()
        tk.Label(self._comp_frame, text="-", bg=CARD, fg=DIM,
                 font=("Segoe UI", 9)).pack(anchor="w")
        self._last_json = None
        self._exp_btn.config(state="disabled")

    def _display(self, frame_bgr):
        """Escala um frame numpy BGR e exibe-o no canvas."""
        h, w = frame_bgr.shape[:2]
        scale = min(self._CW / w, self._CH / h)
        nw, nh = int(w * scale), int(h * scale)
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (nw, nh)), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas.delete("all")
        x0 = (self._CW - nw) // 2
        y0 = (self._CH - nh) // 2
        self._canvas.create_image(x0, y0, anchor="nw", image=self._photo)

    # ── Inferência ─────────────────────────────────────────────────────────────
    def _run_inference(self):
        if self._running:
            return
        if not self._img_path:
            messagebox.showwarning("Sem imagem", "Selecione uma imagem primeiro.")
            return
        self._running = True
        self._run_btn.config(state="disabled", text="A processar...")
        self._status.config(text="A executar inferência...")
        threading.Thread(target=self._infer_thread, daemon=True).start()

    def _infer_thread(self):
        try:
            # Carregar modelo com cache
            if self._model_path not in self._cache:
                self._cache[self._model_path] = YOLO(self._model_path)
            model = self._cache[self._model_path]

            frame = cv2.imread(self._img_path)
            if frame is None:
                raise ValueError("Não foi possível ler a imagem.")

            # thresholds duplos (igual ao epi_detector.py)
            results = model.predict(
                source=frame,
                conf=min(self._conf, TOOL_CONF),
                verbose=False, device="cpu",
            )
            r = results[0]
            dets = []
            for box in r.boxes:
                cls_name = r.names[int(box.cls)]
                conf_val = float(box.conf)
                thr = TOOL_CONF if cls_name in TOOL_CLASSES else self._conf
                if conf_val < thr:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                dets.append({
                    "class": cls_name,
                    "confidence": conf_val,
                    "bbox": [x1, y1, x2, y2],
                })

            persons = [d for d in dets if d["class"] == "person"]

            # Segundo passe em crop por cada pessoa sem ferramenta associada
            persons_no_tool = [
                p for p in persons
                if not any(d["class"] in TOOL_CLASSES for d in assoc(p["bbox"], dets))
            ]
            if persons_no_tool:
                dets.extend(detect_tools_in_crops(frame, model, persons_no_tool))

            comps = [compliance(p, assoc(p["bbox"], dets), dets) for p in persons]

            payload = build_frame_json(
                dets, persons, comps,
                Path(self._model_path).stem,
                self._conf, frame.shape,
            )

            # Escalar frame para resolução do canvas antes de anotar,
            # para que bounding boxes tenham espessura visível em imagens de alta resolução.
            h, w = frame.shape[:2]
            disp_scale = min(self._CW / w, self._CH / h)
            if disp_scale < 0.99:
                dw, dh = int(w * disp_scale), int(h * disp_scale)
                annotated = cv2.resize(frame, (dw, dh))
                disp_dets    = copy.deepcopy(dets)
                disp_persons = copy.deepcopy(persons)
                for d in disp_dets + disp_persons:
                    d["bbox"] = [v * disp_scale for v in d["bbox"]]
                render_diag(annotated, disp_dets, disp_persons, comps)
            else:
                annotated = frame.copy()
                render_diag(annotated, dets, persons, comps)

            self.after(0, self._update_ui, annotated, dets, persons, comps, payload)

        except Exception as exc:
            self.after(0, self._on_error, str(exc))

    def _update_ui(self, annotated, dets, persons, comps, payload):
        if not self.winfo_exists():
            return
        self._display(annotated)
        self._populate_table(dets)
        self._populate_compliance(persons, comps)
        self._last_json = payload
        self._exp_btn.config(state="normal")
        nd = len(dets)
        nc = sum(1 for c in comps if c["compliant"] is True)
        nn = sum(1 for c in comps if c["compliant"] is False)
        self._status.config(
            text=f"{nd} deteção(ões)  ·  {len(persons)} pessoa(s)  ·  "
                 f"{nc} conforme(s)  ·  {nn} não conforme(s)"
        )
        self._run_btn.config(state="normal", text="  Executar Inferência")
        self._running = False

    def _on_error(self, msg):
        if not self.winfo_exists():
            return
        self._status.config(text=f"Erro: {msg}")
        self._run_btn.config(state="normal", text="  Executar Inferência")
        self._running = False
        messagebox.showerror("Erro na inferência", msg)

    # ── Preencher tabela de deteções ───────────────────────────────────────────
    def _populate_table(self, dets):
        for item in self._tree.get_children():
            self._tree.delete(item)
        for d in sorted(dets, key=lambda x: x["confidence"], reverse=True):
            b = d["bbox"]
            bbox_str = f"({b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f})"
            tag = (
                "tool"  if d["class"] in TOOL_CLASSES else
                "epi"   if d["class"] in EPI_CLASSES  else
                "other"
            )
            self._tree.insert(
                "", "end",
                values=(_PT.get(d["class"], d["class"]),
                        f"{d['confidence']:.1%}", bbox_str),
                tags=(tag,),
            )
        self._tree.tag_configure("tool",  foreground=ACCENT)
        self._tree.tag_configure("epi",   foreground=OK_C)
        self._tree.tag_configure("other", foreground=WARN_C)

    # ── Preencher compliance ───────────────────────────────────────────────────
    def _populate_compliance(self, persons, comps):
        for w in self._comp_frame.winfo_children():
            w.destroy()
        if not persons:
            tk.Label(self._comp_frame, text="Nenhuma pessoa detetada.",
                     bg=CARD, fg=DIM, font=("Segoe UI", 9)).pack(anchor="w")
            return
        for i, (pd, comp) in enumerate(zip(persons, comps)):
            pf = tk.Frame(self._comp_frame, bg=PANEL, padx=8, pady=5)
            pf.pack(fill="x", pady=(0, 4))

            if comp["compliant"] is None:
                col, label = DIM, "Sem ferramenta ativa"
            elif comp["compliant"]:
                col, label = OK_C, "CONFORME"
            else:
                col, label = FAIL_C, "NÃO CONFORME"

            hrow = tk.Frame(pf, bg=PANEL)
            hrow.pack(fill="x")
            tk.Label(hrow, text=f"Pessoa {i + 1}",
                     bg=PANEL, fg=DIM, font=("Segoe UI", 8)).pack(side="left")
            tk.Label(hrow, text=label, bg=PANEL, fg=col,
                     font=("Segoe UI", 9, "bold")).pack(side="right")

            if comp["tool"]:
                tk.Label(pf,
                         text=f"Ferramenta: {TOOL_LABELS.get(comp['tool'], comp['tool'])}",
                         bg=PANEL, fg=ACCENT, font=("Segoe UI", 8)).pack(anchor="w")

            if comp["status"]:
                erow = tk.Frame(pf, bg=PANEL)
                erow.pack(anchor="w", pady=(2, 0))
                for epi, info in comp["status"].items():
                    c2  = OK_C if info["worn"] else FAIL_C
                    sym = "✓" if info["worn"] else "✗"
                    lbl = EPI_LABELS.get(epi, epi)
                    reason = f" ({info['reason']})" if not info["worn"] else ""
                    tk.Label(erow, text=f"{sym} {lbl}{reason}  ",
                             bg=PANEL, fg=c2, font=("Segoe UI", 8)).pack(side="left")

    # ── Exportar JSON ──────────────────────────────────────────────────────────
    def _export_json(self):
        if not self._last_json:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            initialfile=f"inferencia_{ts}.json",
            filetypes=[("JSON", "*.json"), ("Todos os ficheiros", "*.*")],
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._last_json, f, indent=2, ensure_ascii=False)
        self._status.config(text=f"JSON exportado: {Path(path).name}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = LauncherApp()
    app.mainloop()

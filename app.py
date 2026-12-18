"""Application de bureau Vision Présence — Contrôle d'assiduité niveau ingénieur."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import tempfile
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from core import FaceError, FaceNet, Profiles, UNKNOWN, evaluate, write_csv
from storage import DEFAULT_EXPORTS_DIR, LocalStore, export_npy_library, load_npy_library
from ui_charts import ConfusionMatrixView, PipelineDiagramCanvas, ROCCanvas
from ui_theme import THEMES, apply_ttk_theme

PREVIEW_EMPTY = (
    "Flux webcam en attente\n\n"
    "1. Importez Photos_Projet (ou chargez la bibliothèque SQLite/.npy)\n"
    "2. Cliquez sur « Démarrer la webcam » pour lancer la reconnaissance temps réel"
)

TRIAL_TYPES = (
    "Passage réel",
    "Usurpation : Photo imprimée",
    "Usurpation : Écran téléphone",
)


class Attendance:
    """Gestion d'une séance d'appel avec horodatage et télémétrie."""

    def __init__(self, ids, course_name="Séance"):
        self.ids = list(ids)
        self.course_name = course_name
        self.start = datetime.now()
        self.session_id = self.start.strftime("%Y%m%d_%H%M%S")
        self.present = {}  # person -> (dt, source, distance, latency_s)

    def mark(self, person, source, distance=None, latency_s=None):
        if person in self.ids and person not in self.present:
            self.present[person] = (datetime.now(), source, distance, latency_s)
            return True
        return False

    def rows(self):
        for person in self.ids:
            entry = self.present.get(person)
            if entry:
                dt, source, dist, lat = entry
                yield (
                    dt.date().isoformat(),
                    dt.strftime("%H:%M:%S"),
                    person,
                    "Présent",
                    source,
                    f"{dist:.3f}" if dist is not None else "—",
                    f"{lat:.2f} s" if lat is not None else "—",
                )
            else:
                yield (self.start.date().isoformat(), "", person, "Absent", "", "—", "—")

    def db_rows(self):
        out = []
        for person in self.ids:
            entry = self.present.get(person)
            if entry:
                dt, source, dist, lat = entry
                out.append(
                    {
                        "person": person,
                        "status": "Présent",
                        "time": dt.strftime("%H:%M:%S"),
                        "source": source,
                        "distance": dist,
                        "latency": lat,
                    }
                )
            else:
                out.append(
                    {
                        "person": person,
                        "status": "Absent",
                        "time": "",
                        "source": "",
                        "distance": None,
                        "latency": None,
                    }
                )
        return out


class App:
    def __init__(self, root):
        self.root = root
        self.store = LocalStore()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.encoder = None
        self.profiles = None
        self.attendance = None
        self.metrics = None
        self.last_eval_dir = None

        self.camera = None
        self.cv2 = None
        self.camera_timer = None
        self.job = None
        self.frames = []
        self.next_frame = 0.0
        self.last_tick_ts = 0.0
        self.fps_smooth = 0.0
        self.tk_frame_image = None
        self.camera_threshold = 0.50

        # Télémétrie overlay webcam
        self.overlay_bbox = None
        self.overlay_landmarks = []
        self.overlay_text = ""
        self.overlay_color = "#2563EB"
        self.overlay_until = 0.0
        self.last_track_ts = 0.0
        self.trial_armed = False

        # Variables UI
        self.theme_name = tk.StringVar(value="Azure Studio")
        self.palette = THEMES["Azure Studio"]
        self.active_tab = "live"
        self.threshold = tk.DoubleVar(value=0.50)
        self.course_var = tk.StringVar(value="Séance ENSA — Contrôle d'assiduité")
        self.search_var = tk.StringVar(value="")
        self.mirror_var = tk.BooleanVar(value=True)
        self.auto_csv_var = tk.BooleanVar(value=True)
        self.trial_type_var = tk.StringVar(value=TRIAL_TYPES[0])
        self.trial_expected_var = tk.StringVar(value="")

        self.status = tk.StringVar(value="Prêt. Importez Photos_Projet ou utilisez la bibliothèque locale.")
        self.mode = tk.StringVar(value="Aucun profil chargé")
        self.present_count = tk.StringVar(value="0")
        self.absent_count = tk.StringVar(value="0")
        self.rate_text = tk.StringVar(value="0 %")
        self.telemetry_latency = tk.StringVar(value="—")
        self.telemetry_distance = tk.StringVar(value="—")
        self.telemetry_liveness = tk.StringVar(value="—")
        self.telemetry_fps = tk.StringVar(value="—")
        self.liveness_pct = tk.DoubleVar(value=0.0)
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_text = tk.StringVar(value="")
        self.feed_lines = []

        self.consent_map = {}
        self.nav_buttons = {}
        self.tab_frames = {}
        self.eval_kpi_labels = {}

        root.title("Vision Présence • Studio Ingénieur — Contrôle d'Assiduité")
        root.geometry("1340x860")
        root.minsize(1100, 740)
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.search_var.trace_add("write", lambda *_: self.refresh_roster_table())
        self.build_shell()
        self.root.after(80, self.autoload_from_store)

    def ensure_encoder(self):
        if self.encoder is None:
            self.encoder = FaceNet()
        if self.profiles is not None and self.profiles.encoder is None:
            self.profiles.encoder = self.encoder
        return self.encoder

    def palette_set(self, name):
        self.palette = THEMES.get(name, THEMES["Azure Studio"])
        self.build_shell()
        self.refresh()
        if self.metrics:
            self.render_metrics_views()
        self.refresh_trials_view()
        self.refresh_profiles_audit()

    def build_shell(self):
        p = self.palette
        apply_ttk_theme(p)
        self.root.configure(bg=p["bg"])
        for child in self.root.winfo_children():
            child.destroy()

        # En-tête studio lumineux
        header = tk.Frame(self.root, bg=p["header_bg"], padx=22, pady=12, highlightthickness=1, highlightbackground=p["line"])
        header.pack(fill="x")

        brand = tk.Frame(header, bg=p["header_bg"])
        brand.pack(side="left")
        badge = tk.Label(
            brand,
            text="ENSA FÈS • VISION PRÉSENCE v2.0",
            bg=p["primary_soft"],
            fg=p["primary_ink"],
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        )
        badge.pack(anchor="w")
        tk.Label(
            brand,
            text="Contrôle d'Assiduité Biométrique",
            bg=p["header_bg"],
            fg=p["header_fg"],
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w", pady=(3, 0))

        # Barre droite : thème, statut modèle, cours
        header_right = tk.Frame(header, bg=p["header_bg"])
        header_right.pack(side="right")

        theme_box = tk.Frame(header_right, bg=p["header_bg"])
        theme_box.pack(side="right", padx=(12, 0))
        tk.Label(theme_box, text="Thème", bg=p["header_bg"], fg=p["muted"], font=("Segoe UI", 8, "bold")).pack(anchor="w")
        theme_combo = ttk.Combobox(
            theme_box,
            textvariable=self.theme_name,
            values=list(THEMES.keys()),
            state="readonly",
            width=16,
        )
        theme_combo.pack()
        theme_combo.bind("<<ComboboxSelected>>", lambda _e: self.palette_set(self.theme_name.get()))

        mode_pill = tk.Label(
            header_right,
            textvariable=self.mode,
            bg=p["primary_soft"],
            fg=p["primary_ink"],
            padx=12,
            pady=7,
            font=("Segoe UI", 9, "bold"),
        )
        mode_pill.pack(side="right", padx=(10, 0))

        # Barre de navigation par onglets + actions globales
        nav_bar = tk.Frame(self.root, bg=p["bg"], padx=22, pady=10)
        nav_bar.pack(fill="x")

        tabs_box = tk.Frame(nav_bar, bg=p["nav_bg"], padx=4, pady=4, highlightthickness=1, highlightbackground=p["line"])
        tabs_box.pack(side="left")
        self.nav_buttons = {}
        for key, label in (
            ("live", "Contrôle en Direct"),
            ("eval", "Évaluation & ROC"),
            ("protocol", "Protocole 10 Essais & Anti-Usurpation"),
            ("profiles", "Profils, SQLite/.npy & Éthique"),
        ):
            btn = tk.Button(
                tabs_box,
                text=label,
                command=lambda k=key: self.switch_tab(k),
                bd=0,
                relief="flat",
                padx=14,
                pady=7,
                cursor="hand2",
                font=("Segoe UI", 9, "bold"),
            )
            btn.pack(side="left", padx=2)
            self.nav_buttons[key] = btn

        actions = tk.Frame(nav_bar, bg=p["bg"])
        actions.pack(side="right")
        self.import_button = ttk.Button(actions, text="Importer Photos_Projet", command=self.load_real, style="Accent.TButton")
        self.evaluate_button = ttk.Button(actions, text="Évaluer Test", command=self.run_evaluation)
        self.export_button = ttk.Button(actions, text="Exporter CSV", command=self.export)
        self.reset_button = ttk.Button(actions, text="Nouvelle séance", command=self.reset)
        for btn in (self.import_button, self.evaluate_button, self.export_button, self.reset_button):
            btn.pack(side="left", padx=(6, 0))

        # Barre d'état et progression en bas
        footer = tk.Frame(self.root, bg=p["surface"], padx=18, pady=9, highlightthickness=1, highlightbackground=p["line"])
        footer.pack(fill="x", side="bottom", padx=22, pady=(8, 12))
        tk.Label(
            footer,
            text="STATUT",
            bg=p["primary_soft"],
            fg=p["primary_ink"],
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        ).pack(side="left", padx=(0, 12))
        status_lbl = tk.Label(
            footer,
            textvariable=self.status,
            bg=p["surface"],
            fg=p["ink"],
            anchor="w",
            justify="left",
            font=("Segoe UI", 9),
        )
        status_lbl.pack(side="left", fill="x", expand=True)
        self.progress_bar = ttk.Progressbar(footer, variable=self.progress_var, maximum=100, length=180)
        self.progress_bar.pack(side="right", padx=(10, 0))
        tk.Label(footer, textvariable=self.progress_text, bg=p["surface"], fg=p["muted"], font=("Segoe UI", 8)).pack(
            side="right", padx=(8, 0)
        )

        # Conteneur central des onglets
        self.workspace = tk.Frame(self.root, bg=p["bg"])
        self.workspace.pack(fill="both", expand=True, padx=22)

        self.tab_frames = {
            "live": tk.Frame(self.workspace, bg=p["bg"]),
            "eval": tk.Frame(self.workspace, bg=p["bg"]),
            "protocol": tk.Frame(self.workspace, bg=p["bg"]),
            "profiles": tk.Frame(self.workspace, bg=p["bg"]),
        }
        self._build_live_tab(self.tab_frames["live"])
        self._build_eval_tab(self.tab_frames["eval"])
        self._build_protocol_tab(self.tab_frames["protocol"])
        self._build_profiles_tab(self.tab_frames["profiles"])

        self.switch_tab(self.active_tab)

    def switch_tab(self, key):
        self.active_tab = key
        p = self.palette
        for k, frame in self.tab_frames.items():
            if k == key:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()
        for k, btn in self.nav_buttons.items():
            if k == key:
                btn.configure(bg=p["nav_active_bg"], fg=p["nav_active_fg"])
            else:
                btn.configure(bg=p["nav_bg"], fg=p["muted"])

    # ------------------------------------------------------------------
    # ONGLET 1 : CONTRÔLE EN DIRECT
    # ------------------------------------------------------------------
    def _build_live_tab(self, parent):
        p = self.palette
        parent.columnconfigure(0, weight=12, uniform="live")
        parent.columnconfigure(1, weight=10, uniform="live")
        parent.rowconfigure(0, weight=1)

        # Panneau gauche : Caméra + overlay + télémétrie
        cam_card = tk.Frame(parent, bg=p["surface"], padx=16, pady=14, highlightthickness=1, highlightbackground=p["line"])
        cam_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        cam_head = tk.Frame(cam_card, bg=p["surface"])
        cam_head.pack(fill="x", pady=(0, 10))
        tk.Label(cam_head, text="Caméra & Détection Temps Réel", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 13, "bold")).pack(side="left")
        self.camera_indicator = tk.Label(cam_head, padx=10, pady=4, font=("Segoe UI", 8, "bold"))
        self.camera_indicator.pack(side="right")

        self.preview_canvas = tk.Canvas(
            cam_card,
            bg=p["stage_bg"],
            highlightthickness=1,
            highlightbackground=p["line"],
        )
        self.preview_canvas.pack(fill="both", expand=True)
        self.preview_canvas.bind("<Configure>", lambda _e: self._draw_idle_stage() if self.camera is None else None)
        self._draw_idle_stage()

        # Télémétrie temps réel sous la caméra
        telem = tk.Frame(cam_card, bg=p["surface_alt"], padx=10, pady=8, highlightthickness=1, highlightbackground=p["line"])
        telem.pack(fill="x", pady=(10, 8))
        for title, var, col in (
            ("LATENCE (< 2,0 s)", self.telemetry_latency, 0),
            ("DISTANCE COSINUS", self.telemetry_distance, 1),
            ("VIVACITÉ", self.telemetry_liveness, 2),
            ("CADENCE", self.telemetry_fps, 3),
        ):
            telem.columnconfigure(col, weight=1)
            cell = tk.Frame(telem, bg=p["surface_alt"])
            cell.grid(row=0, column=col, sticky="ew", padx=4)
            tk.Label(cell, text=title, bg=p["surface_alt"], fg=p["muted"], font=("Segoe UI", 7, "bold")).pack(anchor="w")
            tk.Label(cell, textvariable=var, bg=p["surface_alt"], fg=p["ink"], font=("Segoe UI", 10, "bold")).pack(anchor="w")

        # Contrôles caméra + seuil
        ctrl = tk.Frame(cam_card, bg=p["surface"])
        ctrl.pack(fill="x", pady=(2, 0))
        self.camera_button = ttk.Button(ctrl, text="Démarrer la webcam", command=self.toggle_camera, style="Accent.TButton")
        self.camera_button.pack(side="left")

        ttk.Checkbutton(ctrl, text="Miroir", variable=self.mirror_var).pack(side="left", padx=(12, 6))
        ttk.Checkbutton(ctrl, text="Auto-CSV", variable=self.auto_csv_var).pack(side="left", padx=(4, 12))

        thresh_box = tk.Frame(ctrl, bg=p["surface"])
        thresh_box.pack(side="right")
        tk.Label(thresh_box, text="Seuil cosinus :", bg=p["surface"], fg=p["muted"], font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        self.threshold_input = ttk.Spinbox(
            thresh_box,
            from_=0.30,
            to=0.80,
            increment=0.01,
            format="%.2f",
            textvariable=self.threshold,
            width=6,
        )
        self.threshold_input.pack(side="left")

        # Panneau droit : Liste d'appel + KPI + Journal
        roster_card = tk.Frame(parent, bg=p["surface"], padx=16, pady=14, highlightthickness=1, highlightbackground=p["line"])
        roster_card.grid(row=0, column=1, sticky="nsew")

        course_bar = tk.Frame(roster_card, bg=p["surface"])
        course_bar.pack(fill="x", pady=(0, 10))
        tk.Label(course_bar, text="Liste d'appel", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Entry(course_bar, textvariable=self.course_var, width=28).pack(side="right")

        # 3 Cartes KPI lumineuses
        kpi_row = tk.Frame(roster_card, bg=p["surface"])
        kpi_row.pack(fill="x", pady=(0, 10))
        for caption, var, fg, bg in (
            ("Présents", self.present_count, p["success_ink"], p["success_soft"]),
            ("Absents", self.absent_count, p["warning_ink"], p["warning_soft"]),
            ("Taux présence", self.rate_text, p["primary_ink"], p["primary_soft"]),
        ):
            box = tk.Frame(kpi_row, bg=bg, padx=10, pady=8)
            box.pack(side="left", fill="x", expand=True, padx=(0, 6))
            tk.Label(box, textvariable=var, bg=bg, fg=fg, font=("Segoe UI", 16, "bold")).pack(anchor="w")
            tk.Label(box, text=caption, bg=bg, fg=fg, font=("Segoe UI", 8, "bold")).pack(anchor="w")

        # Barre de recherche
        search_row = tk.Frame(roster_card, bg=p["surface"])
        search_row.pack(fill="x", pady=(0, 8))
        tk.Label(search_row, text="Filtrer :", bg=p["surface"], fg=p["muted"], font=("Segoe UI", 9)).pack(side="left", padx=(0, 6))
        ttk.Entry(search_row, textvariable=self.search_var).pack(side="left", fill="x", expand=True)

        # Table des présences
        self.table = ttk.Treeview(
            roster_card,
            columns=("id", "state", "time", "source", "dist", "lat"),
            show="headings",
            selectmode="browse",
            height=9,
        )
        for key, label, width in (
            ("id", "Étudiant", 120),
            ("state", "Statut", 68),
            ("time", "Heure", 72),
            ("source", "Validation", 76),
            ("dist", "Distance", 66),
            ("lat", "Temps", 62),
        ):
            anchor = "w" if key == "id" else "center"
            self.table.heading(key, text=label, anchor=anchor)
            self.table.column(key, width=width, anchor=anchor, minwidth=52, stretch=(key == "id"))
        self.table.tag_configure("present", background=p["row_present_bg"], foreground=p["row_present_fg"])
        self.table.tag_configure("absent", background=p["row_absent_bg"], foreground=p["row_absent_fg"])
        self.table.pack(fill="both", expand=True, pady=(0, 8))
        self.table.bind("<Double-1>", lambda _e: self.manual_mark())

        manual_row = tk.Frame(roster_card, bg=p["surface"])
        manual_row.pack(fill="x", pady=(0, 8))
        self.manual_button = ttk.Button(
            manual_row,
            text="Confirmation manuelle (secours enseignant)",
            command=self.manual_mark,
            style="Success.TButton",
        )
        self.manual_button.pack(side="left")

        # Mini journal temps réel
        tk.Label(roster_card, text="Derniers événements biométriques", bg=p["surface"], fg=p["muted"], font=("Segoe UI", 8, "bold")).pack(anchor="w")
        self.feed_box = tk.Text(
            roster_card,
            height=4,
            bg=p["surface_alt"],
            fg=p["ink"],
            relief="flat",
            font=("Consolas", 8),
            highlightthickness=1,
            highlightbackground=p["line"],
            state="disabled",
        )
        self.feed_box.pack(fill="x", pady=(3, 0))

    def _draw_idle_stage(self):
        if not hasattr(self, "preview_canvas"):
            return
        c = self.preview_canvas
        p = self.palette
        c.delete("all")
        w = max(320, c.winfo_width() or 540)
        h = max(240, c.winfo_height() or 380)
        cx, cy = w / 2, h / 2
        # Viseur élégant lumineux
        c.create_rectangle(cx - 170, cy - 110, cx + 170, cy + 110, fill=p["surface"], outline=p["line"], width=1.5)
        c.create_oval(cx - 24, cy - 78, cx + 24, cy - 30, outline=p["primary"], width=2)
        c.create_text(
            cx,
            cy + 28,
            text=PREVIEW_EMPTY,
            fill=p["stage_fg"],
            font=("Segoe UI", 10),
            justify="center",
        )

    def _render_video_frame(self, pil_image):
        c = self.preview_canvas
        p = self.palette
        cw = max(120, c.winfo_width() or 540)
        ch = max(120, c.winfo_height() or 380)
        iw, ih = pil_image.size
        scale = min((cw - 12) / iw, (ch - 12) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = pil_image.resize((nw, nh), Image.Resampling.BILINEAR)
        self.tk_frame_image = ImageTk.PhotoImage(resized, master=self.root)

        ox = (cw - nw) / 2
        oy = (ch - nh) / 2
        c.delete("all")
        c.create_image(ox, oy, anchor="nw", image=self.tk_frame_image)

        if self.overlay_bbox and monotonic() <= self.overlay_until:
            bx1, by1, bx2, by2 = self.overlay_bbox
            x1, y1 = ox + bx1 * nw, oy + by1 * nh
            x2, y2 = ox + bx2 * nw, oy + by2 * nh
            color = self.overlay_color
            c.create_rectangle(x1, y1, x2, y2, outline=color, width=2.5)
            # Coins stylisés
            corner = max(10, min(22, int((x2 - x1) * 0.18)))
            for sx, sy, dx, dy in (
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ):
                c.create_line(sx, sy, sx + dx * corner, sy, fill=color, width=4)
                c.create_line(sx, sy, sx, sy + dy * corner, fill=color, width=4)
            for lx, ly in self.overlay_landmarks:
                px, py = ox + lx * nw, oy + ly * nh
                c.create_oval(px - 3, py - 3, px + 3, py + 3, fill=p["accent"], outline="#FFFFFF", width=1)
            if self.overlay_text:
                ty = max(18, y1 - 14)
                c.create_rectangle(x1, ty - 11, min(ox + nw, x1 + max(150, len(self.overlay_text) * 7.2)), ty + 11, fill=color, outline="")
                c.create_text(x1 + 6, ty, anchor="w", text=self.overlay_text, fill="#FFFFFF", font=("Segoe UI", 9, "bold"))

    # ------------------------------------------------------------------
    # ONGLET 2 : ÉVALUATION & ROC
    # ------------------------------------------------------------------
    def _build_eval_tab(self, parent):
        p = self.palette
        top = tk.Frame(parent, bg=p["surface"], padx=16, pady=12, highlightthickness=1, highlightbackground=p["line"])
        top.pack(fill="x", pady=(0, 12))

        tk.Label(top, text="Laboratoire d'Évaluation & Métriques Ingénieur", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 13, "bold")).pack(side="left")
        btn_box = tk.Frame(top, bg=p["surface"])
        btn_box.pack(side="right")
        self.apply_opt_btn = ttk.Button(btn_box, text="Appliquer le seuil optimal", command=self.apply_optimal_threshold, state="disabled")
        self.apply_opt_btn.pack(side="right", padx=(8, 0))
        self.eval_tab_btn = ttk.Button(btn_box, text="Lancer l'évaluation sur dossier Test", command=self.run_evaluation, style="Accent.TButton")
        self.eval_tab_btn.pack(side="right")

        # 4 KPI cibles du cahier des charges
        kpi_row = tk.Frame(parent, bg=p["bg"])
        kpi_row.pack(fill="x", pady=(0, 12))
        self.eval_kpi_labels = {}
        for idx, (key, title, target_txt) in enumerate(
            (
                ("exactitude", "Précision (Accuracy)", "Objectif >= 90 %"),
                ("far", "FAR (Fausse acceptation)", "Objectif < 5 %"),
                ("frr", "FRR (Faux rejet)", "Objectif < 5 %"),
                ("temps", "Temps moyen / image", "Objectif < 2,0 s"),
            )
        ):
            kpi_row.columnconfigure(idx, weight=1, uniform="ekpi")
            card = tk.Frame(kpi_row, bg=p["surface"], padx=14, pady=10, highlightthickness=1, highlightbackground=p["line"])
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            tk.Label(card, text=title, bg=p["surface"], fg=p["muted"], font=("Segoe UI", 8, "bold")).pack(anchor="w")
            val_lbl = tk.Label(card, text="—", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 18, "bold"))
            val_lbl.pack(anchor="w", pady=(2, 2))
            badge_lbl = tk.Label(card, text=target_txt, bg=p["surface_alt"], fg=p["muted"], font=("Segoe UI", 8, "bold"), padx=6, pady=2)
            badge_lbl.pack(anchor="w")
            self.eval_kpi_labels[key] = (val_lbl, badge_lbl, target_txt)

        # Zone principale : ROC à gauche + Matrice de confusion à droite
        body = tk.Frame(parent, bg=p["bg"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1, uniform="evalb")
        body.columnconfigure(1, weight=1, uniform="evalb")
        body.rowconfigure(0, weight=1)

        self.roc_canvas = ROCCanvas(body, p)
        self.roc_canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        cm_card = tk.Frame(body, bg=p["surface"], padx=14, pady=12, highlightthickness=1, highlightbackground=p["line"])
        cm_card.grid(row=0, column=1, sticky="nsew")
        tk.Label(cm_card, text="Matrice de confusion & Détails par profil", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))
        self.cm_view = ConfusionMatrixView(cm_card, p)
        self.cm_view.pack(fill="both", expand=True)
        self.eval_summary_lbl = tk.Label(cm_card, text="", bg=p["surface"], fg=p["muted"], font=("Segoe UI", 8), justify="left", anchor="w")
        self.eval_summary_lbl.pack(fill="x", pady=(8, 0))

    def render_metrics_views(self):
        m = self.metrics
        if not m:
            return
        p = self.palette
        cibles = m.get("cibles", {})
        entries = (
            ("exactitude", f"{m['exactitude']:.1%}", cibles.get("exactitude_ok", False)),
            ("far", f"{m['FAR_identifications']:.1%}", cibles.get("far_ok", False)),
            ("frr", f"{m['FRR_rejets']:.1%}", cibles.get("frr_ok", False)),
            ("temps", f"{m['temps_moyen_image_s']:.2f} s", cibles.get("temps_ok", False)),
        )
        for key, val_txt, ok in entries:
            val_lbl, badge_lbl, target_txt = self.eval_kpi_labels[key]
            val_lbl.configure(text=val_txt, fg=p["success_ink"] if ok else p["danger_ink"])
            badge_lbl.configure(
                text=f"{target_txt} • {'CONFORME' if ok else 'À OPTIMISER'}",
                bg=p["success_soft"] if ok else p["warning_soft"],
                fg=p["success_ink"] if ok else p["warning_ink"],
            )

        self.roc_canvas.set_data(m.get("roc", []), m["seuil"], m.get("seuil_optimal", m["seuil"]), m.get("auc", 0.0))
        self.cm_view.set_data(m.get("matrice", {}), m.get("labels", []))
        per_p = " | ".join(f"{k}: {v:.0%}" for k, v in m.get("exactitude_par_profil", {}).items())
        self.eval_summary_lbl.configure(
            text=f"{m['photos_test']} photos testées • Échecs détection : {m['echecs_detection']} • Seuil optimal suggéré : {m.get('seuil_optimal', m['seuil']):.2f}\nPar profil : {per_p}"
        )
        self.apply_opt_btn.state(["!disabled"])

    def apply_optimal_threshold(self):
        if not self.metrics:
            return
        opt = round(float(self.metrics.get("seuil_optimal", 0.50)), 2)
        self.threshold.set(opt)
        self.camera_threshold = opt
        self.status.set(f"Seuil optimal ({opt:.2f}) appliqué au système.")

    # ------------------------------------------------------------------
    # ONGLET 3 : PROTOCOLE 10 ESSAIS & ANTI-USURPATION
    # ------------------------------------------------------------------
    def _build_protocol_tab(self, parent):
        p = self.palette
        top = tk.Frame(parent, bg=p["surface"], padx=16, pady=14, highlightthickness=1, highlightbackground=p["line"])
        top.pack(fill="x", pady=(0, 12))

        tk.Label(
            top,
            text="Banc d'Essai Protocole (10 passages / étudiant + Anti-Usurpation 100 %)",
            bg=p["surface"],
            fg=p["ink"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")
        tk.Label(
            top,
            text="Démarrez la webcam, sélectionnez le scénario et l'étudiant attendu, puis cliquez sur « Capturer & Enregistrer l'essai ». La prochaine rafale (3 images) est journalisée automatiquement.",
            bg=p["surface"],
            fg=p["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(3, 10))

        bar = tk.Frame(top, bg=p["surface"])
        bar.pack(fill="x")
        tk.Label(bar, text="Scénario :", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        ttk.Combobox(bar, textvariable=self.trial_type_var, values=list(TRIAL_TYPES), state="readonly", width=28).pack(side="left", padx=(0, 14))

        tk.Label(bar, text="Identifiant attendu :", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        self.trial_person_combo = ttk.Combobox(bar, textvariable=self.trial_expected_var, state="readonly", width=16)
        self.trial_person_combo.pack(side="left", padx=(0, 14))

        self.arm_trial_btn = ttk.Button(bar, text="Capturer & Enregistrer l'essai", command=self.arm_trial_capture, style="Accent.TButton")
        self.arm_trial_btn.pack(side="left")

        ttk.Button(bar, text="Exporter journal CSV", command=self.export_trials_csv).pack(side="right", padx=(6, 0))
        ttk.Button(bar, text="Vider journal", command=self.clear_trials_log).pack(side="right")

        self.trial_stats_lbl = tk.Label(
            parent,
            text="Aucun essai enregistré.",
            bg=p["primary_soft"],
            fg=p["primary_ink"],
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=8,
            anchor="w",
        )
        self.trial_stats_lbl.pack(fill="x", pady=(0, 10))

        table_card = tk.Frame(parent, bg=p["surface"], padx=14, pady=12, highlightthickness=1, highlightbackground=p["line"])
        table_card.pack(fill="both", expand=True)
        self.trials_table = ttk.Treeview(
            table_card,
            columns=("id", "time", "type", "expected", "predicted", "live", "dist", "lat", "verdict"),
            show="headings",
        )
        for key, lbl, w in (
            ("id", "#", 45),
            ("time", "Horodatage", 130),
            ("type", "Type d'essai", 180),
            ("expected", "Attendu", 85),
            ("predicted", "Prédit", 95),
            ("live", "Vivacité", 80),
            ("dist", "Distance", 75),
            ("lat", "Latence", 75),
            ("verdict", "Résultat", 130),
        ):
            self.trials_table.heading(key, text=lbl, anchor="center" if key != "type" else "w")
            self.trials_table.column(key, width=w, anchor="center" if key != "type" else "w", stretch=(key == "type"))
        self.trials_table.pack(fill="both", expand=True)

    def arm_trial_capture(self):
        if self.camera is None:
            messagebox.showinfo("Webcam requise", "Démarrez d'abord la webcam dans l'onglet « Contrôle en Direct ».", parent=self.root)
            return
        if not self.trial_expected_var.get() and self.profiles:
            self.trial_expected_var.set(self.profiles.ids[0])
        self.trial_armed = True
        self.frames.clear()
        self.status.set(f"Essai armé ({self.trial_type_var.get()}) : capture de 3 images en cours…")

    def refresh_trials_view(self):
        if not hasattr(self, "trials_table"):
            return
        rows = self.store.list_trials(200)
        self.trials_table.delete(*self.trials_table.get_children())

        real_total = real_ok = spoof_total = spoof_blocked = 0
        for row in rows:
            ttype = row["trial_type"]
            if ttype == "Passage réel":
                real_total += 1
                ok = row["liveness_ok"] and row["predicted_id"] == row["expected_id"]
                if ok:
                    real_ok += 1
                verdict = "SUCCÈS" if ok else "ÉCHEC"
            else:
                spoof_total += 1
                blocked = bool(row["blocked"])
                if blocked:
                    spoof_blocked += 1
                verdict = "BLOQUÉ 100%" if blocked else "CONTOURNÉ !"
            self.trials_table.insert(
                "",
                "end",
                values=(
                    row["trial_id"],
                    row["created_at"].replace("T", " "),
                    ttype,
                    row["expected_id"],
                    row["predicted_id"],
                    f"{row['liveness_score']:.0%}" if row["liveness_ok"] else f"Rejet ({row['liveness_score']:.0%})",
                    f"{row['distance']:.3f}" if row["distance"] is not None else "—",
                    f"{row['latency_s']:.2f} s",
                    verdict,
                ),
            )

        real_pct = f"{real_ok / real_total:.1%}" if real_total else "—"
        spoof_pct = f"{spoof_blocked / spoof_total:.1%}" if spoof_total else "—"
        self.trial_stats_lbl.configure(
            text=f"Essais réels : {real_ok}/{real_total} ({real_pct})   |   Anti-usurpation (photo/téléphone) bloquée : {spoof_blocked}/{spoof_total} ({spoof_pct})"
        )

    def export_trials_csv(self):
        rows = self.store.list_trials(1000)
        if not rows:
            messagebox.showinfo("Journal vide", "Aucun essai à exporter.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            initialfile="protocole_essais.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        write_csv(
            path,
            ["ID", "Date", "Type", "Attendu", "Prédit", "Vivacité OK", "Score vivacité", "Distance", "Latence (s)", "Bloqué"],
            (
                (
                    r["trial_id"],
                    r["created_at"],
                    r["trial_type"],
                    r["expected_id"],
                    r["predicted_id"],
                    r["liveness_ok"],
                    round(r["liveness_score"], 3),
                    round(r["distance"], 4) if r["distance"] is not None else "",
                    round(r["latency_s"], 3),
                    r["blocked"],
                )
                for r in rows
            ),
        )
        self.status.set(f"Journal des essais exporté : {path}")

    def clear_trials_log(self):
        if messagebox.askyesno("Vider le journal", "Supprimer tous les essais enregistrés ?", parent=self.root):
            self.store.clear_trials()
            self.refresh_trials_view()

    # ------------------------------------------------------------------
    # ONGLET 4 : PROFILS, BIBLIOTHÈQUE SQLite/.npy & ÉTHIQUE
    # ------------------------------------------------------------------
    def _build_profiles_tab(self, parent):
        p = self.palette
        # Diagramme d'architecture ingénieur
        arch_card = tk.Frame(parent, bg=p["surface"], padx=14, pady=12, highlightthickness=1, highlightbackground=p["line"])
        arch_card.pack(fill="x", pady=(0, 12))
        tk.Label(arch_card, text="Architecture Technique du Pipeline Local", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.pipeline_canvas = PipelineDiagramCanvas(arch_card, p)
        self.pipeline_canvas.pack(fill="x")

        body = tk.Frame(parent, bg=p["bg"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=13, uniform="prof")
        body.columnconfigure(1, weight=9, uniform="prof")
        body.rowconfigure(0, weight=1)

        # Tableau Audit qualité & Consentement
        left = tk.Frame(body, bg=p["surface"], padx=14, pady=12, highlightthickness=1, highlightbackground=p["line"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        tk.Label(left, text="Bibliothèque d'Embeddings & Conformité Éthique (RGPD)", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))

        self.audit_table = ttk.Treeview(
            left,
            columns=("id", "count", "consistency", "consent", "date"),
            show="headings",
            selectmode="browse",
        )
        for key, lbl, w in (
            ("id", "Identifiant anonymisé", 130),
            ("count", "Photos", 65),
            ("consistency", "Cohérence intra-profil", 135),
            ("consent", "Consentement éclairé", 130),
            ("date", "Date signature", 105),
        ):
            self.audit_table.heading(key, text=lbl, anchor="center" if key != "id" else "w")
            self.audit_table.column(key, width=w, anchor="center" if key != "id" else "w", stretch=(key == "id"))
        self.audit_table.pack(fill="both", expand=True, pady=(0, 8))

        btn_row = tk.Frame(left, bg=p["surface"])
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="Basculer consentement sélectionné", command=self.toggle_selected_consent).pack(side="left")
        ttk.Button(btn_row, text="Exporter modèle consentement (.txt)", command=self.export_consent_template).pack(side="left", padx=(8, 0))

        # Panneau droit : Actions stockage + Historique + Purge
        right = tk.Frame(body, bg=p["surface"], padx=14, pady=12, highlightthickness=1, highlightbackground=p["line"])
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(right, text="Stockage (.npy / SQLite) & Droit à l'effacement", bg=p["surface"], fg=p["ink"], font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        storage_btns = tk.Frame(right, bg=p["surface"])
        storage_btns.pack(fill="x", pady=(0, 10))
        ttk.Button(storage_btns, text="Exporter bibliothèque (.npy + JSON)", command=self.export_npy).pack(fill="x", pady=3)
        ttk.Button(storage_btns, text="Charger depuis (.npy + JSON)", command=self.import_npy).pack(fill="x", pady=3)
        ttk.Button(storage_btns, text="Purger toutes les données (après démo)", command=self.purge_data, style="Danger.TButton").pack(fill="x", pady=(8, 3))

        tk.Label(right, text="Séances sauvegardées (SQLite)", bg=p["surface"], fg=p["muted"], font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(8, 4))
        self.sessions_table = ttk.Treeview(
            right,
            columns=("date", "course", "present"),
            show="headings",
            height=6,
        )
        for key, lbl, w in (("date", "Date", 120), ("course", "Séance", 150), ("present", "Présents", 70)):
            self.sessions_table.heading(key, text=lbl, anchor="w" if key == "course" else "center")
            self.sessions_table.column(key, width=w, anchor="w" if key == "course" else "center", stretch=(key == "course"))
        self.sessions_table.pack(fill="both", expand=True)

    def refresh_profiles_audit(self):
        if not hasattr(self, "audit_table"):
            return
        self.audit_table.delete(*self.audit_table.get_children())
        records, _ = self.store.load_profile_rows()
        self.consent_map = {r["id"]: r["consent_signed"] for r in records}
        for r in records:
            cons = r["consistency"]
            qual = f"{cons:.1%} (OK)" if cons >= 0.72 else f"{cons:.1%} (Hétérogène)"
            self.audit_table.insert(
                "",
                "end",
                iid=r["id"],
                values=(
                    r["id"],
                    r["sample_count"],
                    qual,
                    "Signé" if r["consent_signed"] else "MANQUANT",
                    r["consent_date"] or "—",
                ),
            )
        if hasattr(self, "trial_person_combo") and self.profiles:
            self.trial_person_combo["values"] = list(self.profiles.ids)
            if not self.trial_expected_var.get() and self.profiles.ids:
                self.trial_expected_var.set(self.profiles.ids[0])

        self.sessions_table.delete(*self.sessions_table.get_children())
        for s in self.store.list_sessions(20):
            self.sessions_table.insert(
                "",
                "end",
                values=(
                    s["started_at"].replace("T", " "),
                    s["course_name"],
                    f"{s['present_count'] or 0}/{s['total_count'] or 0}",
                ),
            )

    def toggle_selected_consent(self):
        sel = self.audit_table.selection()
        if not sel:
            self.status.set("Sélectionnez un étudiant dans le tableau.")
            return
        pid = sel[0]
        new_state = not self.consent_map.get(pid, True)
        self.store.set_consent(pid, new_state)
        self.refresh_profiles_audit()
        self.status.set(f"Consentement mis à jour pour {pid} : {'Signé' if new_state else 'Non signé'}.")

    def export_consent_template(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".txt",
            initialfile="formulaire_consentement_eclaire.txt",
            filetypes=[("Texte", "*.txt")],
        )
        if not path:
            return
        content = (
            "FORMULAIRE DE CONSENTEMENT ÉCLAIRÉ — PROJET CONTRÔLE D'ASSIDUITÉ\n"
            "École Nationale des Sciences Appliquées de Fès (ENSA Fès)\n"
            "====================================================================\n\n"
            "1. Finalité du traitement :\n"
            "   Les photographies et vecteurs mathématiques (embeddings 512-D) sont utilisés\n"
            "   exclusivement pour la démonstration académique du système de reconnaissance faciale.\n\n"
            "2. Anonymisation & Sécurité :\n"
            "   Chaque participant est identifié par un code anonymisé (ex. P01..P30).\n"
            "   Aucun stockage cloud n'est effectué ; le traitement est 100 % local.\n\n"
            "3. Durée de conservation & Droit à l'effacement :\n"
            "   Les données biométriques sont purgées immédiatement après la soutenance\n"
            "   via le module « Purger toutes les données ».\n\n"
            "Je soussigné(e) ________________________ (ID : ________) déclare accepter\n"
            "librement de participer à cette expérimentation.\n\n"
            "Date : ____/____/20____     Signature :\n"
        )
        Path(path).write_text(content, encoding="utf-8")
        self.status.set(f"Formulaire de consentement enregistré : {path}")

    def export_npy(self):
        if not self.profiles:
            return
        folder = filedialog.askdirectory(parent=self.root, title="Dossier de destination pour bibliotheque_embeddings.npy")
        if not folder:
            return
        npy_path, _ = export_npy_library(self.profiles, folder)
        self.status.set(f"Bibliothèque .npy exportée : {npy_path}")

    def import_npy(self):
        folder = filedialog.askdirectory(parent=self.root, title="Sélectionner le dossier contenant bibliotheque_embeddings.npy")
        if not folder or not self.allow_replace():
            return
        try:
            matrix, meta = load_npy_library(folder)
            records = []
            for idx, pid in enumerate(meta["ids"]):
                records.append(
                    {
                        "id": pid,
                        "vector": matrix[idx],
                        "sample_count": meta.get("counts", {}).get(pid, 1),
                        "consistency": meta.get("consistency", {}).get(pid, 1.0),
                        "source_root": meta.get("root", ""),
                    }
                )
            profiles = Profiles.from_records(records, encoder=self.encoder)
        except Exception as error:
            self.show_error(error)
            return
        self.store.save_profiles(profiles)
        self.set_profiles(profiles, from_cache=True)

    def purge_data(self):
        if not messagebox.askyesno(
            "Droit à l'effacement",
            "Voulez-vous vraiment supprimer définitivement tous les embeddings, séances et journaux d'essais de SQLite ?",
            parent=self.root,
        ):
            return
        self.stop_camera()
        self.store.purge_all()
        self.profiles = None
        self.attendance = None
        self.metrics = None
        self.mode.set("Données purgées • Aucun profil")
        self.present_count.set("0")
        self.absent_count.set("0")
        self.rate_text.set("0 %")
        self.table.delete(*self.table.get_children())
        if hasattr(self, "roc_canvas"):
            self.roc_canvas.set_data([], 0.50, 0.50, 0.0)
        if hasattr(self, "cm_view"):
            self.cm_view.render_empty()
        self.refresh_profiles_audit()
        self.refresh_trials_view()
        self.refresh()
        self.status.set("Purge RGPD effectuée : toutes les données locales ont été supprimées.")

    # ------------------------------------------------------------------
    # LOGIQUE MÉTIER & WORKER
    # ------------------------------------------------------------------
    def autoload_from_store(self):
        records, hash_owners = self.store.load_profile_rows()
        self.refresh_trials_view()
        self.refresh_profiles_audit()
        if not records:
            return
        profiles = Profiles.from_records(records, hash_owners=hash_owners, encoder=self.encoder)
        self.set_profiles(profiles, from_cache=True)

    def refresh(self):
        self.refresh_roster_table()
        busy = self.job is not None
        active = self.camera is not None
        ready = self.profiles is not None
        p = self.palette
        if active:
            self.camera_indicator.configure(text="● CAMÉRA EN DIRECT", bg=p["success_soft"], fg=p["success_ink"])
            self.camera_button.configure(text="Arrêter la webcam")
        else:
            self.camera_indicator.configure(text="● EN ATTENTE", bg=p["nav_bg"], fg=p["muted"])
            self.camera_button.configure(text="Démarrer la webcam")

        if hasattr(self, "feed_box") and self.feed_lines:
            self.feed_box.configure(state="normal")
            self.feed_box.delete("1.0", "end")
            self.feed_box.insert("1.0", "\n".join(self.feed_lines))
            self.feed_box.configure(state="disabled")

        for button, enabled in (
            (self.import_button, not busy and not active),
            (self.evaluate_button, ready and not busy and not active),
            (self.eval_tab_btn, ready and not busy and not active),
            (self.export_button, ready),
            (self.manual_button, ready),
            (self.reset_button, ready and not busy and not active),
            (self.camera_button, active or (ready and not busy)),
            (self.threshold_input, not busy and not active),
        ):
            button.state(["!disabled"] if enabled else ["disabled"])

    def refresh_roster_table(self):
        if not hasattr(self, "table"):
            return
        if not self.attendance:
            return
        query = self.search_var.get().strip().casefold()
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        for _, time_str, person, state, source, dist_str, lat_str in self.attendance.rows():
            if query and query not in person.casefold() and query not in state.casefold():
                continue
            tag = "present" if person in self.attendance.present else "absent"
            self.table.insert("", "end", iid=person, values=(person, state, time_str, source, dist_str, lat_str), tags=(tag,))
        if selected and self.table.exists(selected[0]):
            self.table.selection_set(selected[0])
        count = len(self.attendance.present)
        total = max(1, len(self.attendance.ids))
        self.present_count.set(str(count))
        self.absent_count.set(str(len(self.attendance.ids) - count))
        self.rate_text.set(f"{count / total:.0%}")

    def log_feed(self, message):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.feed_lines.insert(0, f"[{stamp}] {message}")
        self.feed_lines = self.feed_lines[:20]
        if hasattr(self, "feed_box"):
            self.feed_box.configure(state="normal")
            self.feed_box.delete("1.0", "end")
            self.feed_box.insert("1.0", "\n".join(self.feed_lines))
            self.feed_box.configure(state="disabled")

    def run_job(self, task, done, on_face_error=None):
        self.job = self.pool.submit(task)
        self.refresh()

        def poll():
            if not self.job.done():
                self.root.after(60, poll)
                return
            job, self.job = self.job, None
            try:
                done(job.result())
            except FaceError as error:
                if on_face_error:
                    on_face_error(error)
                else:
                    self.show_error(error)
            except Exception as error:
                self.stop_camera()
                self.show_error(error)
            self.progress_var.set(0)
            self.progress_text.set("")
            self.refresh()

        self.root.after(60, poll)

    def show_error(self, error):
        self.status.set(str(error))
        messagebox.showerror("Vision Présence", str(error), parent=self.root)

    def allow_replace(self):
        return (
            not self.attendance
            or not self.attendance.present
            or messagebox.askyesno(
                "Ouvrir une nouvelle séance",
                "La séance en cours sera remplacée. Les données sont sauvegardées en SQLite ; continuer ?",
                parent=self.root,
            )
        )

    def load_real(self):
        default_folder = Path.home() / "Documents" / "Photos_Projet"
        root = filedialog.askdirectory(
            title="Sélectionner Photos_Projet ou le dossier d’une personne",
            parent=self.root,
            mustexist=True,
            initialdir=str(default_folder) if default_folder.is_dir() else None,
        )
        if not root or not self.allow_replace():
            return
        self.status.set("Chargement MTCNN + FaceNet et encodage des photos d'inscription…")

        def worker():
            enc = self.ensure_encoder()

            def on_prog(idx, total, msg):
                self.root.after(0, lambda: (self.progress_var.set(100.0 * idx / total), self.progress_text.set(msg)))

            profiles = Profiles(root, enc, progress_callback=on_prog)
            self.store.save_profiles(profiles)
            return profiles

        self.run_job(worker, lambda prof: self.set_profiles(prof, from_cache=False))

    def set_profiles(self, profiles, from_cache=False):
        self.profiles = profiles
        self.attendance = Attendance(profiles.ids, course_name=self.course_var.get())
        origin = "Bibliothèque SQLite" if from_cache else "MTCNN + FaceNet"
        self.mode.set(f"{len(profiles.ids)} profils • {origin}")
        counts = ", ".join(f"{person} ({count})" for person, count in profiles.counts.items())
        if from_cache:
            self.status.set(f"Bibliothèque restaurée instantanément ({len(profiles.ids)} profils) : {counts}.")
        else:
            self.status.set(f"Profils enregistrés en SQLite : {counts}. {len(profiles.issues)} ignoré(s).")
            if profiles.issues:
                messagebox.showwarning("Photos ignorées", "\n".join(profiles.issues[:8]), parent=self.root)
        self.refresh_profiles_audit()
        self.refresh()

    def get_threshold(self):
        try:
            threshold = float(self.threshold.get())
        except tk.TclError:
            raise ValueError("Saisissez un seuil numérique entre 0,30 et 0,80.") from None
        if not 0.30 <= threshold <= 0.80:
            raise ValueError("Le seuil doit être compris entre 0,30 et 0,80.")
        return threshold

    def persist_session(self):
        if not self.attendance:
            return
        self.attendance.course_name = self.course_var.get().strip() or "Séance"
        csv_path = ""
        if self.auto_csv_var.get():
            DEFAULT_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
            csv_file = DEFAULT_EXPORTS_DIR / f"presences_{self.attendance.session_id}.csv"
            write_csv(
                csv_file,
                ["Date", "Heure", "Identifiant", "Statut", "Validation", "Distance", "Latence"],
                self.attendance.rows(),
            )
            csv_path = str(csv_file)
        self.store.save_session(
            self.attendance.session_id,
            self.attendance.course_name,
            self.attendance.start,
            self.get_threshold() if self.threshold else 0.50,
            csv_path,
            self.attendance.db_rows(),
        )
        self.refresh_profiles_audit()

    def toggle_camera(self):
        if self.camera is not None:
            self.stop_camera()
            self.status.set("Webcam arrêtée.")
            self.refresh()
            return
        try:
            import cv2

            self.camera_threshold = self.get_threshold()
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                camera.release()
                raise ValueError("Webcam indisponible. Vérifiez les autorisations et fermez les autres applications.")
        except (ImportError, ValueError) as error:
            self.show_error(error)
            return

        self.camera = camera
        self.cv2 = cv2
        self.frames = []
        self.next_frame = 0.0
        self.last_tick_ts = monotonic()
        self.camera_button.configure(text="Arrêter la webcam")
        self.status.set("Initialisation MTCNN/FaceNet… Placez un visage face à la caméra et clignez des yeux.")
        self.refresh()
        self.tick_camera()

    def tick_camera(self):
        self.camera_timer = None
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            self.show_error("La webcam n’envoie plus d’image.")
            self.refresh()
            return

        rgb = Image.fromarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))
        if self.mirror_var.get():
            rgb = ImageOps.mirror(rgb)
        self._render_video_frame(rgb)

        now = monotonic()
        dt = max(1e-3, now - self.last_tick_ts)
        self.last_tick_ts = now
        self.fps_smooth = 0.85 * self.fps_smooth + 0.15 * (1.0 / dt)
        self.telemetry_fps.set(f"{self.fps_smooth:.0f} fps")

        if self.job is None and now >= self.next_frame:
            self.frames.append(rgb)
            self.next_frame = now + 0.18
            if len(self.frames) == 3:
                burst, self.frames = self.frames, []
                threshold = self.camera_threshold

                def task():
                    self.ensure_encoder()
                    return self.profiles.check_burst(burst, threshold)

                self.run_job(task, self.camera_match, self.camera_reject)

        self.camera_timer = self.root.after(40, self.tick_camera)

    def camera_match(self, result):
        if self.camera is None:
            return
        p = self.palette
        self.overlay_bbox = result.detection.bbox
        self.overlay_landmarks = result.detection.landmarks
        self.overlay_text = f"{result.person} ({result.confidence:.0%}) • Vivacité OK"
        self.overlay_color = p["success"]
        self.overlay_until = monotonic() + 2.2

        self.telemetry_latency.set(f"{result.duration_s:.2f} s")
        self.telemetry_distance.set(f"{result.distance:.3f}")
        self.telemetry_liveness.set(f"OK ({result.liveness_score:.0%})")

        if self.trial_armed:
            self.trial_armed = False
            expected = self.trial_expected_var.get() or result.person
            self.store.log_trial(
                self.trial_type_var.get(),
                expected,
                result.person,
                True,
                result.liveness_score,
                result.distance,
                result.duration_s,
            )
            self.refresh_trials_view()
            self.log_feed(f"[ESSAI {self.trial_type_var.get()}] Prédit {result.person} ({result.duration_s:.2f} s)")

        if self.consent_map.get(result.person, True) is False:
            self.status.set(f"{result.person} détecté, mais consentement non signé — présence bloquée.")
            return

        newly_marked = self.attendance.mark(result.person, "Webcam", distance=result.distance, latency_s=result.duration_s)
        if newly_marked:
            self.persist_session()
            self.log_feed(f"PRÉSENT : {result.person} · dist {result.distance:.3f} · {result.duration_s:.2f} s")
        self.status.set(
            f"Reconnu : {result.person} · distance {result.distance:.3f} · vivacité {result.liveness_score:.0%} · {result.duration_s:.2f} s"
        )

    def camera_reject(self, error):
        if self.camera is None:
            return
        reason = str(error)
        details = getattr(error, "details", {})
        p = self.palette
        self.overlay_text = "REJET / VIVACITÉ" if "Mouvement" in reason or "rigide" in reason else "NON RECONNU"
        self.overlay_color = p["warning"] if "Mouvement" in reason else p["danger"]
        self.overlay_until = monotonic() + 1.4

        if "latency_s" in details:
            self.telemetry_latency.set(f"{details['latency_s']:.2f} s")
        if "distance" in details:
            self.telemetry_distance.set(f"{details['distance']:.3f}")
        if "liveness_score" in details:
            self.telemetry_liveness.set(f"{details['liveness_score']:.0%}")

        if self.trial_armed:
            self.trial_armed = False
            expected = self.trial_expected_var.get() or "—"
            live_ok = not ("Mouvement" in reason or "rigide" in reason)
            self.store.log_trial(
                self.trial_type_var.get(),
                expected,
                details.get("predicted", UNKNOWN),
                live_ok,
                details.get("liveness_score", 0.0),
                details.get("distance"),
                details.get("latency_s", 0.0),
                notes=reason,
            )
            self.refresh_trials_view()
            self.log_feed(f"[ESSAI BLOQUÉ] {reason}")

        self.status.set(reason)

    def stop_camera(self):
        if self.camera_timer is not None:
            self.root.after_cancel(self.camera_timer)
            self.camera_timer = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.frames.clear()
            self.trial_armed = False
            self._draw_idle_stage()
        self.camera_button.configure(text="Démarrer la webcam")

    def manual_mark(self):
        selected = self.table.selection()
        if not selected:
            self.status.set("Sélectionnez un étudiant dans la liste pour confirmer manuellement.")
            return
        person = selected[0]
        self.attendance.mark(person, "Manuelle")
        self.persist_session()
        self.log_feed(f"CONFIRMATION MANUELLE : {person}")
        self.status.set(f"Présence confirmée manuellement pour {person}.")
        self.refresh()

    def reset(self):
        if self.allow_replace():
            self.attendance = Attendance(self.profiles.ids, course_name=self.course_var.get())
            self.log_feed("Nouvelle séance ouverte.")
            self.status.set("Nouvelle séance prête.")
            self.refresh()

    def export(self):
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            initialfile=f"presences_{self.attendance.session_id if self.attendance else 'seance'}.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        try:
            write_csv(
                path,
                ["Date", "Heure", "Identifiant", "Statut", "Validation", "Distance", "Latence"],
                self.attendance.rows(),
            )
        except OSError as error:
            self.show_error(error)
            return
        self.status.set(f"Présences exportées : {path}")

    def run_evaluation(self):
        try:
            threshold = self.get_threshold()
        except ValueError as error:
            self.show_error(error)
            return
        if not self.profiles.root or not Path(self.profiles.root).is_dir():
            self.show_error("Importez d'abord le dossier Photos_Projet contenant les sous-dossiers « test ».")
            return
        parent = filedialog.askdirectory(parent=self.root, title="Sélectionner où enregistrer l'évaluation (CSV, ROC, JSON)")
        if not parent:
            return
        try:
            target = Path(tempfile.mkdtemp(prefix="evaluation_", dir=parent))
        except OSError as error:
            self.show_error(error)
            return
        self.status.set("Évaluation des photos de test en cours…")

        def worker():
            self.ensure_encoder()
            return evaluate(self.profiles, threshold, target)

        def done(metrics):
            self.metrics = metrics
            self.last_eval_dir = target
            self.render_metrics_views()
            self.switch_tab("eval")
            self.status.set(
                f"Évaluation terminée ({metrics['photos_test']} photos) · Précision {metrics['exactitude']:.1%} · "
                f"FAR {metrics['FAR_identifications']:.1%} · FRR {metrics['FRR_rejets']:.1%} · Export : {target}"
            )

        self.run_job(worker, done)

    def close(self):
        if self.job is not None:
            self.stop_camera()
            self.status.set("Attendez la fin du traitement en cours avant de fermer.")
            self.refresh()
            return
        self.stop_camera()
        self.pool.shutdown(wait=False)
        self.root.destroy()


if __name__ == "__main__":
    App(tk.Tk()).root.mainloop()

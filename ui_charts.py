"""Composants graphiques vectoriels (ROC, Matrice de confusion, Pipeline) pour Tkinter."""
import tkinter as tk


class ROCCanvas(tk.Canvas):
    """Graphe ROC lumineux avec marqueur de seuil courant et seuil optimal."""

    def __init__(self, master, palette, **kwargs):
        super().__init__(
            master,
            bg=palette["surface"],
            highlightthickness=1,
            highlightbackground=palette["line"],
            **kwargs,
        )
        self.palette = palette
        self._roc = []
        self._threshold = 0.50
        self._optimal = 0.50
        self._auc = 0.0
        self.bind("<Configure>", lambda _e: self.redraw())
        self.redraw()

    def set_palette(self, palette):
        self.palette = palette
        self.configure(bg=palette["surface"], highlightbackground=palette["line"])
        self.redraw()

    def set_data(self, roc, threshold, optimal_threshold, auc):
        self._roc = list(roc or [])
        self._threshold = float(threshold)
        self._optimal = float(optimal_threshold)
        self._auc = float(auc)
        self.redraw()

    def redraw(self):
        self.delete("all")
        w = max(280, self.winfo_width() or 420)
        h = max(210, self.winfo_height() or 270)
        p = self.palette
        pad_l, pad_r, pad_t, pad_b = 56, 26, 38, 42
        pw = max(40, w - pad_l - pad_r)
        ph = max(40, h - pad_t - pad_b)

        # Titre & badge AUC
        self.create_text(
            pad_l,
            18,
            anchor="w",
            text="Courbe ROC (paires image / profil)",
            fill=p["ink"],
            font=("Segoe UI", 10, "bold"),
        )
        if self._roc:
            self.create_text(
                w - pad_r,
                18,
                anchor="e",
                text=f"AUC = {self._auc:.3f}",
                fill=p["primary"],
                font=("Segoe UI", 10, "bold"),
            )

        # Grille légère
        for step in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = pad_l + pw * step
            gy = pad_t + ph * (1.0 - step)
            self.create_line(gx, pad_t, gx, pad_t + ph, fill=p["line"], width=1)
            self.create_line(pad_l, gy, pad_l + pw, gy, fill=p["line"], width=1)
            self.create_text(
                gx,
                pad_t + ph + 14,
                text=f"{step:.2f}".rstrip("0").rstrip(".") or "0",
                fill=p["muted"],
                font=("Segoe UI", 8),
            )
            self.create_text(
                pad_l - 8,
                gy,
                anchor="e",
                text=f"{step:.2f}".rstrip("0").rstrip(".") or "0",
                fill=p["muted"],
                font=("Segoe UI", 8),
            )

        # Axes et diagonale aléatoire
        self.create_line(pad_l, pad_t, pad_l, pad_t + ph, pad_l + pw, pad_t + ph, fill=p["muted"], width=1.5)
        self.create_line(pad_l, pad_t + ph, pad_l + pw, pad_t, fill="#94A3B8", dash=(4, 4), width=1.2)
        self.create_text(pad_l + pw / 2, h - 10, text="Taux de faux positifs (FAR)", fill=p["muted"], font=("Segoe UI", 8, "bold"))
        self.create_text(16, pad_t + ph / 2, text="TPR", fill=p["muted"], font=("Segoe UI", 8, "bold"))

        if not self._roc:
            self.create_text(
                pad_l + pw / 2,
                pad_t + ph / 2,
                text="Lancez « Évaluer les photos » pour tracer la courbe ROC.",
                fill=p["muted"],
                font=("Segoe UI", 9),
            )
            return

        sorted_pts = sorted(self._roc, key=lambda item: (item[1], item[2]))
        coords = []
        for _thr, far, tpr in sorted_pts:
            coords.extend((pad_l + pw * far, pad_t + ph * (1.0 - tpr)))

        # Aire sous la courbe (polygone doux)
        poly_coords = [pad_l, pad_t + ph, *coords, pad_l + pw, pad_t + ph]
        if len(poly_coords) >= 6:
            self.create_polygon(*poly_coords, fill=p["primary_soft"], outline="", stipple="gray25")

        if len(coords) >= 4:
            self.create_line(*coords, fill=p["primary"], width=2.8, smooth=False)

        for _thr, far, tpr in sorted_pts:
            cx, cy = pad_l + pw * far, pad_t + ph * (1.0 - tpr)
            self.create_oval(cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5, fill=p["primary"], outline="")

        # Marqueur seuil optimal
        opt = min(self._roc, key=lambda item: abs(item[0] - self._optimal))
        ox, oy = pad_l + pw * opt[1], pad_t + ph * (1.0 - opt[2])
        self.create_oval(ox - 6, oy - 6, ox + 6, oy + 6, fill=p["success"], outline="#FFFFFF", width=2)
        self.create_text(
            min(ox + 10, pad_l + pw - 95),
            max(oy - 12, pad_t + 10),
            anchor="w",
            text=f"Opt {opt[0]:.2f}",
            fill=p["success_ink"],
            font=("Segoe UI", 8, "bold"),
        )

        # Marqueur seuil courant
        cur = min(self._roc, key=lambda item: abs(item[0] - self._threshold))
        ux, uy = pad_l + pw * cur[1], pad_t + ph * (1.0 - cur[2])
        self.create_oval(ux - 5, uy - 5, ux + 5, uy + 5, fill=p["warning"], outline="#FFFFFF", width=1.8)
        self.create_text(
            min(ux + 10, pad_l + pw - 95),
            min(uy + 12, pad_t + ph - 10),
            anchor="w",
            text=f"Actuel {cur[0]:.2f}",
            fill=p["warning_ink"],
            font=("Segoe UI", 8, "bold"),
        )


class ConfusionMatrixView(tk.Frame):
    """Grille visuelle colorée pour la matrice de confusion."""

    def __init__(self, master, palette):
        super().__init__(master, bg=palette["surface"])
        self.palette = palette
        self._matrix = {}
        self._labels = []
        self.render_empty()

    def set_palette(self, palette):
        self.palette = palette
        self.configure(bg=palette["surface"])
        if self._matrix:
            self.set_data(self._matrix, self._labels)
        else:
            self.render_empty()

    def render_empty(self):
        for child in self.winfo_children():
            child.destroy()
        tk.Label(
            self,
            text="Aucune évaluation exécutée.\nImportez les profils avec sous-dossiers « test » puis lancez l’évaluation.",
            bg=self.palette["surface"],
            fg=self.palette["muted"],
            font=("Segoe UI", 9),
            pady=24,
        ).pack(expand=True)

    def set_data(self, matrix, labels):
        self._matrix = matrix or {}
        self._labels = list(labels or [])
        for child in self.winfo_children():
            child.destroy()
        if not self._matrix or not self._labels:
            self.render_empty()
            return

        p = self.palette
        grid = tk.Frame(self, bg=p["surface"])
        grid.pack(fill="both", expand=True, padx=4, pady=4)

        tk.Label(
            grid,
            text="Réel \\ Prédit",
            bg=p["table_head_bg"],
            fg=p["table_head_fg"],
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=6,
            relief="flat",
        ).grid(row=0, column=0, sticky="nsew", padx=1, pady=1)

        for col_idx, pred in enumerate(self._labels, start=1):
            short = "Rejet" if pred == "Non reconnu" else pred
            tk.Label(
                grid,
                text=short,
                bg=p["table_head_bg"],
                fg=p["table_head_fg"],
                font=("Segoe UI", 8, "bold"),
                padx=6,
                pady=6,
            ).grid(row=0, column=col_idx, sticky="nsew", padx=1, pady=1)
            grid.columnconfigure(col_idx, weight=1)

        for row_idx, (actual, row_map) in enumerate(self._matrix.items(), start=1):
            tk.Label(
                grid,
                text=actual,
                bg=p["table_head_bg"],
                fg=p["table_head_fg"],
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=6,
                anchor="w",
            ).grid(row=row_idx, column=0, sticky="nsew", padx=1, pady=1)
            row_total = max(1, sum(row_map.values()))
            for col_idx, pred in enumerate(self._labels, start=1):
                val = int(row_map.get(pred, 0))
                if actual == pred:
                    bg = p["success_soft"] if val > 0 else p["surface_alt"]
                    fg = p["success_ink"] if val > 0 else p["muted"]
                elif val > 0:
                    bg = p["warning_soft"] if pred == "Non reconnu" else p["danger_soft"]
                    fg = p["warning_ink"] if pred == "Non reconnu" else p["danger_ink"]
                else:
                    bg = p["surface_alt"]
                    fg = "#94A3B8"
                pct = f" ({val / row_total:.0%})" if val > 0 else ""
                tk.Label(
                    grid,
                    text=f"{val}{pct}",
                    bg=bg,
                    fg=fg,
                    font=("Segoe UI", 9, "bold" if val > 0 else "normal"),
                    padx=6,
                    pady=6,
                ).grid(row=row_idx, column=col_idx, sticky="nsew", padx=1, pady=1)


class PipelineDiagramCanvas(tk.Canvas):
    """Diagramme d'architecture ingénieur du pipeline temps réel."""

    STEPS = [
        ("1. Capture", "Webcam 3 images\n(Δt = 0,18 s)"),
        ("2. Détection", "MTCNN\n5 points clés"),
        ("3. Alignement", "Affine yeux\n160 × 160 px"),
        ("4. Embedding", "FaceNet VGGFace2\nVecteur 512-D"),
        ("5. Vivacité", "Yeux/Bouche\n+ Parallaxe 3D"),
        ("6. Décision", "Distance cosinus\nSQLite + CSV"),
    ]

    def __init__(self, master, palette, **kwargs):
        super().__init__(
            master,
            height=96,
            bg=palette["surface"],
            highlightthickness=1,
            highlightbackground=palette["line"],
            **kwargs,
        )
        self.palette = palette
        self.bind("<Configure>", lambda _e: self.redraw())
        self.redraw()

    def set_palette(self, palette):
        self.palette = palette
        self.configure(bg=palette["surface"], highlightbackground=palette["line"])
        self.redraw()

    def redraw(self):
        self.delete("all")
        w = max(540, self.winfo_width() or 900)
        h = max(86, self.winfo_height() or 96)
        p = self.palette
        n = len(self.STEPS)
        gap = 18
        margin = 16
        box_w = max(72, (w - 2 * margin - gap * (n - 1)) / n)
        box_h = h - 24
        y1, y2 = 12, 12 + box_h

        for idx, (title, sub) in enumerate(self.STEPS):
            x1 = margin + idx * (box_w + gap)
            x2 = x1 + box_w
            fill = p["primary_soft"] if idx in (1, 3, 4) else p["surface_alt"]
            border = p["primary"] if idx in (1, 3, 4) else p["line"]
            self.create_rectangle(x1, y1, x2, y2, fill=fill, outline=border, width=1.5)
            self.create_text(
                (x1 + x2) / 2,
                y1 + 19,
                text=title,
                fill=p["primary_ink"] if idx in (1, 3, 4) else p["ink"],
                font=("Segoe UI", 9, "bold"),
            )
            self.create_text(
                (x1 + x2) / 2,
                y1 + 46,
                text=sub,
                fill=p["muted"],
                font=("Segoe UI", 8),
                justify="center",
            )
            if idx < n - 1:
                ax1 = x2 + 2
                ax2 = x2 + gap - 2
                ym = (y1 + y2) / 2
                self.create_line(ax1, ym, ax2, ym, arrow=tk.LAST, fill=p["primary"], width=2)

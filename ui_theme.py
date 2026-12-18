"""Thèmes lumineux modernes et configuration ttk pour Vision Présence."""
from tkinter import ttk

THEMES = {
    "Azure Studio": {
        "name": "Azure Studio",
        "bg": "#F3F6FB",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFE",
        "header_bg": "#FFFFFF",
        "header_fg": "#0F172A",
        "header_sub": "#2563EB",
        "ink": "#0F172A",
        "muted": "#52627A",
        "line": "#DCE5F2",
        "primary": "#2563EB",
        "primary_hover": "#1D4ED8",
        "primary_press": "#1E40AF",
        "primary_soft": "#DBEAFE",
        "primary_ink": "#1E40AF",
        "accent": "#0EA5E9",
        "success": "#059669",
        "success_soft": "#D1FAE5",
        "success_ink": "#065F46",
        "warning": "#D97706",
        "warning_soft": "#FEF3C7",
        "warning_ink": "#92400E",
        "danger": "#DC2626",
        "danger_soft": "#FEE2E2",
        "danger_ink": "#991B1B",
        "stage_bg": "#E9F1FC",
        "stage_fg": "#1E3A5F",
        "row_present_bg": "#ECFDF5",
        "row_present_fg": "#065F46",
        "row_absent_bg": "#FFFBEB",
        "row_absent_fg": "#92400E",
        "nav_bg": "#EEF3FA",
        "nav_active_bg": "#FFFFFF",
        "nav_active_fg": "#1D4ED8",
        "table_head_bg": "#EFF4FB",
        "table_head_fg": "#1E3A5F",
        "select_bg": "#DBEAFE",
    },
    "Menthe & Indigo": {
        "name": "Menthe & Indigo",
        "bg": "#F2FAF7",
        "surface": "#FFFFFF",
        "surface_alt": "#F6FCFA",
        "header_bg": "#FFFFFF",
        "header_fg": "#0F172A",
        "header_sub": "#0D9488",
        "ink": "#0F172A",
        "muted": "#4B636E",
        "line": "#D3ECE4",
        "primary": "#4F46E5",
        "primary_hover": "#4338CA",
        "primary_press": "#3730A3",
        "primary_soft": "#E0E7FF",
        "primary_ink": "#3730A3",
        "accent": "#10B981",
        "success": "#059669",
        "success_soft": "#D1FAE5",
        "success_ink": "#065F46",
        "warning": "#D97706",
        "warning_soft": "#FEF3C7",
        "warning_ink": "#92400E",
        "danger": "#E11D48",
        "danger_soft": "#FFE4E6",
        "danger_ink": "#9F1239",
        "stage_bg": "#E5F5F0",
        "stage_fg": "#134E4A",
        "row_present_bg": "#ECFDF5",
        "row_present_fg": "#065F46",
        "row_absent_bg": "#FFF7ED",
        "row_absent_fg": "#9A3412",
        "nav_bg": "#E6F4EF",
        "nav_active_bg": "#FFFFFF",
        "nav_active_fg": "#4338CA",
        "table_head_bg": "#EAF7F3",
        "table_head_fg": "#134E4A",
        "select_bg": "#E0E7FF",
    },
    "Corail Campus": {
        "name": "Corail Campus",
        "bg": "#FAF8F5",
        "surface": "#FFFFFF",
        "surface_alt": "#FDFBF8",
        "header_bg": "#FFFFFF",
        "header_fg": "#18181B",
        "header_sub": "#EA580C",
        "ink": "#18181B",
        "muted": "#52525B",
        "line": "#E7E2DA",
        "primary": "#0284C7",
        "primary_hover": "#0369A1",
        "primary_press": "#075985",
        "primary_soft": "#E0F2FE",
        "primary_ink": "#075985",
        "accent": "#F97316",
        "success": "#16A34A",
        "success_soft": "#DCFCE7",
        "success_ink": "#166534",
        "warning": "#EA580C",
        "warning_soft": "#FFEDD5",
        "warning_ink": "#9A3412",
        "danger": "#DC2626",
        "danger_soft": "#FEE2E2",
        "danger_ink": "#991B1B",
        "stage_bg": "#F1EFEA",
        "stage_fg": "#27272A",
        "row_present_bg": "#F0FDF4",
        "row_present_fg": "#166534",
        "row_absent_bg": "#FFF7ED",
        "row_absent_fg": "#9A3412",
        "nav_bg": "#F1EDE6",
        "nav_active_bg": "#FFFFFF",
        "nav_active_fg": "#0369A1",
        "table_head_bg": "#F4F1EC",
        "table_head_fg": "#27272A",
        "select_bg": "#E0F2FE",
    },
}


def apply_ttk_theme(palette):
    """Configure les styles ttk selon la palette lumineuse choisie."""
    style = ttk.Style()
    style.theme_use("clam")

    style.configure(
        "TButton",
        padding=(13, 8),
        font=("Segoe UI", 9, "bold"),
        background=palette["surface"],
        foreground=palette["ink"],
        bordercolor=palette["line"],
        lightcolor=palette["surface"],
        darkcolor=palette["surface"],
        focuscolor=palette["primary_soft"],
    )
    style.map(
        "TButton",
        background=[
            ("disabled", palette["surface_alt"]),
            ("pressed", palette["primary_soft"]),
            ("active", palette["surface_alt"]),
        ],
        foreground=[("disabled", "#94A3B8")],
        bordercolor=[("active", palette["primary"])],
    )

    style.configure(
        "Accent.TButton",
        padding=(14, 8),
        font=("Segoe UI", 9, "bold"),
        background=palette["primary"],
        foreground="#FFFFFF",
        bordercolor=palette["primary"],
        lightcolor=palette["primary"],
        darkcolor=palette["primary"],
        focuscolor=palette["primary_soft"],
    )
    style.map(
        "Accent.TButton",
        background=[
            ("disabled", "#CBD5E1"),
            ("pressed", palette["primary_press"]),
            ("active", palette["primary_hover"]),
        ],
        foreground=[("disabled", "#64748B"), ("!disabled", "#FFFFFF")],
        bordercolor=[("disabled", "#CBD5E1")],
    )

    style.configure(
        "Success.TButton",
        padding=(14, 8),
        font=("Segoe UI", 9, "bold"),
        background=palette["success"],
        foreground="#FFFFFF",
        bordercolor=palette["success"],
        lightcolor=palette["success"],
        darkcolor=palette["success"],
    )
    style.map(
        "Success.TButton",
        background=[("disabled", "#CBD5E1"), ("active", "#047857")],
        foreground=[("disabled", "#64748B"), ("!disabled", "#FFFFFF")],
    )

    style.configure(
        "Danger.TButton",
        padding=(12, 7),
        font=("Segoe UI", 9, "bold"),
        background=palette["danger_soft"],
        foreground=palette["danger_ink"],
        bordercolor=palette["danger"],
        lightcolor=palette["danger_soft"],
        darkcolor=palette["danger_soft"],
    )
    style.map(
        "Danger.TButton",
        background=[("disabled", "#F1F5F9"), ("active", "#FECACA")],
        foreground=[("disabled", "#94A3B8"), ("!disabled", palette["danger_ink"])],
    )

    style.configure(
        "TSpinbox",
        padding=5,
        fieldbackground=palette["surface_alt"],
        foreground=palette["ink"],
        bordercolor=palette["line"],
        arrowsize=12,
    )
    style.configure(
        "TCombobox",
        padding=5,
        fieldbackground=palette["surface_alt"],
        foreground=palette["ink"],
        bordercolor=palette["line"],
    )
    style.configure(
        "TEntry",
        padding=5,
        fieldbackground=palette["surface_alt"],
        foreground=palette["ink"],
        bordercolor=palette["line"],
    )

    style.configure(
        "Treeview",
        rowheight=32,
        font=("Segoe UI", 9),
        background=palette["surface"],
        fieldbackground=palette["surface"],
        foreground=palette["ink"],
        bordercolor=palette["line"],
        lightcolor=palette["surface"],
        darkcolor=palette["surface"],
    )
    style.map(
        "Treeview",
        background=[("selected", palette["select_bg"])],
        foreground=[("selected", palette["ink"])],
    )
    style.configure(
        "Treeview.Heading",
        font=("Segoe UI", 9, "bold"),
        padding=(8, 7),
        background=palette["table_head_bg"],
        foreground=palette["table_head_fg"],
        bordercolor=palette["line"],
        lightcolor=palette["table_head_bg"],
        darkcolor=palette["table_head_bg"],
    )
    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=palette["nav_bg"],
        background=palette["primary"],
        bordercolor=palette["line"],
        lightcolor=palette["primary"],
        darkcolor=palette["primary"],
    )

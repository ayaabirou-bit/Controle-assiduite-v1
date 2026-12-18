"""Tests unitaires et d'intégration pour core, storage et l'interface Tkinter."""
from datetime import datetime
from pathlib import Path
import tempfile
import tkinter as tk
import unittest

import numpy as np
from PIL import Image, ImageDraw

from app import App
from core import FaceDetection, FaceError, Profiles, UNKNOWN, evaluate
from storage import LocalStore, export_npy_library, load_npy_library
from ui_theme import THEMES


def _make_face_image(seed_color, blink_phase=0, shift=0):
    img = Image.new("RGB", (200, 200), (240, 244, 248))
    draw = ImageDraw.Draw(img)
    # Visage centré
    draw.ellipse((45 + shift, 35, 155 + shift, 165), fill=seed_color)
    # Yeux (varient selon blink_phase pour simuler un clignement)
    eye_h = 8 if blink_phase == 0 else 2
    draw.ellipse((68 + shift, 78 - eye_h, 88 + shift, 78 + eye_h), fill=(25, 30, 40))
    draw.ellipse((112 + shift, 78 - eye_h, 132 + shift, 78 + eye_h), fill=(25, 30, 40))
    # Bouche
    draw.arc((80 + shift, 115, 120 + shift, 135), start=0, end=180, fill=(120, 40, 40), width=3)
    return img


class FakeEncoder:
    """Encodeur déterministe rapide pour tester le pipeline sans poids réseau."""

    @staticmethod
    def _vec_from_color(img):
        center = np.asarray(img.crop((70, 85, 130, 120)), dtype=np.float32).mean(axis=(0, 1))
        vec = np.zeros(16, dtype=np.float32)
        vec[:3] = center / 255.0
        vec[3] = 0.25
        return vec

    def crop_with_meta(self, image, max_size=800):
        crop = image.resize((160, 160), Image.Resampling.BILINEAR)
        # Légère variation des repères selon la phase de clignement/posture si présente
        pixels = np.asarray(crop, dtype=np.float32)
        eye_mean = float(pixels[58:72, 50:110].mean()) / 255.0
        landmarks = [
            (0.38, 0.39),
            (0.62, 0.39),
            (0.50, 0.54 + 0.04 * (eye_mean - 0.5)),
            (0.42, 0.69),
            (0.58, 0.69),
        ]
        return FaceDetection(
            crop=crop,
            bbox=(0.22, 0.17, 0.78, 0.83),
            confidence=0.99,
            landmarks=landmarks,
        )

    def crop(self, image):
        return self.crop_with_meta(image).crop

    def encode_batch(self, crops):
        return np.stack([self._vec_from_color(c) for c in crops])

    def encode_crop(self, image):
        return self._vec_from_color(image)

    def encode(self, image):
        return self.encode_crop(self.crop(image))


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.encoder = FakeEncoder()

        # Création dataset synthétique 3 profils (inscription + test)
        colors = {
            "P01": (210, 130, 110),
            "P02": (110, 190, 210),
            "P03": (140, 210, 130),
        }
        for pid, col in colors.items():
            ins = self.root / "Photos_Projet" / pid / "inscription"
            tst = self.root / "Photos_Projet" / pid / "test"
            ins.mkdir(parents=True, exist_ok=True)
            tst.mkdir(parents=True, exist_ok=True)
            for idx in range(3):
                _make_face_image(col, blink_phase=0, shift=idx).save(ins / f"ins_{idx}.png")
            for idx in range(2):
                _make_face_image(col, blink_phase=1, shift=idx + 4).save(tst / f"tst_{idx}.png")

    def tearDown(self):
        self.tmp.cleanup()

    def test_profiles_evaluation_and_exports(self):
        profiles = Profiles(self.root / "Photos_Projet", self.encoder)
        self.assertEqual(profiles.ids, ["P01", "P02", "P03"])
        self.assertEqual(profiles.counts, {"P01": 3, "P02": 3, "P03": 3})

        out_dir = self.root / "eval_out"
        metrics = evaluate(profiles, 0.35, out_dir)
        self.assertEqual(metrics["photos_test"], 6)
        self.assertGreaterEqual(metrics["exactitude"], 0.99)
        self.assertLess(metrics["FAR_identifications"], 0.05)
        self.assertLess(metrics["FRR_rejets"], 0.05)
        self.assertIn("auc", metrics)
        self.assertIn("seuil_optimal", metrics)
        self.assertTrue((out_dir / "matrice_confusion.csv").is_file())
        self.assertTrue((out_dir / "roc.csv").is_file())
        self.assertTrue((out_dir / "roc.svg").is_file())
        self.assertTrue((out_dir / "metriques.json").is_file())

    def test_liveness_blocks_static_and_accepts_blink(self):
        profiles = Profiles(self.root / "Photos_Projet", self.encoder)
        static_img = _make_face_image((210, 130, 110), blink_phase=0)
        with self.assertRaises(FaceError):
            profiles.check_burst([static_img, static_img, static_img], 0.50)

        # Rafale dynamique avec clignement (oeil ouvert -> fermé -> ouvert)
        f1 = _make_face_image((210, 130, 110), blink_phase=0)
        f2 = _make_face_image((210, 130, 110), blink_phase=1)
        f3 = _make_face_image((210, 130, 110), blink_phase=0)
        res = profiles.check_burst([f1, f2, f3], 0.50)
        self.assertEqual(res.person, "P01")
        self.assertGreater(res.liveness_score, 0.1)

    def test_storage_sqlite_and_npy_roundtrip_and_purge(self):
        profiles = Profiles(self.root / "Photos_Projet", self.encoder)
        store = LocalStore(self.root / "test.db")
        store.save_profiles(profiles)

        rows, hashes = store.load_profile_rows()
        self.assertEqual(len(rows), 3)
        restored = Profiles.from_records(rows, hash_owners=hashes, encoder=self.encoder)
        self.assertEqual(restored.ids, profiles.ids)
        np.testing.assert_allclose(restored.matrix, profiles.matrix, atol=1e-5)

        store.set_consent("P01", False)
        rows2, _ = store.load_profile_rows()
        p01_row = next(r for r in rows2 if r["id"] == "P01")
        self.assertFalse(p01_row["consent_signed"])

        npy_dir = self.root / "npy_export"
        export_npy_library(profiles, npy_dir)
        matrix, meta = load_npy_library(npy_dir)
        self.assertEqual(meta["ids"], ["P01", "P02", "P03"])
        self.assertEqual(matrix.shape[0], 3)

        store.log_trial("Usurpation : Photo imprimée", "P01", UNKNOWN, False, 0.05, None, 0.42)
        trials = store.list_trials()
        self.assertEqual(len(trials), 1)
        self.assertEqual(trials[0]["blocked"], 1)

        store.save_session(
            "20261201_120000",
            "Test Cours",
            datetime.now(),
            0.50,
            "",
            [{"person": "P01", "status": "Présent", "time": "12:00:01", "source": "Webcam", "distance": 0.1, "latency": 0.4}],
        )
        self.assertEqual(len(store.list_sessions()), 1)

        store.purge_all()
        rows_after, _ = store.load_profile_rows()
        self.assertEqual(rows_after, [])
        self.assertEqual(store.list_trials(), [])
        self.assertEqual(store.list_sessions(), [])

    def test_ui_smoke_all_themes_and_tabs(self):
        tk_root = tk.Tk()
        tk_root.withdraw()
        try:
            app = App(tk_root)
            app.store = LocalStore(self.root / "ui.db")
            profiles = Profiles(self.root / "Photos_Projet", self.encoder)
            app.store.save_profiles(profiles)
            app.set_profiles(profiles, from_cache=False)

            metrics = evaluate(profiles, 0.50, self.root / "ui_eval")
            app.metrics = metrics
            app.render_metrics_views()

            for theme in THEMES:
                app.theme_name.set(theme)
                app.palette_set(theme)
                for tab in ("live", "eval", "protocol", "profiles"):
                    app.switch_tab(tab)
                    tk_root.update_idletasks()
            app.close()
        finally:
            try:
                tk_root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    unittest.main()

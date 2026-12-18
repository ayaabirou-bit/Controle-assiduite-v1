"""Inscription, reconnaissance, vivacité anti-usurpation et évaluation locales."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
UNKNOWN = "Non reconnu"


class FaceError(ValueError):
    """Erreur biométrique avec métadonnées optionnelles pour la télémétrie."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


@dataclass
class FaceDetection:
    crop: Image.Image
    bbox: tuple[float, float, float, float]  # normalisé (x1, y1, x2, y2) dans [0, 1]
    confidence: float
    landmarks: list[tuple[float, float]]  # 5 points normalisés


@dataclass
class BurstResult:
    person: str
    distance: float
    confidence: float
    duration_s: float
    liveness_score: float
    motion: float
    eye_motion: float
    parallax: float
    detection: FaceDetection


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_paths(folder):
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def unit(vector):
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise FaceError("Représentation faciale invalide.")
    return arr / norm


def _eye_mouth_activity(gray_crops):
    """Mesure le mouvement local yeux/bouche vs bordure et la dynamique globale."""
    eye_diffs = []
    mouth_diffs = []
    border_diffs = []
    full_diffs = []
    for a, b in zip(gray_crops, gray_crops[1:]):
        diff = np.abs(a - b)
        full_diffs.append(float(np.mean(diff)))
        # Bande yeux (y: 38..80, x: 24..136) et bouche (y: 102..142, x: 40..120)
        eye_diffs.append(float(np.mean(diff[38:80, 24:136])))
        mouth_diffs.append(float(np.mean(diff[102:142, 40:120])))
        # Périphérie (haut / bords) sensible au déplacement global d'un support rigide
        top_band = np.mean(diff[:20, :])
        side_band = np.mean(diff[:, :14]) + np.mean(diff[:, -14:])
        border_diffs.append(float((top_band + side_band) / 3.0))
    return (
        max(full_diffs),
        max(eye_diffs),
        max(mouth_diffs),
        max(border_diffs),
    )


def _landmark_parallax(detections):
    """Mesure la variation géométrique non-rigide (nez/bouche vs axe des yeux)."""
    normalized_shapes = []
    for det in detections:
        pts = np.asarray(det.landmarks, dtype=np.float32)  # (5, 2)
        left_eye, right_eye = pts[0], pts[1]
        eye_vec = right_eye - left_eye
        eye_dist = float(np.hypot(eye_vec[0], eye_vec[1]))
        if eye_dist <= 1e-6:
            continue
        mid_eye = 0.5 * (left_eye + right_eye)
        angle = float(np.arctan2(eye_vec[1], eye_vec[0]))
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        # Normaliser nez + coins bouche dans le repère des yeux
        rel = ((pts[2:] - mid_eye) @ rot.T) / eye_dist
        normalized_shapes.append(rel.flatten())
    if len(normalized_shapes) < 2:
        return 0.0
    deltas = [
        float(np.mean(np.abs(a - b)))
        for a, b in zip(normalized_shapes, normalized_shapes[1:])
    ]
    return max(deltas)


class FaceNet:
    """MTCNN, alignement par les yeux, puis FaceNet préentraîné."""

    def __init__(self):
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        self.torch = torch
        self.detector = MTCNN(keep_all=True, min_face_size=35, device="cpu")
        self.model = InceptionResnetV1(pretrained="vggface2").eval()

    def crop_with_meta(self, image, max_size=800):
        work = image.copy()
        work.thumbnail((max_size, max_size))
        w, h = work.size
        boxes, probabilities, landmarks = self.detector.detect(work, landmarks=True)
        if boxes is None:
            raise FaceError("Aucun visage détecté.")
        if len(boxes) != 1:
            raise FaceError("Placez un seul visage devant la caméra.")
        prob = float(probabilities[0])
        if prob < 0.90:
            raise FaceError("Visage peu visible. Ajustez l’éclairage et la distance.")
        pts = landmarks[0]
        left, right = pts[:2]
        dx, dy = right - left
        distance = float(np.hypot(dx, dy))
        if not np.isfinite(distance) or distance < 8:
            raise FaceError("Visage trop éloigné ou mal orienté.")
        # Transformation inverse : place les yeux à (50, 60) et (110, 60).
        a, b = dx / 60, dy / 60
        x, y = left
        crop = work.transform(
            (160, 160),
            Image.Transform.AFFINE,
            (a, -b, x - 50 * a + 60 * b, b, a, y - 50 * b - 60 * a),
            Image.Resampling.BILINEAR,
        )
        bx1, by1, bx2, by2 = boxes[0]
        norm_box = (
            float(np.clip(bx1 / w, 0.0, 1.0)),
            float(np.clip(by1 / h, 0.0, 1.0)),
            float(np.clip(bx2 / w, 0.0, 1.0)),
            float(np.clip(by2 / h, 0.0, 1.0)),
        )
        norm_pts = [
            (float(np.clip(px / w, 0.0, 1.0)), float(np.clip(py / h, 0.0, 1.0)))
            for px, py in pts
        ]
        return FaceDetection(crop=crop, bbox=norm_box, confidence=prob, landmarks=norm_pts)

    def crop(self, image):
        return self.crop_with_meta(image, max_size=800).crop

    def track_face(self, image, max_size=480):
        """Détection légère pour l'affichage temps réel du cadre et des points clés."""
        work = image.copy()
        work.thumbnail((max_size, max_size))
        w, h = work.size
        boxes, probabilities, landmarks = self.detector.detect(work, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return None
        # Retourne le visage principal (plus grande confiance/surface)
        idx = int(np.argmax(probabilities))
        prob = float(probabilities[idx])
        if prob < 0.80:
            return None
        bx1, by1, bx2, by2 = boxes[idx]
        pts = landmarks[idx]
        return {
            "count": int(len(boxes)),
            "confidence": prob,
            "bbox": (
                float(np.clip(bx1 / w, 0.0, 1.0)),
                float(np.clip(by1 / h, 0.0, 1.0)),
                float(np.clip(bx2 / w, 0.0, 1.0)),
                float(np.clip(by2 / h, 0.0, 1.0)),
            ),
            "landmarks": [
                (float(np.clip(px / w, 0.0, 1.0)), float(np.clip(py / h, 0.0, 1.0)))
                for px, py in pts
            ],
        }

    def encode_batch(self, crops):
        if not crops:
            return np.empty((0, 512), dtype=np.float32)
        tensors = []
        for img in crops:
            pixels = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)
            tensors.append((pixels - 127.5) / 128.0)
        batch = self.torch.from_numpy(np.stack(tensors))
        with self.torch.inference_mode():
            return self.model(batch).numpy()

    def encode_crop(self, image):
        return self.encode_batch([image])[0]

    def encode(self, image):
        return self.encode_crop(self.crop(image))


def image_digest(image):
    digest = hashlib.sha256()
    digest.update(str(image.size).encode("ascii"))
    digest.update(image.tobytes())
    return digest.digest()


class Profiles:
    """Bibliothèque locale d'embeddings moyens et moteur de correspondance/vivacité."""

    def __init__(self, root, encoder, progress_callback=None):
        self.root = Path(root).resolve()
        if self.root.name.casefold() == "inscription" and (self.root.parent / "inscription").is_dir():
            self.root = self.root.parent
        if (self.root / "inscription").is_dir():
            people = [self.root]
            self.root = self.root.parent
        else:
            people = sorted(self.root.iterdir())
        self.encoder = encoder
        self.ids = []
        self.counts = {}
        self.consistency = {}
        self.hash_owners = {}
        self.enrollment_hashes = set()
        self.issues = []
        vectors = []

        valid_people = [p for p in people if p.is_dir() and (p / "inscription").is_dir()]
        total_people = max(1, len(valid_people))

        for p_idx, person in enumerate(valid_people):
            enrollment = person / "inscription"
            if person.name == UNKNOWN or person.name.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
                raise ValueError(f"Identifiant de dossier invalide : {person.name!r}")
            if progress_callback:
                progress_callback(p_idx, total_people, f"Traitement de {person.name}…")
            samples = []
            for path in image_paths(enrollment):
                try:
                    image = read_image(path)
                    digest = image_digest(image)
                    vector = unit(encoder.encode(image))
                except (OSError, FaceError) as error:
                    self.issues.append(f"{person.name}/{path.name} : {error}")
                    continue
                owner = self.hash_owners.get(digest)
                if owner and owner != person.name:
                    raise ValueError(f"Photo identique dans les dossiers {owner} et {person.name}.")
                if owner:
                    self.issues.append(f"{person.name}/{path.name} : doublon ignoré.")
                    continue
                self.hash_owners[digest] = person.name
                self.enrollment_hashes.add(digest)
                samples.append(vector)
            if not samples:
                raise ValueError(f"Aucune photo d’inscription exploitable pour {person.name}.")
            mean_vec = unit(np.mean(samples, axis=0))
            intra_sim = float(np.mean([float(np.dot(s, mean_vec)) for s in samples]))
            self.ids.append(person.name)
            self.counts[person.name] = len(samples)
            self.consistency[person.name] = intra_sim
            vectors.append(mean_vec)
        if not self.ids:
            raise ValueError(
                "Sélectionnez Photos_Projet ou le dossier d’une personne qui contient « inscription »."
            )
        self.matrix = np.stack(vectors).astype(np.float32)
        if progress_callback:
            progress_callback(total_people, total_people, "Profils prêts.")

    @classmethod
    def from_records(cls, records, hash_owners=None, encoder=None):
        """Reconstruit Profiles depuis SQLite ou .npy sans réencoder les photos."""
        if not records:
            raise ValueError("Aucun profil enregistré dans la bibliothèque locale.")
        obj = cls.__new__(cls)
        obj.root = Path(records[0].get("source_root") or ".")
        obj.encoder = encoder
        obj.ids = [rec["id"] for rec in records]
        obj.counts = {rec["id"]: int(rec["sample_count"]) for rec in records}
        obj.consistency = {rec["id"]: float(rec.get("consistency", 1.0)) for rec in records}
        obj.hash_owners = dict(hash_owners or {})
        obj.enrollment_hashes = set(obj.hash_owners.keys())
        obj.issues = []
        obj.matrix = np.stack([unit(rec["vector"]) for rec in records]).astype(np.float32)
        return obj

    def distances(self, vector):
        return np.clip(1.0 - self.matrix @ unit(vector), 0.0, 2.0)

    def match(self, vector, threshold):
        distances = self.distances(vector)
        index = int(np.argmin(distances))
        score = float(distances[index])
        return (self.ids[index] if score <= threshold else UNKNOWN), score

    def assess_liveness(self, detections):
        """Évalue la vivacité sur 3 visages alignés (mouvement local yeux/bouche + parallaxe)."""
        gray = [np.asarray(det.crop.convert("L"), dtype=np.float32) for det in detections]
        full_motion, eye_motion, mouth_motion, border_motion = _eye_mouth_activity(gray)
        parallax = _landmark_parallax(detections)

        local_facial = max(eye_motion, mouth_motion)
        # Score normalisé [0..1] combinant dynamique faciale interne, mouvement global et parallaxe 3D
        liveness_score = float(
            np.clip(
                0.45 * (local_facial / 4.5)
                + 0.35 * (full_motion / 4.0)
                + 0.20 * (parallax / 0.03),
                0.0,
                1.0,
            )
        )

        metrics = {
            "motion": full_motion,
            "eye_motion": eye_motion,
            "mouth_motion": mouth_motion,
            "border_motion": border_motion,
            "parallax": parallax,
            "liveness_score": liveness_score,
        }

        # Rejet photo immobile ou mouvement quasi-nul
        if full_motion < 2.5 and local_facial < 2.6:
            raise FaceError(
                "Mouvement insuffisant (anti-usurpation). Clignez des yeux ou bougez la tête.",
                details=metrics,
            )

        # Rejet d'une photo imprimée/téléphone déplacée rigidement (bordure bouge sans micro-expression ni parallaxe)
        if border_motion > 4.0 and local_facial < 2.8 and parallax < 0.012:
            raise FaceError(
                "Support rigide suspecté (photo/écran). Clignez des yeux face à la caméra.",
                details=metrics,
            )

        return metrics

    def check_burst(self, images, threshold):
        if len(images) != 3:
            raise ValueError("Trois images consécutives sont nécessaires.")
        start = perf_counter()
        if hasattr(self.encoder, "crop_with_meta"):
            detections = [self.encoder.crop_with_meta(img, max_size=640) for img in images]
        else:
            crops = [self.encoder.crop(img) for img in images]
            detections = [
                FaceDetection(
                    crop=c,
                    bbox=(0.25, 0.20, 0.75, 0.80),
                    confidence=0.99,
                    landmarks=[(0.4, 0.4), (0.6, 0.4), (0.5, 0.55), (0.42, 0.7), (0.58, 0.7)],
                )
                for c in crops
            ]

        liveness = self.assess_liveness(detections)
        crops = [det.crop for det in detections]
        if hasattr(self.encoder, "encode_batch"):
            embeddings = self.encoder.encode_batch(crops)
        else:
            embeddings = [self.encoder.encode_crop(c) for c in crops]

        matches = [self.match(vec, threshold) for vec in embeddings]
        labels = {label for label, _ in matches}
        duration = perf_counter() - start
        if len(labels) != 1:
            raise FaceError(
                "Identification instable entre les 3 images. Restez face à la caméra.",
                details={**liveness, "latency_s": duration, "predicted": UNKNOWN},
            )
        person = matches[-1][0]
        worst_dist = max(score for _, score in matches)
        confidence = float(np.clip(1.0 - (worst_dist / max(threshold * 1.4, 0.7)), 0.0, 1.0))
        if person == UNKNOWN:
            raise FaceError(
                f"Visage non reconnu (distance {worst_dist:.3f} > seuil {threshold:.2f}).",
                details={
                    **liveness,
                    "latency_s": duration,
                    "distance": worst_dist,
                    "predicted": UNKNOWN,
                },
            )
        return BurstResult(
            person=person,
            distance=worst_dist,
            confidence=confidence,
            duration_s=duration,
            liveness_score=liveness["liveness_score"],
            motion=liveness["motion"],
            eye_motion=liveness["eye_motion"],
            parallax=liveness["parallax"],
            detection=detections[-1],
        )


def _render_roc_svg(roc, mode, auc, optimal_threshold):
    points = " ".join(f"{66 + 410 * far:.1f},{272 - 220 * tpr:.1f}" for _, far, tpr in roc)
    opt_pt = min(roc, key=lambda item: abs(item[0] - optimal_threshold))
    ox, oy = 66 + 410 * opt_pt[1], 272 - 220 * opt_pt[2]
    grid = []
    for tick in (0.2, 0.4, 0.6, 0.8, 1.0):
        gx = 66 + 410 * tick
        gy = 272 - 220 * tick
        grid.append(f'<line x1="{gx:.1f}" y1="52" x2="{gx:.1f}" y2="272" stroke="#E2E8F0" stroke-width="1"/>')
        grid.append(f'<line x1="66" y1="{gy:.1f}" x2="476" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 340">'
        '<rect width="520" height="340" rx="12" fill="#FFFFFF"/>'
        + "".join(grid)
        + '<g font-family="Segoe UI, sans-serif" font-size="12" fill="#1E293B">'
        + f'<text x="66" y="28" font-size="14" font-weight="bold">Courbe ROC — {mode} (AUC = {auc:.3f} · Seuil opt. = {optimal_threshold:.2f})</text>'
        + '<text x="195" y="318" fill="#475569">Taux de faux positifs (FAR)</text>'
        + '<text transform="translate(22 215) rotate(-90)" fill="#475569">Taux de vrais positifs (TPR)</text>'
        + '<text x="46" y="276">0</text><text x="46" y="57">1</text><text x="472" y="292">1</text>'
        + '</g>'
        + '<path d="M66 52V272H476" fill="none" stroke="#334155" stroke-width="1.5"/>'
        + '<path d="M66 272L476 52" stroke="#94A3B8" stroke-dasharray="5 5"/>'
        + f'<polyline points="{points}" fill="none" stroke="#2563EB" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        + "".join(
            f'<circle cx="{66 + 410 * far:.1f}" cy="{272 - 220 * tpr:.1f}" r="2.2" fill="#2563EB"/>'
            for _, far, tpr in roc
        )
        + f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.5" fill="#10B981" stroke="#FFFFFF" stroke-width="2"/>'
        + "</svg>"
    )


def evaluate(profiles, threshold, destination):
    """Jeu de test indépendant, matrice de confusion, FAR/FRR, AUC et courbe ROC."""
    folder = Path(destination)
    seen = set()
    observations = []
    labels = [*profiles.ids, UNKNOWN]
    matrix = {label: dict.fromkeys(labels, 0) for label in profiles.ids}
    counts = dict.fromkeys(profiles.ids, 0)
    detection_failures = 0
    skipped = []
    for actual in profiles.ids:
        test_dir = profiles.root / actual / "test"
        if not test_dir.is_dir():
            continue
        for path in image_paths(test_dir):
            start = perf_counter()
            try:
                image = read_image(path)
            except OSError:
                skipped.append(f"{actual}/{path.name} : image illisible.")
                continue
            digest = image_digest(image)
            if digest in profiles.enrollment_hashes:
                raise ValueError(f"{actual}/{path.name} figure aussi parmi les photos d’inscription.")
            if digest in seen:
                raise ValueError(f"Photo de test en double : {actual}/{path.name}.")
            seen.add(digest)
            try:
                distances = profiles.distances(profiles.encoder.encode(image))
            except FaceError:
                distances = np.full(len(profiles.ids), np.inf)
                detection_failures += 1
            index = int(np.argmin(distances))
            predicted = profiles.ids[index] if distances[index] <= threshold else UNKNOWN
            matrix[actual][predicted] += 1
            counts[actual] += 1
            observations.append((profiles.ids.index(actual), distances, predicted, perf_counter() - start))
    if not observations:
        raise ValueError("Aucune photo trouvée dans les sous-dossiers test.")

    total = len(observations)
    correct = sum(matrix[label][label] for label in profiles.ids)
    rejected = sum(row[UNKNOWN] for row in matrix.values())
    accuracy = correct / total
    far_id = (total - correct - rejected) / total
    frr_id = rejected / total
    avg_time = sum(item[3] for item in observations) / total

    roc = []
    auc = 0.0
    optimal_threshold = threshold
    if len(profiles.ids) > 1:
        dist_mat = np.stack([item[1] for item in observations])
        true_pairs = np.arange(len(profiles.ids)) == np.array([item[0] for item in observations])[:, None]
        for cutoff in sorted(set(np.round(np.linspace(0.3, 0.8, 51), 2)) | {round(float(threshold), 2)}):
            accepted = dist_mat <= cutoff
            far_val = float(np.mean(accepted[~true_pairs]))
            tpr_val = float(np.mean(accepted[true_pairs]))
            roc.append((float(cutoff), far_val, tpr_val))
        # Tri par FAR croissant pour calcul AUC trapézoïdal
        sorted_roc = sorted(roc, key=lambda pt: (pt[1], pt[2]))
        fars = [0.0] + [pt[1] for pt in sorted_roc] + [1.0]
        tprs = [0.0] + [pt[2] for pt in sorted_roc] + [1.0]
        auc = float(np.trapezoid(tprs, fars) if hasattr(np, "trapezoid") else np.trapz(tprs, fars))
        # Seuil optimal selon indice de Youden (TPR - FAR)
        best_pt = max(roc, key=lambda pt: (pt[2] - pt[1], -abs(pt[0] - 0.5)))
        optimal_threshold = float(best_pt[0])

    per_profile = {}
    for actual in profiles.ids:
        n = counts[actual]
        per_profile[actual] = (matrix[actual][actual] / n) if n else 0.0

    metrics = {
        "mode": "FaceNet",
        "seuil": float(threshold),
        "seuil_optimal": optimal_threshold,
        "auc": auc,
        "photos_test": total,
        "photos_par_profil": counts,
        "exactitude": accuracy,
        "exactitude_par_profil": per_profile,
        "FAR_identifications": far_id,
        "FRR_rejets": frr_id,
        "echecs_detection": detection_failures,
        "temps_moyen_image_s": avg_time,
        "cibles": {
            "exactitude_ok": accuracy >= 0.90,
            "far_ok": far_id < 0.05,
            "frr_ok": frr_id < 0.05,
            "temps_ok": avg_time < 2.0,
        },
        "labels": labels,
        "matrice": matrix,
        "roc": roc,
        "images_illisibles": skipped,
    }

    folder.mkdir(parents=True, exist_ok=True)
    write_csv(
        folder / "matrice_confusion.csv",
        ["Profil réel", *labels],
        ([actual, *(row[label] for label in labels)] for actual, row in matrix.items()),
    )
    write_csv(
        folder / "roc.csv",
        ["Seuil", "Faux positifs par paire", "Vrais positifs par paire"],
        roc,
    )
    if roc:
        (folder / "roc.svg").write_text(
            _render_roc_svg(roc, metrics["mode"], auc, optimal_threshold),
            encoding="utf-8",
        )
    # Sauvegarde JSON allégée sans dupliquer les gros tableaux si besoin, mais tout est utile
    (folder / "metriques.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)

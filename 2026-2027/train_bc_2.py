
from pathlib import Path
import csv
import time
import random

import cv2
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import SteeringDataset
from model import SmallCNN
from config import DEVICE, BATCH_SIZE, LR


# ============================================================
# 1. DIRECTORY SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATASET_DIR = r"C:\Users\nikpa\PycharmProjects\tello_line_following\data\session_2025-10-22_12-28-27_good"

RESULTS_DIR = r"C:\Users\nikpa\PycharmProjects\tello_line_following\results 2"

OUTPUT = Path(RESULTS_DIR)

MODEL_DIR = OUTPUT / "models"
PLOTS_DIR = OUTPUT / "plots"
CSV_DIR = OUTPUT / "csv"
IMAGES_DIR = OUTPUT / "test_images"
VIDEO_DIR = OUTPUT / "videos"


# ============================================================
# 2. DATASET SETTINGS
# ============================================================

TRAIN_SIZE = 4500
VAL_SIZE = 2000

RANDOM_SEED = 42

NUM_WORKERS = 0

# Sequential split for consecutive video frames.
SHUFFLE_DATASET = False


# ============================================================
# 3. TRAINING SETTINGS
# ============================================================

EPOCHS = 150

CLASS_THRESH = 0.15

ENABLE_AUGMENTATION = True

FLIP_PROBABILITY = 0.50

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 10

MIN_LR = 1e-7


# ============================================================
# 4. COMPUTER VISION SETTINGS
# ============================================================

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

ROI_START = 0.30

DARK_THRESHOLD = 100

ADAPTIVE_BLOCK_SIZE = 51
ADAPTIVE_C = 12

NUM_WINDOWS = 12

WINDOW_MARGIN = 55
MIN_PIXELS = 12

MIN_LANE_WIDTH = 70
MAX_LANE_WIDTH = 580

MIN_FIT_POINTS = 60

POLYNOMIAL_DEGREE = 2

MAX_POSITION_CHANGE = 100

SMOOTHING_ALPHA = 0.35

MAX_LOST_FRAMES = 5

MIN_CONFIDENCE = 0.35

SAVE_VIDEO = True

# Playback FPS, not measured camera FPS.
VIDEO_FPS = 15


# ============================================================
# 5. INITIALIZATION
# ============================================================

def initialize():

    random.seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(RANDOM_SEED)

    for folder in [
        OUTPUT,
        MODEL_DIR,
        PLOTS_DIR,
        CSV_DIR,
        IMAGES_DIR,
        VIDEO_DIR
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 6. CSV EXPORT
# ============================================================

def save_csv(path, records):

    if not records:
        return

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()

        writer.writerows(records)


# ============================================================
# 7. STEERING CLASSIFICATION
# ============================================================

def to_classes(values):

    return torch.where(
        values < -CLASS_THRESH,
        0,
        torch.where(
            values > CLASS_THRESH,
            2,
            1
        )
    ).long()


def steering_name(value):

    if value < -CLASS_THRESH:
        return "LEFT"

    if value > CLASS_THRESH:
        return "RIGHT"

    return "STRAIGHT"


# ============================================================
# 8. DATA AUGMENTATION
# ============================================================

class AugmentedDataset(Dataset):

    def __init__(self, dataset):

        self.dataset = dataset

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        image, steering = self.dataset[index]

        image = image.clone().float()

        steering = torch.as_tensor(
            steering,
            dtype=torch.float32
        ).clone()

        if not ENABLE_AUGMENTATION:

            return image, steering

        # Horizontal flip.
        # Assumes CHW image tensor and signed steering.

        if random.random() < FLIP_PROBABILITY:

            image = torch.flip(
                image,
                dims=[-1]
            )

            steering = -steering

        # Contrast augmentation.
        # Applied in the existing tensor domain.

        if random.random() < 0.35:

            factor = random.uniform(
                0.85,
                1.15
            )

            mean = image.mean(
                dim=(-2, -1),
                keepdim=True
            )

            image = (
                image - mean
            ) * factor + mean

        # Gaussian noise augmentation.

        if random.random() < 0.20:

            scale = image.std().clamp(
                min=1e-6
            )

            noise = (
                torch.randn_like(image)
                * scale
                * random.uniform(0.005, 0.025)
            )

            image = image + noise

        return image, steering


# ============================================================
# 9. LOAD AND SPLIT DATASET
# ============================================================

def load_dataset():

    dataset_path = Path(DATASET_DIR)

    csv_path = dataset_path / "labels.csv"

    images_path = dataset_path / "images"

    if not csv_path.is_file():

        raise FileNotFoundError(
            f"Missing labels.csv: {csv_path}"
        )

    if not images_path.is_dir():

        raise FileNotFoundError(
            f"Missing images directory: {images_path}"
        )

    dataset = SteeringDataset(csv_path)

    total = len(dataset)

    if total <= TRAIN_SIZE + VAL_SIZE:

        raise ValueError(
            f"Not enough samples. "
            f"Loaded {total}, but more than "
            f"{TRAIN_SIZE + VAL_SIZE} are required."
        )

    # Diagnostic image and CSV counts.

    extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp"
    }

    image_count = sum(
        1 for path in images_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    )

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        csv_count = sum(
            1 for _ in csv.DictReader(file)
        )

    print("\n" + "=" * 65)
    print("DATASET DIAGNOSTICS")
    print("=" * 65)

    print(f"Image files:     {image_count}")
    print(f"CSV records:     {csv_count}")
    print(f"Loaded samples:  {total}")

    return dataset


def split_dataset(dataset):

    total = len(dataset)

    if SHUFFLE_DATASET:

        generator = torch.Generator()

        generator.manual_seed(RANDOM_SEED)

        indices = torch.randperm(
            total,
            generator=generator
        ).tolist()

    else:

        indices = list(range(total))

    train_indices = indices[:TRAIN_SIZE]

    val_indices = indices[
        TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE
    ]

    test_indices = indices[
        TRAIN_SIZE + VAL_SIZE:
    ]

    train_set = Subset(
        dataset,
        train_indices
    )

    val_set = Subset(
        dataset,
        val_indices
    )

    test_set = Subset(
        dataset,
        test_indices
    )

    records = []

    for name, split_indices in [
        ("training", train_indices),
        ("validation", val_indices),
        ("testing", test_indices)
    ]:

        for index in split_indices:

            records.append({
                "dataset_index": index,
                "split": name
            })

    save_csv(
        CSV_DIR / "dataset_split.csv",
        records
    )

    print("\n" + "=" * 65)
    print("DATASET DISTRIBUTION")
    print("=" * 65)

    print(f"Total:       {total}")
    print(f"Training:    {len(train_set)}")
    print(f"Validation:  {len(val_set)}")
    print(f"Testing:     {len(test_set)}")

    return train_set, val_set, test_set


# ============================================================
# 10. TRAINING AND EVALUATION
# ============================================================

def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None

    model.train(training)

    loss_function = nn.SmoothL1Loss()

    total_loss = 0.0
    total_abs_error = 0.0
    total_sq_error = 0.0
    total_samples = 0

    matrix = np.zeros(
        (3, 3),
        dtype=np.int64
    )

    with torch.set_grad_enabled(training):

        for images, steering in loader:

            images = images.to(DEVICE)

            steering = steering.to(
                DEVICE
            ).float().reshape(-1)

            if training:

                optimizer.zero_grad()

            predictions = model(
                images
            ).reshape(-1)

            if predictions.shape != steering.shape:

                raise ValueError(
                    "Model output shape mismatch."
                )

            loss = loss_function(
                predictions,
                steering
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

            count = steering.numel()

            errors = (
                predictions.detach() - steering
            )

            total_loss += loss.item() * count

            total_abs_error += (
                errors.abs().sum().item()
            )

            total_sq_error += (
                errors.square().sum().item()
            )

            total_samples += count

            actual_classes = to_classes(
                steering
            ).cpu().numpy()

            predicted_classes = to_classes(
                predictions.detach()
            ).cpu().numpy()

            np.add.at(
                matrix,
                (
                    actual_classes,
                    predicted_classes
                ),
                1
            )

    if total_samples == 0:

        raise ValueError("Empty DataLoader.")

    mse = total_sq_error / total_samples

    metrics = {
        "loss": total_loss / total_samples,
        "mae": total_abs_error / total_samples,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "accuracy": matrix.trace() / total_samples
    }

    return metrics, matrix


# ============================================================
# 11. TENSOR TO IMAGE
# ============================================================

def tensor_to_image(tensor):

    image = tensor.detach().cpu().float().numpy()

    if image.ndim == 3:

        if image.shape[0] in (1, 3):

            image = image.transpose(
                1, 2, 0
            )

    if image.min() < 0 or image.max() > 1:

        if (
            image.min() >= 0
            and 5 < image.max() <= 255
        ):

            image = image / 255.0

        else:

            image = (
                image - image.min()
            ) / max(
                float(
                    image.max() - image.min()
                ),
                1e-8
            )

    image = np.uint8(
        np.clip(image, 0, 1) * 255
    )

    if image.ndim == 2:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

    elif image.shape[-1] == 1:

        image = cv2.cvtColor(
            image.squeeze(),
            cv2.COLOR_GRAY2BGR
        )

    else:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

    return cv2.resize(
        image,
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )


# ============================================================
# 12. TEMPORAL LANE TRACKER
# ============================================================

class LaneTracker:

    def __init__(self):

        self.reset()

    def reset(self):

        self.left_fit = None
        self.right_fit = None

        self.left_lost = 0
        self.right_lost = 0

        self.left_confidence = 0.0
        self.right_confidence = 0.0

        self.previous_width = None

        self.previous_center = None

        self.roi_y = int(
            IMAGE_HEIGHT * ROI_START
        )

        self.roi_height = (
            IMAGE_HEIGHT - self.roi_y
        )

        self.plot_y = np.linspace(
            0,
            self.roi_height - 1,
            self.roi_height
        )

        self.check_y = np.linspace(
            self.roi_height * 0.25,
            self.roi_height - 1,
            12
        )

    # --------------------------------------------------------
    # Image preprocessing
    # --------------------------------------------------------

    def preprocess(self, image):

        roi = image[
            self.roi_y:, :
        ]

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        blurred = cv2.GaussianBlur(
            enhanced,
            (5, 5),
            0
        )

        adaptive = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            ADAPTIVE_BLOCK_SIZE,
            ADAPTIVE_C
        )

        _, dark = cv2.threshold(
            gray,
            DARK_THRESHOLD,
            255,
            cv2.THRESH_BINARY_INV
        )

        binary = cv2.bitwise_and(
            adaptive,
            dark
        )

        kernel = np.ones(
            (3, 3),
            dtype=np.uint8
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        return binary

    # --------------------------------------------------------
    # Initial histogram peaks
    # --------------------------------------------------------

    def histogram_peaks(self, binary):

        height, width = binary.shape

        histogram = np.count_nonzero(
            binary[int(height * 0.65):, :],
            axis=0
        ).astype(np.float32)

        histogram = cv2.GaussianBlur(
            histogram.reshape(1, -1),
            (31, 1),
            0
        ).ravel()

        candidates = []

        work = histogram.copy()

        for _ in range(10):

            index = int(np.argmax(work))

            strength = float(work[index])

            if strength < 2:

                break

            candidates.append(
                (index, strength)
            )

            start = max(
                0,
                index - 30
            )

            end = min(
                width,
                index + 31
            )

            work[start:end] = 0

        best_pair = None
        best_score = -np.inf

        for i in range(len(candidates)):

            for j in range(i + 1, len(candidates)):

                x1, s1 = candidates[i]
                x2, s2 = candidates[j]

                left = min(x1, x2)
                right = max(x1, x2)

                lane_width = right - left

                if not (
                    MIN_LANE_WIDTH
                    <= lane_width
                    <= MAX_LANE_WIDTH
                ):

                    continue

                center = (
                    left + right
                ) / 2

                expected_center = (
                    self.previous_center
                    if self.previous_center is not None
                    else width / 2
                )

                score = (
                    s1 + s2
                    - 0.04 * abs(
                        center - expected_center
                    )
                )

                if self.previous_width is not None:

                    score -= (
                        0.08 * abs(
                            lane_width
                            - self.previous_width
                        )
                    )

                if score > best_score:

                    best_score = score

                    best_pair = (
                        left,
                        right
                    )

        return best_pair

    # --------------------------------------------------------
    # Robust polynomial fitting
    # --------------------------------------------------------

    def fit_polynomial(self, x, y):

        if len(x) < MIN_FIT_POINTS:

            return None, 0.0

        if np.ptp(y) < self.roi_height * 0.30:

            return None, 0.0

        x = np.asarray(
            x,
            dtype=np.float64
        )

        y = np.asarray(
            y,
            dtype=np.float64
        )

        for _ in range(3):

            if len(x) < MIN_FIT_POINTS:

                return None, 0.0

            fit = np.polyfit(
                y,
                x,
                POLYNOMIAL_DEGREE
            )

            residuals = np.abs(
                x - np.polyval(fit, y)
            )

            threshold = max(
                8.0,
                2.5 * np.median(residuals)
            )

            valid = residuals <= threshold

            x = x[valid]
            y = y[valid]

        if len(x) < MIN_FIT_POINTS:

            return None, 0.0

        if np.ptp(y) < self.roi_height * 0.30:

            return None, 0.0

        fit = np.polyfit(
            y,
            x,
            POLYNOMIAL_DEGREE
        )

        residuals = np.abs(
            x - np.polyval(fit, y)
        )

        coverage = min(
            1.0,
            np.ptp(y) / self.roi_height
        )

        support = min(
            1.0,
            len(x) / 300.0
        )

        quality = float(
            np.exp(
                -np.mean(residuals) / 15.0
            )
        )

        confidence = (
            0.45 * coverage
            + 0.25 * support
            + 0.30 * quality
        )

        if confidence < MIN_CONFIDENCE:

            return None, confidence

        return fit, float(confidence)

    # --------------------------------------------------------
    # Sliding windows
    # --------------------------------------------------------

    def sliding_windows(
        self,
        binary,
        left_base,
        right_base
    ):

        height, width = binary.shape

        nonzero_y, nonzero_x = binary.nonzero()

        window_height = max(
            1,
            height // NUM_WINDOWS
        )

        left_current = float(left_base)

        right_current = float(right_base)

        left_indices = []
        right_indices = []

        for window in range(NUM_WINDOWS):

            y_low = max(
                0,
                height - (window + 1) * window_height
            )

            y_high = (
                height - window * window_height
            )

            if window == NUM_WINDOWS - 1:

                y_low = 0

            in_row = (
                (nonzero_y >= y_low)
                & (nonzero_y < y_high)
            )

            left_distance = np.abs(
                nonzero_x - left_current
            )

            right_distance = np.abs(
                nonzero_x - right_current
            )

            # Each pixel can belong to only one lane.

            left_good = np.flatnonzero(
                in_row
                & (left_distance < WINDOW_MARGIN)
                & (left_distance <= right_distance)
            )

            right_good = np.flatnonzero(
                in_row
                & (right_distance < WINDOW_MARGIN)
                & (right_distance < left_distance)
            )

            left_indices.append(left_good)

            right_indices.append(right_good)

            if len(left_good) >= MIN_PIXELS:

                left_current = float(
                    np.median(
                        nonzero_x[left_good]
                    )
                )

            if len(right_good) >= MIN_PIXELS:

                right_current = float(
                    np.median(
                        nonzero_x[right_good]
                    )
                )

        left_indices = np.concatenate(
            left_indices
        )

        right_indices = np.concatenate(
            right_indices
        )

        left_fit, left_conf = self.fit_polynomial(
            nonzero_x[left_indices],
            nonzero_y[left_indices]
        )

        right_fit, right_conf = self.fit_polynomial(
            nonzero_x[right_indices],
            nonzero_y[right_indices]
        )

        return (
            left_fit,
            right_fit,
            left_conf,
            right_conf
        )

    # --------------------------------------------------------
    # Search around previous polynomial curves
    # --------------------------------------------------------

    def search_previous(self, binary):

        y, x = binary.nonzero()

        if self.left_fit is None:

            left_distance = np.full(
                len(x),
                np.inf
            )

        else:

            left_distance = np.abs(
                x - np.polyval(
                    self.left_fit,
                    y
                )
            )

        if self.right_fit is None:

            right_distance = np.full(
                len(x),
                np.inf
            )

        else:

            right_distance = np.abs(
                x - np.polyval(
                    self.right_fit,
                    y
                )
            )

        left_mask = (
            (left_distance < WINDOW_MARGIN)
            & (left_distance <= right_distance)
        )

        right_mask = (
            (right_distance < WINDOW_MARGIN)
            & (right_distance < left_distance)
        )

        left_fit, left_conf = self.fit_polynomial(
            x[left_mask],
            y[left_mask]
        )

        right_fit, right_conf = self.fit_polynomial(
            x[right_mask],
            y[right_mask]
        )

        return (
            left_fit,
            right_fit,
            left_conf,
            right_conf
        )

    # --------------------------------------------------------
    # Geometric validation
    # --------------------------------------------------------

    def valid_pair(self, left, right):

        if left is None or right is None:

            return False

        left_x = np.polyval(
            left,
            self.check_y
        )

        right_x = np.polyval(
            right,
            self.check_y
        )

        widths = right_x - left_x

        if np.any(
            widths < MIN_LANE_WIDTH
        ):

            return False

        if np.any(
            widths > MAX_LANE_WIDTH
        ):

            return False

        if np.any(left_x < -30):

            return False

        if np.any(
            right_x > IMAGE_WIDTH + 30
        ):

            return False

        bottom_width = float(
            widths[-1]
        )

        if self.previous_width is not None:

            change = abs(
                bottom_width
                - self.previous_width
            )

            if change > max(
                80,
                self.previous_width * 0.40
            ):

                return False

        return True

    # --------------------------------------------------------
    # Reject sudden jumps
    # --------------------------------------------------------

    def valid_temporal(self, new_fit, old_fit):

        if new_fit is None:

            return False

        if old_fit is None:

            return True

        new_x = np.polyval(
            new_fit,
            self.check_y
        )

        old_x = np.polyval(
            old_fit,
            self.check_y
        )

        displacement = np.abs(
            new_x - old_x
        )

        return bool(
            np.max(displacement)
            <= MAX_POSITION_CHANGE
        )

    # --------------------------------------------------------
    # Temporal smoothing
    # --------------------------------------------------------

    def smooth(self, new_fit, old_fit):

        if old_fit is None:

            return new_fit.copy()

        return (
            SMOOTHING_ALPHA * new_fit
            + (1.0 - SMOOTHING_ALPHA) * old_fit
        )

    # --------------------------------------------------------
    # Update individual lane
    # --------------------------------------------------------

    def update_lane(
        self,
        new_fit,
        new_conf,
        old_fit,
        old_conf,
        lost_count
    ):

        if new_fit is not None:

            return (
                self.smooth(new_fit, old_fit),
                new_conf,
                0,
                "DETECTED"
            )

        lost_count += 1

        if (
            old_fit is not None
            and lost_count <= MAX_LOST_FRAMES
        ):

            return (
                old_fit,
                old_conf * 0.80,
                lost_count,
                "ESTIMATED"
            )

        return (
            None,
            0.0,
            lost_count,
            "LOST"
        )

    # --------------------------------------------------------
    # Draw polynomial
    # --------------------------------------------------------

    def draw_curve(
        self,
        image,
        fit,
        color,
        thickness=3
    ):

        if fit is None:

            return

        x = np.polyval(
            fit,
            self.plot_y
        )

        y = (
            self.plot_y
            + self.roi_y
        )

        points = np.column_stack(
            (x, y)
        )

        points = np.int32(
            np.clip(
                points,
                -10000,
                10000
            )
        )

        cv2.polylines(
            image,
            [points],
            False,
            color,
            thickness,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Main tracking function
    # --------------------------------------------------------

    def process(self, image):

        start = time.perf_counter()

        binary = self.preprocess(image)

        left = None
        right = None

        left_conf = 0.0
        right_conf = 0.0

        old_left = self.left_fit

        old_right = self.right_fit

        # Prefer the previous curves.

        if (
            old_left is not None
            or old_right is not None
        ):

            (
                left,
                right,
                left_conf,
                right_conf
            ) = self.search_previous(binary)

        if not self.valid_temporal(
            left,
            old_left
        ):

            left = None

        if not self.valid_temporal(
            right,
            old_right
        ):

            right = None

        # Reacquire using histogram and sliding windows.

        if not self.valid_pair(left, right):

            peaks = self.histogram_peaks(
                binary
            )

            if peaks is not None:

                (
                    candidate_left,
                    candidate_right,
                    candidate_lconf,
                    candidate_rconf
                ) = self.sliding_windows(
                    binary,
                    peaks[0],
                    peaks[1]
                )

                candidate_valid = (
                    self.valid_pair(
                        candidate_left,
                        candidate_right
                    )
                    and self.valid_temporal(
                        candidate_left,
                        old_left
                    )
                    and self.valid_temporal(
                        candidate_right,
                        old_right
                    )
                )

                if candidate_valid:

                    left = candidate_left

                    right = candidate_right

                    left_conf = candidate_lconf

                    right_conf = candidate_rconf

        # Never accept two geometrically invalid curves.

        if (
            left is not None
            and right is not None
            and not self.valid_pair(left, right)
        ):

            if old_left is None and old_right is None:

                left = None
                right = None

            elif left_conf >= right_conf:

                right = None

            else:

                left = None

        # Check a new lane against the opposite old lane.

        if (
            left is not None
            and right is None
            and old_right is not None
        ):

            if not self.valid_pair(
                left,
                old_right
            ):

                left = None

        if (
            right is not None
            and left is None
            and old_left is not None
        ):

            if not self.valid_pair(
                old_left,
                right
            ):

                right = None

        previous_left_lost = self.left_lost

        previous_right_lost = self.right_lost

        (
            self.left_fit,
            self.left_confidence,
            self.left_lost,
            left_status
        ) = self.update_lane(
            left,
            left_conf,
            old_left,
            self.left_confidence,
            self.left_lost
        )

        (
            self.right_fit,
            self.right_confidence,
            self.right_lost,
            right_status
        ) = self.update_lane(
            right,
            right_conf,
            old_right,
            self.right_confidence,
            self.right_lost
        )

        detected_count = int(
            left_status == "DETECTED"
        ) + int(
            right_status == "DETECTED"
        )

        estimated_count = int(
            left_status == "ESTIMATED"
        ) + int(
            right_status == "ESTIMATED"
        )

        valid_geometry = self.valid_pair(
            self.left_fit,
            self.right_fit
        )

        if valid_geometry:

            if detected_count == 2:

                status = "TRACKING"

            else:

                status = "TEMPORARY ESTIMATE"

        else:

            status = "LOST - HOVER"

        recovered_count = int(
            previous_left_lost > 0
            and left_status == "DETECTED"
        ) + int(
            previous_right_lost > 0
            and right_status == "DETECTED"
        )

        output = image.copy()

        green = (0, 255, 0)

        orange = (0, 165, 255)

        yellow = (0, 255, 255)

        blue = (255, 0, 0)

        # Draw image center.

        cv2.line(
            output,
            (
                IMAGE_WIDTH // 2,
                self.roi_y
            ),
            (
                IMAGE_WIDTH // 2,
                IMAGE_HEIGHT - 1
            ),
            blue,
            2
        )

        self.draw_curve(
            output,
            self.left_fit,
            green if left_status == "DETECTED"
            else orange
        )

        self.draw_curve(
            output,
            self.right_fit,
            green if right_status == "DETECTED"
            else orange
        )

        cv_steering = None
        lane_width = None
        center_x = None
        center_change = None

        confidence = 0.0

        if valid_geometry:

            center_fit = (
                self.left_fit
                + self.right_fit
            ) / 2.0

            # Evaluate the path ahead of the drone.

            lookahead_y = (
                self.roi_height * 0.70
            )

            center_x = float(
                np.polyval(
                    center_fit,
                    lookahead_y
                )
            )

            left_bottom = float(
                np.polyval(
                    self.left_fit,
                    self.roi_height - 1
                )
            )

            right_bottom = float(
                np.polyval(
                    self.right_fit,
                    self.roi_height - 1
                )
            )

            lane_width = (
                right_bottom - left_bottom
            )

            error = (
                center_x - IMAGE_WIDTH / 2
            )

            cv_steering = float(
                np.clip(
                    error / (IMAGE_WIDTH / 2),
                    -1.0,
                    1.0
                )
            )

            if self.previous_center is not None:

                center_change = abs(
                    center_x
                    - self.previous_center
                )

            self.previous_center = center_x

            if detected_count == 2:

                self.previous_width = lane_width

            confidence = min(
                self.left_confidence,
                self.right_confidence
            )

            # Draw lane region.

            left_x = np.polyval(
                self.left_fit,
                self.plot_y
            )

            right_x = np.polyval(
                self.right_fit,
                self.plot_y
            )

            ys = (
                self.plot_y
                + self.roi_y
            )

            left_points = np.column_stack(
                (left_x, ys)
            )

            right_points = np.column_stack(
                (right_x, ys)
            )

            polygon = np.vstack(
                (
                    left_points,
                    right_points[::-1]
                )
            )

            polygon = np.int32(
                np.clip(
                    polygon,
                    -10000,
                    10000
                )
            )

            overlay = output.copy()

            cv2.fillPoly(
                overlay,
                [polygon],
                (0, 180, 0)
                if detected_count == 2
                else (0, 140, 255)
            )

            output = cv2.addWeighted(
                output,
                0.85,
                overlay,
                0.15,
                0
            )

            self.draw_curve(
                output,
                center_fit,
                yellow,
                thickness=3
            )

            point = (
                int(center_x),
                int(
                    lookahead_y
                    + self.roi_y
                )
            )

            cv2.circle(
                output,
                point,
                6,
                yellow,
                -1
            )

            cv2.line(
                output,
                (
                    IMAGE_WIDTH // 2,
                    point[1]
                ),
                point,
                yellow,
                2
            )

        # Clear stale geometric priors after complete loss.

        if (
            self.left_fit is None
            and self.right_fit is None
        ):

            self.previous_width = None

            self.previous_center = None

        elapsed = (
            time.perf_counter() - start
        )

        information = {

            "left_status": left_status,

            "right_status": right_status,

            "tracking_status": status,

            "detected_lines": detected_count,

            "estimated_lines": estimated_count,

            "valid_geometry": int(
                valid_geometry
            ),

            "recovered_lines": recovered_count,

            "confidence": confidence,

            "lane_width": lane_width,

            "center_x": center_x,

            "center_change": center_change,

            "cv_steering": cv_steering,

            "cv_time_ms": elapsed * 1000,

            "cv_fps": 1.0 / max(
                elapsed,
                1e-8
            )
        }

        return output, binary, information


# ============================================================
# 13. TRAINING PLOTS
# ============================================================

def create_training_plots(history):

    epochs = [
        row["epoch"]
        for row in history
    ]

    for metric in [
        "loss",
        "accuracy",
        "mae",
        "mse",
        "rmse"
    ]:

        train_values = [
            row[f"train_{metric}"]
            for row in history
        ]

        val_values = [
            row[f"val_{metric}"]
            for row in history
        ]

        if metric == "accuracy":

            train_values = np.asarray(
                train_values
            ) * 100

            val_values = np.asarray(
                val_values
            ) * 100

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        ax.plot(
            epochs,
            train_values,
            label="Training"
        )

        ax.plot(
            epochs,
            val_values,
            label="Validation"
        )

        ax.set_title(
            f"Training and Validation {metric.upper()}"
        )

        ax.set_xlabel("Epoch")

        ax.set_ylabel(
            "Accuracy (%)"
            if metric == "accuracy"
            else metric.upper()
        )

        ax.grid(
            True,
            alpha=0.3
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            PLOTS_DIR / f"{metric}.png",
            dpi=300
        )

        plt.close(fig)

    # Learning rate plot.

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.plot(
        epochs,
        [
            row["learning_rate"]
            for row in history
        ]
    )

    ax.set_yscale("log")

    ax.set_title(
        "Learning Rate Evolution"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Learning Rate")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "learning_rate.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 14. CONFUSION MATRICES
# ============================================================

def save_confusion_matrix(matrix, name):

    labels = [
        "Left",
        "Straight",
        "Right"
    ]

    np.savetxt(
        CSV_DIR / f"{name}_confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d"
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_title(
        f"{name.capitalize()} Confusion Matrix"
    )

    for i in range(3):

        for j in range(3):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )
            )

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / f"{name}_confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 15. TEST IMAGE INFORMATION PANEL
# ============================================================

def add_information_panel(
    image,
    index,
    total,
    actual,
    prediction,
    info
):

    panel_height = 230

    output = cv2.copyMakeBorder(
        image,
        panel_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(22, 22, 22)
    )

    correct = (
        steering_name(actual)
        == steering_name(prediction)
    )

    prediction_color = (
        (0, 255, 0)
        if correct
        else (0, 0, 255)
    )

    status = info["tracking_status"]

    if status == "TRACKING":

        status_color = (0, 255, 0)

    elif status == "TEMPORARY ESTIMATE":

        status_color = (0, 165, 255)

    else:

        status_color = (0, 0, 255)

    cv_value = info["cv_steering"]

    cv_text = (
        f"{cv_value:+.4f}"
        if cv_value is not None
        else "UNAVAILABLE"
    )

    lines = [

        (
            f"Test frame: {index + 1}/{total}",
            (255, 255, 255)
        ),

        (
            f"Actual: {actual:+.4f} "
            f"({steering_name(actual)})",
            (255, 255, 255)
        ),

        (
            f"CNN: {prediction:+.4f} "
            f"({steering_name(prediction)})",
            prediction_color
        ),

        (
            f"Absolute error: "
            f"{abs(prediction - actual):.4f}",
            (255, 255, 255)
        ),

        (
            f"CV steering: {cv_text}",
            (255, 255, 255)
        ),

        (
            f"Left: {info['left_status']} | "
            f"Right: {info['right_status']}",
            (255, 255, 255)
        ),

        (
            f"Status: {status}",
            status_color
        ),

        (
            f"Confidence score: "
            f"{info['confidence']:.2f}",
            (255, 255, 255)
        ),

        (
            f"CV time: {info['cv_time_ms']:.2f} ms",
            (255, 255, 255)
        )
    ]

    for i, (text, color) in enumerate(lines):

        cv2.putText(
            output,
            text,
            (10, 22 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            color,
            1,
            cv2.LINE_AA
        )

    return output


# ============================================================
# 16. TESTING VISUALIZATION
# ============================================================

def visualize_testing(model, test_dataset):

    model.eval()

    tracker = LaneTracker()

    records = []

    total = len(test_dataset)

    video_writer = None

    video_path = (
        VIDEO_DIR / "testing_video.mp4"
    )

    previous_index = None

    print("\n" + "=" * 65)
    print("TESTING AND TEMPORAL LANE TRACKING")
    print("=" * 65)

    try:

        with torch.no_grad():

            for i in range(total):

                dataset_index = (
                    test_dataset.indices[i]
                )

                # Do not track across non-consecutive indices.

                if (
                    previous_index is not None
                    and dataset_index != previous_index + 1
                ):

                    tracker.reset()

                previous_index = dataset_index

                tensor, actual = test_dataset[i]

                actual = float(
                    torch.as_tensor(actual).item()
                )

                start = time.perf_counter()

                prediction = float(
                    model(
                        tensor.unsqueeze(0).to(DEVICE)
                    ).item()
                )

                cnn_time = (
                    time.perf_counter() - start
                ) * 1000

                image = tensor_to_image(tensor)

                annotated, binary, info = tracker.process(
                    image
                )

                final_image = add_information_panel(
                    annotated,
                    i,
                    total,
                    actual,
                    prediction,
                    info
                )

                filename = f"test_{i:05d}.png"

                success = cv2.imwrite(
                    str(IMAGES_DIR / filename),
                    final_image
                )

                if not success:

                    raise IOError(
                        f"Failed to save {filename}"
                    )

                # Save the video.

                if SAVE_VIDEO:

                    if video_writer is None:

                        height, width = (
                            final_image.shape[:2]
                        )

                        fourcc = cv2.VideoWriter_fourcc(
                            *"mp4v"
                        )

                        video_writer = cv2.VideoWriter(
                            str(video_path),
                            fourcc,
                            VIDEO_FPS,
                            (width, height)
                        )

                        if not video_writer.isOpened():

                            video_writer.release()

                            video_writer = None

                            raise RuntimeError(
                                "Could not initialize "
                                "MP4 video writer."
                            )

                    video_writer.write(
                        final_image
                    )

                cv_value = info["cv_steering"]

                records.append({

                    "test_index": i,

                    "dataset_index": dataset_index,

                    "actual_steering": actual,

                    "cnn_steering": prediction,

                    "absolute_error": abs(
                        prediction - actual
                    ),

                    "actual_class": steering_name(
                        actual
                    ),

                    "predicted_class": steering_name(
                        prediction
                    ),

                    "correct": int(
                        steering_name(actual)
                        == steering_name(prediction)
                    ),

                    **info,

                    "cnn_cv_difference": (
                        abs(prediction - cv_value)
                        if cv_value is not None
                        else None
                    ),

                    "cnn_time_ms": cnn_time,

                    "output_image": filename
                })

                if (
                    (i + 1) % 50 == 0
                    or i + 1 == total
                ):

                    print(
                        f"Processed {i + 1}/{total}"
                    )

    finally:

        if video_writer is not None:

            video_writer.release()

        save_csv(
            CSV_DIR / "test_predictions.csv",
            records
        )

    return records


# ============================================================
# 17. TRACKING STATISTICS
# ============================================================

def calculate_tracking_statistics(records):

    total = len(records)

    if total == 0:

        return {}

    tracking_frames = sum(
        row["tracking_status"] == "TRACKING"
        for row in records
    )

    estimated_frames = sum(
        row["tracking_status"] == "TEMPORARY ESTIMATE"
        for row in records
    )

    lost_frames = sum(
        row["tracking_status"] == "LOST - HOVER"
        for row in records
    )

    recovered_lines = sum(
        row["recovered_lines"]
        for row in records
    )

    current_lost = 0
    maximum_lost = 0

    loss_events = 0
    recovered_events = 0

    previous_lost = False

    for row in records:

        lost = (
            row["tracking_status"] == "LOST - HOVER"
        )

        if lost:

            current_lost += 1

            maximum_lost = max(
                maximum_lost,
                current_lost
            )

            if not previous_lost:

                loss_events += 1

        else:

            current_lost = 0

            if previous_lost:

                recovered_events += 1

        previous_lost = lost

    confidence = [
        row["confidence"]
        for row in records
    ]

    cv_times = [
        row["cv_time_ms"]
        for row in records
    ]

    differences = [
        row["cnn_cv_difference"]
        for row in records
        if row["cnn_cv_difference"] is not None
    ]

    center_changes = [
        row["center_change"]
        for row in records
        if row["center_change"] is not None
    ]

    statistics = {

        "total_frames": total,

        "tracking_frames": tracking_frames,

        "estimated_frames": estimated_frames,

        "lost_frames": lost_frames,

        "tracking_rate_percent":
            100 * tracking_frames / total,

        "estimation_rate_percent":
            100 * estimated_frames / total,

        "lost_rate_percent":
            100 * lost_frames / total,

        "usable_geometry_rate_percent":
            100 * (
                tracking_frames + estimated_frames
            ) / total,

        "recovered_lines": recovered_lines,

        "loss_events": loss_events,

        "recovered_events": recovered_events,

        "recovery_rate_percent": (
            100 * recovered_events / loss_events
            if loss_events > 0
            else None
        ),

        "max_consecutive_lost_frames":
            maximum_lost,

        "mean_confidence":
            float(np.mean(confidence)),

        "mean_cv_time_ms":
            float(np.mean(cv_times)),

        "mean_cv_fps":
            1000 / max(
                float(np.mean(cv_times)),
                1e-8
            ),

        "mean_cnn_cv_difference": (
            float(np.mean(differences))
            if differences
            else None
        ),

        "mean_center_change_px": (
            float(np.mean(center_changes))
            if center_changes
            else None
        )
    }

    save_csv(
        CSV_DIR / "tracking_statistics.csv",
        [statistics]
    )

    return statistics


# ============================================================
# 18. TRACKING PLOTS
# ============================================================

def create_tracking_plots(records, statistics):

    if not records:

        return

    frames = np.arange(
        len(records)
    )

    actual = [
        row["actual_steering"]
        for row in records
    ]

    cnn = [
        row["cnn_steering"]
        for row in records
    ]

    cv = [
        row["cv_steering"]
        if row["cv_steering"] is not None
        else np.nan
        for row in records
    ]

    # Steering comparison.

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    ax.plot(
        frames,
        actual,
        label="Actual steering"
    )

    ax.plot(
        frames,
        cnn,
        label="CNN steering"
    )

    ax.plot(
        frames,
        cv,
        label="CV steering",
        alpha=0.8
    )

    ax.set_title(
        "Actual vs CNN vs CV Steering"
    )

    ax.set_xlabel("Test Frame")

    ax.set_ylabel("Steering")

    ax.grid(True, alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "steering_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # Confidence evolution.

    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    ax.plot(
        frames,
        [
            row["confidence"]
            for row in records
        ]
    )

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Lane Tracking Confidence"
    )

    ax.set_xlabel("Test Frame")

    ax.set_ylabel("Heuristic Confidence")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "tracking_confidence.png",
        dpi=300
    )

    plt.close(fig)

    # Tracking status.

    status_map = {
        "LOST - HOVER": 0,
        "TEMPORARY ESTIMATE": 1,
        "TRACKING": 2
    }

    fig, ax = plt.subplots(
        figsize=(15, 5)
    )

    ax.step(
        frames,
        [
            status_map[row["tracking_status"]]
            for row in records
        ],
        where="post"
    )

    ax.set_yticks([0, 1, 2])

    ax.set_yticklabels([
        "Lost",
        "Estimated",
        "Tracking"
    ])

    ax.set_xlabel("Test Frame")

    ax.set_title(
        "Temporal Tracking Status"
    )

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "tracking_status.png",
        dpi=300
    )

    plt.close(fig)

    # Tracking distribution.

    values = [
        statistics["tracking_frames"],
        statistics["estimated_frames"],
        statistics["lost_frames"]
    ]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.pie(
        values,
        labels=[
            "Tracking",
            "Estimated",
            "Lost"
        ],
        colors=[
            "seagreen",
            "orange",
            "firebrick"
        ],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title(
        "Lane Tracking Distribution"
    )

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "tracking_distribution.png",
        dpi=300
    )

    plt.close(fig)

    # Lane width evolution.

    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    ax.plot(
        frames,
        [
            row["lane_width"]
            if row["lane_width"] is not None
            else np.nan
            for row in records
        ]
    )

    ax.set_title(
        "Estimated Lane Width"
    )

    ax.set_xlabel("Test Frame")

    ax.set_ylabel("Width (pixels)")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "lane_width.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 19. PRINT METRICS
# ============================================================

def print_metrics(name, metrics):

    print("\n" + name.upper())

    print("-" * 40)

    print(f"Loss:     {metrics['loss']:.6f}")

    print(f"MAE:      {metrics['mae']:.6f}")

    print(f"MSE:      {metrics['mse']:.6f}")

    print(f"RMSE:     {metrics['rmse']:.6f}")

    print(f"Accuracy: {metrics['accuracy']:.2%}")


# ============================================================
# 20. MAIN PROGRAM
# ============================================================

def main():

    start_time = time.time()

    initialize()

    print("=" * 65)

    print("DJI TELLO LINE FOLLOWING - VERSION 2")

    print("=" * 65)

    print(f"Device:        {DEVICE}")

    print(f"Epochs:        {EPOCHS}")

    print(f"Batch size:    {BATCH_SIZE}")

    print(f"Learning rate: {LR}")

    print(f"Dataset:       {DATASET_DIR}")

    print(f"Results:       {RESULTS_DIR}")

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = load_dataset()

    train_set, val_set, test_set = split_dataset(
        dataset
    )

    augmented_train_set = AugmentedDataset(
        train_set
    )

    train_loader = DataLoader(
        augmented_train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    train_eval_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # --------------------------------------------------------
    # Model initialization
    # --------------------------------------------------------

    model = SmallCNN().to(DEVICE)

    optimizer = Adam(
        model.parameters(),
        lr=LR
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LR
    )

    best_val_loss = float("inf")

    best_epoch = 0

    best_model_path = (
        MODEL_DIR / "policy_best.pt"
    )

    history = []

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("STARTING TRAINING")

    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        train_metrics, _ = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_metrics, _ = run_epoch(
            model,
            val_loader
        )

        scheduler.step(
            val_metrics["loss"]
        )

        epoch_duration = (
            time.time() - epoch_start
        )

        record = {

            "epoch": epoch,

            **{
                f"train_{key}": value
                for key, value
                in train_metrics.items()
            },

            **{
                f"val_{key}": value
                for key, value
                in val_metrics.items()
            },

            "learning_rate": learning_rate,

            "next_learning_rate":
                optimizer.param_groups[0]["lr"],

            "duration_seconds": epoch_duration
        }

        history.append(record)

        print(
            f"\n[EPOCH {epoch:03d}/{EPOCHS}]"
        )

        print(
            f"Train Loss:     "
            f"{train_metrics['loss']:.6f}"
        )

        print(
            f"Validation Loss:"
            f"{val_metrics['loss']:.6f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_metrics['accuracy']:.2%}"
        )

        print(
            f"Val Accuracy:   "
            f"{val_metrics['accuracy']:.2%}"
        )

        print(
            f"Train MAE:      "
            f"{train_metrics['mae']:.6f}"
        )

        print(
            f"Validation MAE: "
            f"{val_metrics['mae']:.6f}"
        )

        print(
            f"Learning Rate:  "
            f"{learning_rate:.8f}"
        )

        print(
            f"Epoch Time:     "
            f"{epoch_duration:.2f} seconds"
        )

        # Save best validation model.

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = (
                val_metrics["loss"]
            )

            best_epoch = epoch

            torch.save(
                model.state_dict(),
                best_model_path
            )

            print(
                f"[SAVE] Best model "
                f"at epoch {best_epoch}"
            )

        # Save history every epoch.

        save_csv(
            CSV_DIR / "training_history.csv",
            history
        )

        # Save checkpoint for potential future resumption.

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "scheduler_state_dict":
                    scheduler.state_dict(),
                "best_val_loss":
                    best_val_loss,
                "best_epoch":
                    best_epoch
            },
            MODEL_DIR / "training_checkpoint.pt"
        )

    # --------------------------------------------------------
    # Save last epoch
    # --------------------------------------------------------

    torch.save(
        model.state_dict(),
        MODEL_DIR / "policy_last_epoch.pt"
    )

    # --------------------------------------------------------
    # Reload best model
    # --------------------------------------------------------

    model.load_state_dict(
        torch.load(
            best_model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    torch.save(
        model.state_dict(),
        MODEL_DIR / "policy_latest.pt"
    )

    print("\n" + "=" * 65)

    print("TRAINING COMPLETED")

    print("=" * 65)

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    # --------------------------------------------------------
    # Final evaluation
    # --------------------------------------------------------

    train_metrics, train_matrix = run_epoch(
        model,
        train_eval_loader
    )

    val_metrics, val_matrix = run_epoch(
        model,
        val_loader
    )

    test_metrics, test_matrix = run_epoch(
        model,
        test_loader
    )

    print_metrics(
        "Training",
        train_metrics
    )

    print_metrics(
        "Validation",
        val_metrics
    )

    print_metrics(
        "Testing",
        test_metrics
    )

    save_csv(
        CSV_DIR / "final_metrics.csv",
        [
            {
                "split": "training",
                **train_metrics
            },
            {
                "split": "validation",
                **val_metrics
            },
            {
                "split": "testing",
                **test_metrics
            }
        ]
    )

    # --------------------------------------------------------
    # Training plots
    # --------------------------------------------------------

    create_training_plots(history)

    save_confusion_matrix(
        train_matrix,
        "training"
    )

    save_confusion_matrix(
        val_matrix,
        "validation"
    )

    save_confusion_matrix(
        test_matrix,
        "testing"
    )

    # --------------------------------------------------------
    # Temporal lane tracking on testing images
    # --------------------------------------------------------

    records = visualize_testing(
        model,
        test_set
    )

    statistics = calculate_tracking_statistics(
        records
    )

    create_tracking_plots(
        records,
        statistics
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    elapsed = (
        time.time() - start_time
    )

    summary = [

        "DJI TELLO LINE FOLLOWING - VERSION 2",

        "=" * 60,

        f"Dataset: {DATASET_DIR}",

        f"Total samples: {len(dataset)}",

        f"Training samples: {len(train_set)}",

        f"Validation samples: {len(val_set)}",

        f"Testing samples: {len(test_set)}",

        f"Epochs: {EPOCHS}",

        f"Best epoch: {best_epoch}",

        f"Best validation loss: {best_val_loss:.6f}",

        f"Testing accuracy: {test_metrics['accuracy']:.2%}",

        f"Testing MAE: {test_metrics['mae']:.6f}",

        f"Testing MSE: {test_metrics['mse']:.6f}",

        f"Testing RMSE: {test_metrics['rmse']:.6f}",

        "",

        "COMPUTER VISION TRACKING STATISTICS",

        "=" * 60
    ]

    for key, value in statistics.items():

        if isinstance(value, float):

            summary.append(
                f"{key}: {value:.4f}"
            )

        else:

            summary.append(
                f"{key}: {value}"
            )

    summary.extend([

        "",

        f"Total execution time: "
        f"{elapsed / 60:.2f} minutes",

        f"Best model: {best_model_path}",

        f"Results: {OUTPUT}"
    ])

    (OUTPUT / "summary.txt").write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)

    print("FINAL TRACKING STATISTICS")

    print("=" * 65)

    for key, value in statistics.items():

        print(f"{key}: {value}")

    print("\n" + "=" * 65)

    print("ALL PROCESSES COMPLETED")

    print("=" * 65)

    print(
        f"Total execution time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(f"Best model: {best_model_path}")

    print(f"Results saved in: {OUTPUT}")


# ============================================================
# 21. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()

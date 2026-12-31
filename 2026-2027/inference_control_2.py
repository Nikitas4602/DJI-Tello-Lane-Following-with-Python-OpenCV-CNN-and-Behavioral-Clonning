'''
***********************************************************************************************
********************************************ΟΔΗΓΙΕΣ********************************************
***********************************************************************************************

Λειτουργία OFFLINE – Δοκιμή χωρίς drone:
Στην παρούσα μορφή του προγράμματος γίνεται run χωρίε την ύπαρξη του οχήματος
Γίνεται έλεγχος του μοντέλου μόνο με τις εικόνες που έχουμε ως dataset.
Πρέπει να ορίσουμε στην αρχή του προγράμματος τα εξής:
MODE = "OFFLINE"

TEST_ONLY = False

SHOW_WINDOW = True

OFFLINE_FPS = 15

Λειτουργία ONLINE – Πραγματική πτήση:

Για να συνδέσουμε το tello πρέπει:
MODE = "LIVE"

LIVE_HOVER_ONLY = True

SHOW_WINDOW = True

SAVE_IMAGES = False

Διαδικασία εκτέλεσης:
Τοποθετήστε το drone σε επίπεδη επιφάνεια, σε ασφαλή και ελεύθερο χώρο.
Ενεργοποιήστε το DJI Tello.
Συνδέστε τον υπολογιστή στο δίκτυο Wi-Fi του drone.
Εκτελέστε το inference_control_2.py.
Πληκτρολογήστε TAKEOFF στο Terminal για επιβεβαίωση απογείωσης.
Παρακολουθήστε την αναγνώριση των γραμμών και τις υπολογιζόμενες εντολές ελέγχου.
LIVE: M = manual, N = autonomous, SPACE = hover, ESC = land.
Manual: W/S forward/back, A/D left/right, Q/E yaw, R/F up/down.
Each key event commands one control cycle; no key event means zero RC.
LIVE_HOVER_ONLY=True blocks horizontal movement and yaw even in manual mode.

'''

from pathlib import Path
from datetime import datetime
import csv
import time

import cv2
import numpy as np
import torch

from model import SmallCNN
from dataset import SteeringDataset
from config import IMG_W, IMG_H, ROI_CROP_TOP_RATIO
from sympy import false

# ============================================================
# 1. GENERAL SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

# OFFLINE = Recorded dataset
# LIVE    = Real DJI Tello

MODE = "OFFLINE"

DATASET_DIR = (
    ROOT / "data" /
    "session_2025-10-22_12-28-27_good"
)

MODEL_PATH = (
    ROOT / "results 2" /
    "models" / "policy_best.pt"
)

SPLIT_PATH = (
    ROOT / "results 2" /
    "csv" / "dataset_split.csv"
)

SESSION_NAME = datetime.now().strftime(
    "%Y-%m-%d_%H-%M-%S"
)

OUTPUT_DIR = (
    ROOT / "results 2" /
    "autonomous_testing" /
    MODE.lower() /
    SESSION_NAME
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

SHOW_WINDOW = True

SAVE_VIDEO = True
SAVE_IMAGES = True
SAVE_TELEMETRY = True

OFFLINE_FPS = 15

TEST_ONLY = false


# ============================================================
# 2. COMPUTER VISION SETTINGS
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


# ============================================================
# 3. HYBRID CONTROLLER SETTINGS
# ============================================================

CNN_WEIGHT = 0.35
CV_WEIGHT = 0.65

ADAPTIVE_FUSION = True

CNN_SIGN = 1
CV_SIGN = 1

INVERT_YAW = False

STEER_DEADBAND = 0.04

MAX_STEERING_DISAGREEMENT = 0.65

STEERING_SMOOTHING = 0.40

FORWARD_SPEED = 8

YAW_GAIN = 60

MAX_YAW_RC = 30

CUT_FORWARD_ERROR = 0.40

RECOVERY_FRAMES = 3

MAX_YAW_CHANGE = 5


# ============================================================
# 4. FLIGHT SAFETY SETTINGS
# ============================================================

ALT_TARGET_CM = 60

ALT_KP = 0.8

ALT_UD_LIMIT = 15

ALT_DEADBAND_CM = 5

MIN_BATTERY_TAKEOFF = 30

MIN_BATTERY_FLIGHT = 20

FRAME_TIMEOUT_SEC = 0.5

MAX_LOST_TIME_SEC = 3.0

MAX_FLIGHT_TIME_SEC = 60

MAX_ALTITUDE_CM = 120

CONTROL_FPS = 15

# First live trial: hover and observe only.
# Set False only after verifying steering directions.

LIVE_HOVER_ONLY = True

WINDOW_NAME = "DJI Tello - Hybrid Controller V2"


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):

    return max(
        minimum,
        min(maximum, value)
    )


def initialize():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if SAVE_IMAGES:

        (OUTPUT_DIR / "frames").mkdir(
            parents=True,
            exist_ok=True
        )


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
# 6. MODEL LOADING
# ============================================================

def load_model():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = SmallCNN().to(DEVICE)

    weights = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(weights)

    model.eval()

    with torch.inference_mode():

        dummy = torch.zeros(
            1, 3, IMG_H, IMG_W,
            device=DEVICE
        )

        model(dummy)

    print(f"[MODEL] Loaded: {MODEL_PATH}")

    print(f"[DEVICE] {DEVICE}")

    return model


# ============================================================
# 7. IMAGE PREPROCESSING
# ============================================================

def preprocess_frame(frame):

    if frame is None or frame.size == 0:

        raise ValueError("Invalid camera frame.")

    height = frame.shape[0]

    top = int(
        height * ROI_CROP_TOP_RATIO
    )

    cropped = frame[top:, :]

    resized = cv2.resize(
        cropped,
        (IMG_W, IMG_H)
    )

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    rgb = rgb.astype(
        np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        rgb.transpose(2, 0, 1)
    )

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(DEVICE)

    # Same CV input geometry as training V2.

    cv_image = cv2.resize(
        resized,
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    return tensor, cv_image


def predict_steering(model, tensor):

    with torch.inference_mode():

        prediction = float(
            model(tensor).item()
        )

    if not np.isfinite(prediction):

        raise RuntimeError(
            "Invalid CNN prediction."
        )

    return clamp(
        prediction * CNN_SIGN,
        -1.0,
        1.0
    )


# ============================================================
# 8. TEMPORAL LANE TRACKER
# ============================================================

class LaneTracker:

    def __init__(self):

        self.roi_y = int(
            IMAGE_HEIGHT * ROI_START
        )

        self.roi_height = (
            IMAGE_HEIGHT - self.roi_y
        )

        self.plot_y = np.arange(
            self.roi_height
        )

        self.check_y = np.linspace(
            self.roi_height * 0.25,
            self.roi_height - 1,
            12
        )

        self.reset()

    def reset(self):

        self.left_fit = None
        self.right_fit = None

        self.left_lost = 0
        self.right_lost = 0

        self.left_conf = 0.0
        self.right_conf = 0.0

        self.previous_width = None

    # --------------------------------------------------------
    # Adaptive thresholding
    # --------------------------------------------------------

    def preprocess(self, image):

        roi = image[self.roi_y:, :]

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
    # Histogram peak detection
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

            work[
                max(0, index - 30):
                min(width, index + 31)
            ] = 0

        best_pair = None
        best_score = -np.inf

        for i in range(len(candidates)):

            for j in range(
                i + 1,
                len(candidates)
            ):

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

                score = (
                    s1 + s2
                    - 0.04 * abs(
                        center - width / 2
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

        y, x = binary.nonzero()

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
                height -
                (window + 1) * window_height
            )

            y_high = (
                height -
                window * window_height
            )

            if window == NUM_WINDOWS - 1:

                y_low = 0

            in_row = (
                (y >= y_low)
                & (y < y_high)
            )

            left_distance = np.abs(
                x - left_current
            )

            right_distance = np.abs(
                x - right_current
            )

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
                    np.median(x[left_good])
                )

            if len(right_good) >= MIN_PIXELS:

                right_current = float(
                    np.median(x[right_good])
                )

        left_indices = np.concatenate(
            left_indices
        )

        right_indices = np.concatenate(
            right_indices
        )

        left, lc = self.fit_polynomial(
            x[left_indices],
            y[left_indices]
        )

        right, rc = self.fit_polynomial(
            x[right_indices],
            y[right_indices]
        )

        return left, right, lc, rc

    # --------------------------------------------------------
    # Search around previous curves
    # --------------------------------------------------------

    def search_previous(self, binary):

        y, x = binary.nonzero()

        if self.left_fit is None:

            ld = np.full(
                len(x),
                np.inf
            )

        else:

            ld = np.abs(
                x - np.polyval(
                    self.left_fit,
                    y
                )
            )

        if self.right_fit is None:

            rd = np.full(
                len(x),
                np.inf
            )

        else:

            rd = np.abs(
                x - np.polyval(
                    self.right_fit,
                    y
                )
            )

        left_mask = (
            (ld < WINDOW_MARGIN)
            & (ld <= rd)
        )

        right_mask = (
            (rd < WINDOW_MARGIN)
            & (rd < ld)
        )

        left, lc = self.fit_polynomial(
            x[left_mask],
            y[left_mask]
        )

        right, rc = self.fit_polynomial(
            x[right_mask],
            y[right_mask]
        )

        return left, right, lc, rc

    # --------------------------------------------------------
    # Geometric constraints
    # --------------------------------------------------------

    def valid_pair(self, left, right):

        if left is None or right is None:

            return False

        lx = np.polyval(
            left,
            self.check_y
        )

        rx = np.polyval(
            right,
            self.check_y
        )

        widths = rx - lx

        if not np.all(np.isfinite(widths)):

            return False

        if np.any(widths < MIN_LANE_WIDTH):

            return False

        if np.any(widths > MAX_LANE_WIDTH):

            return False

        if np.any(lx < -30):

            return False

        if np.any(rx > IMAGE_WIDTH + 30):

            return False

        if self.previous_width is not None:

            if abs(
                widths[-1] - self.previous_width
            ) > max(
                80,
                self.previous_width * 0.40
            ):

                return False

        return True

    # --------------------------------------------------------
    # Temporal validation
    # --------------------------------------------------------

    def valid_temporal(self, new, old):

        if new is None:

            return False

        if old is None:

            return True

        displacement = np.abs(
            np.polyval(new, self.check_y)
            - np.polyval(old, self.check_y)
        )

        return bool(
            np.max(displacement)
            <= MAX_POSITION_CHANGE
        )

    # --------------------------------------------------------
    # Update lane and temporary memory
    # --------------------------------------------------------

    def update_lane(
        self,
        new,
        confidence,
        old,
        old_confidence,
        lost
    ):

        if new is not None:

            if old is not None:

                new = (
                    SMOOTHING_ALPHA * new
                    + (1 - SMOOTHING_ALPHA) * old
                )

            return (
                new,
                confidence,
                0,
                "DETECTED"
            )

        lost += 1

        if (
            old is not None
            and lost <= MAX_LOST_FRAMES
        ):

            return (
                old,
                old_confidence * 0.80,
                lost,
                "ESTIMATED"
            )

        return (
            None,
            0.0,
            lost,
            "LOST"
        )

    # --------------------------------------------------------
    # Curve visualization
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
    # Main tracking pipeline
    # --------------------------------------------------------

    def process(self, image):

        binary = self.preprocess(image)

        left, right, lc, rc = (
            self.search_previous(binary)
        )

        if not self.valid_temporal(
            left,
            self.left_fit
        ):

            left = None

        if not self.valid_temporal(
            right,
            self.right_fit
        ):

            right = None

        if not self.valid_pair(left, right):

            peaks = self.histogram_peaks(
                binary
            )

            if peaks is not None:

                a, b, ac, bc = (
                    self.sliding_windows(
                        binary,
                        peaks[0],
                        peaks[1]
                    )
                )

                if (
                    self.valid_pair(a, b)
                    and self.valid_temporal(
                        a,
                        self.left_fit
                    )
                    and self.valid_temporal(
                        b,
                        self.right_fit
                    )
                ):

                    left, right = a, b

                    lc, rc = ac, bc

        if (
            left is not None
            and right is not None
            and not self.valid_pair(left, right)
        ):

            left = None
            right = None

        if (
            left is not None
            and right is None
            and self.right_fit is not None
        ):

            if not self.valid_pair(
                left,
                self.right_fit
            ):

                left = None

        if (
            right is not None
            and left is None
            and self.left_fit is not None
        ):

            if not self.valid_pair(
                self.left_fit,
                right
            ):

                right = None

        (
            self.left_fit,
            self.left_conf,
            self.left_lost,
            left_status
        ) = self.update_lane(
            left,
            lc,
            self.left_fit,
            self.left_conf,
            self.left_lost
        )

        (
            self.right_fit,
            self.right_conf,
            self.right_lost,
            right_status
        ) = self.update_lane(
            right,
            rc,
            self.right_fit,
            self.right_conf,
            self.right_lost
        )

        valid = self.valid_pair(
            self.left_fit,
            self.right_fit
        )

        detected = (
            int(left_status == "DETECTED")
            + int(right_status == "DETECTED")
        )

        output = image.copy()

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
            (255, 0, 0),
            2
        )

        self.draw_curve(
            output,
            self.left_fit,
            (0, 255, 0)
            if left_status == "DETECTED"
            else (0, 165, 255)
        )

        self.draw_curve(
            output,
            self.right_fit,
            (0, 255, 0)
            if right_status == "DETECTED"
            else (0, 165, 255)
        )

        steering = None
        confidence = 0.0
        lane_width = None
        center_x = None

        status = "LOST"

        if valid:

            status = (
                "TRACKING"
                if detected == 2
                else "DEGRADED"
            )

            center_fit = (
                self.left_fit
                + self.right_fit
            ) / 2

            lookahead = (
                self.roi_height * 0.70
            )

            center_x = float(
                np.polyval(
                    center_fit,
                    lookahead
                )
            )

            lane_width = float(
                np.polyval(
                    self.right_fit,
                    self.roi_height - 1
                )
                - np.polyval(
                    self.left_fit,
                    self.roi_height - 1
                )
            )

            if detected == 2:

                self.previous_width = lane_width

            confidence = min(
                self.left_conf,
                self.right_conf
            )

            steering = clamp(
                CV_SIGN * (
                    center_x - IMAGE_WIDTH / 2
                ) / (IMAGE_WIDTH / 2),
                -1.0,
                1.0
            )

            left_points = np.column_stack(
                (
                    np.polyval(
                        self.left_fit,
                        self.plot_y
                    ),
                    self.plot_y + self.roi_y
                )
            )

            right_points = np.column_stack(
                (
                    np.polyval(
                        self.right_fit,
                        self.plot_y
                    ),
                    self.plot_y + self.roi_y
                )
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
                if detected == 2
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
                (0, 255, 255)
            )

            cv2.circle(
                output,
                (
                    int(center_x),
                    int(lookahead + self.roi_y)
                ),
                6,
                (0, 255, 255),
                -1
            )

        if (
            self.left_fit is None
            and self.right_fit is None
        ):

            self.previous_width = None

        info = {

            "cv_steering": steering,

            "confidence": confidence,

            "left_status": left_status,

            "right_status": right_status,

            "tracking_status": status,

            "lane_width": lane_width,

            "center_x": center_x,

            "detected_lines": detected
        }

        return output, info


# ============================================================
# 9. HYBRID AUTONOMOUS CONTROLLER
# ============================================================

class HybridController:

    def __init__(self):

        self.reset()

    def reset(self):

        self.previous_steering = 0.0

        self.previous_yaw = 0

        self.valid_frames = 0

    def stop(self, state):

        self.reset()

        return {

            "state": state,

            "final_steering": 0.0,

            "cnn_weight": 0.0,

            "cv_weight": 0.0,

            "lr": 0,

            "fb": 0,

            "ud": 0,

            "yaw": 0
        }

    def altitude_control(self, height):

        if height is None:

            return 0

        if not np.isfinite(height):

            return 0

        error = ALT_TARGET_CM - height

        if abs(error) <= ALT_DEADBAND_CM:

            return 0

        return int(
            clamp(
                ALT_KP * error,
                -ALT_UD_LIMIT,
                ALT_UD_LIMIT
            )
        )

    def compute(
        self,
        cnn,
        info,
        height=None
    ):

        cv_steering = info["cv_steering"]

        confidence = info["confidence"]

        tracking = info["tracking_status"]

        # Safety takes priority over CNN prediction.

        if (
            cv_steering is None
            or tracking == "LOST"
        ):

            return self.stop("LOST")

        if tracking == "DEGRADED":

            return self.stop("DEGRADED")

        if confidence < MIN_CONFIDENCE:

            return self.stop("LOW_CONFIDENCE")

        disagreement = abs(
            cnn - cv_steering
        )

        if disagreement > MAX_STEERING_DISAGREEMENT:

            return self.stop("DISAGREEMENT")

        self.valid_frames += 1

        if self.valid_frames < RECOVERY_FRAMES:

            self.previous_steering = 0.0
            self.previous_yaw = 0

            return {

                "state": "RECOVERY",

                "final_steering": 0.0,

                "cnn_weight": 0.0,

                "cv_weight": 0.0,

                "lr": 0,

                "fb": 0,

                "ud": 0,

                "yaw": 0
            }

        if ADAPTIVE_FUSION:

            cv_weight = (
                CV_WEIGHT * confidence
            )

            cnn_weight = (
                1.0 - cv_weight
            )

        else:

            total = (
                CNN_WEIGHT + CV_WEIGHT
            )

            cnn_weight = (
                CNN_WEIGHT / total
            )

            cv_weight = (
                CV_WEIGHT / total
            )

        steering = (
            cnn_weight * cnn
            + cv_weight * cv_steering
        )

        steering = (
            STEERING_SMOOTHING * steering
            + (1 - STEERING_SMOOTHING)
            * self.previous_steering
        )

        steering = clamp(
            steering,
            -1.0,
            1.0
        )

        self.previous_steering = steering

        if abs(steering) < STEER_DEADBAND:

            steering = 0.0

        yaw_target = clamp(
            steering * YAW_GAIN,
            -MAX_YAW_RC,
            MAX_YAW_RC
        )

        if INVERT_YAW:

            yaw_target = -yaw_target

        yaw = int(
            clamp(
                yaw_target,
                self.previous_yaw - MAX_YAW_CHANGE,
                self.previous_yaw + MAX_YAW_CHANGE
            )
        )

        self.previous_yaw = yaw

        if (
            abs(steering) >= CUT_FORWARD_ERROR
            or abs(cv_steering) >= CUT_FORWARD_ERROR
        ):

            forward = 0

            state = "TURNING"

        else:

            speed_factor = max(
                0.0,
                1.0 - abs(steering)
                / CUT_FORWARD_ERROR
            )

            forward = int(
                FORWARD_SPEED
                * speed_factor
                * confidence
            )

            state = "TRACKING"

        ud = self.altitude_control(
            height
        )

        return {

            "state": state,

            "final_steering": steering,

            "cnn_weight": cnn_weight,

            "cv_weight": cv_weight,

            "lr": 0,

            "fb": forward,

            "ud": ud,

            "yaw": yaw
        }


# ============================================================
# 10. VISUALIZATION DASHBOARD
# ============================================================

def draw_dashboard(
    image,
    cnn,
    info,
    command,
    frame_number,
    actual=None,
    height=None,
    battery=None,
    elapsed_ms=0.0
):

    output = cv2.copyMakeBorder(
        image,
        280,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(22, 22, 22)
    )

    cv_value = info["cv_steering"]

    cv_text = (
        f"{cv_value:+.4f}"
        if cv_value is not None
        else "UNAVAILABLE"
    )

    actual_text = (
        f"{actual:+.4f}"
        if actual is not None
        else "N/A"
    )

    height_text = (
        f"{height} cm"
        if height is not None
        else "N/A"
    )

    battery_text = (
        f"{battery}%"
        if battery is not None
        else "N/A"
    )

    state = command["state"]

    if state == "TRACKING":

        color = (0, 255, 0)

    elif state in [
        "TURNING",
        "RECOVERY",
        "DEGRADED"
    ]:

        color = (0, 165, 255)

    else:

        color = (0, 0, 255)

    lines = [

        f"MODE: {MODE} | Frame: {frame_number}",

        f"Actual steering: {actual_text}",

        f"CNN steering: {cnn:+.4f}",

        f"CV steering: {cv_text}",

        f"Final steering: "
        f"{command['final_steering']:+.4f}",

        f"Weights CNN/CV: "
        f"{command['cnn_weight']:.2f} / "
        f"{command['cv_weight']:.2f}",

        f"Confidence: {info['confidence']:.3f}",

        f"Left: {info['left_status']} | "
        f"Right: {info['right_status']}",

        f"STATE: {state}",

        f"RC LR:{command['lr']} "
        f"FB:{command['fb']} "
        f"UD:{command['ud']} "
        f"YAW:{command['yaw']}",

        f"Height: {height_text} | "
        f"Battery: {battery_text} | "
        f"Processing: {elapsed_ms:.1f} ms",

        ("ESC: Land | M: Manual | N: Auto | SPACE: Hover"
         if MODE == "LIVE" else
         "ESC/Q: Stop and land | SPACE: Pause offline")
    ]

    for i, line in enumerate(lines):

        cv2.putText(
            output,
            line,
            (10, 20 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color if i in (8, 9)
            else (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return output


# ============================================================
# 11. RESULTS RECORDER
# ============================================================

class Recorder:

    def __init__(self):

        self.records = []

        self.video = None

        self.csv_file = None
        self.csv_writer = None

    def write(
        self,
        image,
        record
    ):

        self.records.append(record)

        index = record["frame"]

        if SAVE_TELEMETRY:

            if self.csv_file is None:

                self.csv_file = (
                    OUTPUT_DIR / "telemetry.csv"
                ).open(
                    "w",
                    newline="",
                    encoding="utf-8"
                )

                self.csv_writer = csv.DictWriter(
                    self.csv_file,
                    fieldnames=list(record.keys())
                )

                self.csv_writer.writeheader()

            self.csv_writer.writerow(record)

            self.csv_file.flush()

        if SAVE_IMAGES:

            filename = (
                OUTPUT_DIR / "frames"
                / f"frame_{index:06d}.jpg"
            )

            cv2.imwrite(
                str(filename),
                image
            )

        if SAVE_VIDEO:

            if self.video is None:

                height, width = image.shape[:2]

                fps = (
                    OFFLINE_FPS
                    if MODE == "OFFLINE"
                    else CONTROL_FPS
                )

                self.video = cv2.VideoWriter(
                    str(
                        OUTPUT_DIR /
                        "autonomous_replay.mp4"
                    ),
                    cv2.VideoWriter_fourcc(
                        *"mp4v"
                    ),
                    fps,
                    (width, height)
                )

                if not self.video.isOpened():

                    self.video.release()

                    self.video = None

                    raise RuntimeError(
                        "Cannot open video writer."
                    )

            self.video.write(image)

    def close(self):

        if self.video is not None:

            self.video.release()

        if self.csv_file is not None:

            self.csv_file.close()

        if not self.records:

            return

        self.create_plots()

        self.create_summary()

    def create_plots(self):

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        plots = OUTPUT_DIR / "plots"

        plots.mkdir(
            parents=True,
            exist_ok=True
        )

        frames = [
            row["frame"]
            for row in self.records
        ]

        groups = {

            "steering_comparison": [
                "actual_steering",
                "cnn_steering",
                "cv_steering",
                "final_steering"
            ],

            "yaw_commands": [
                "yaw"
            ],

            "forward_speed": [
                "fb"
            ],

            "confidence": [
                "confidence"
            ],

            "processing_time": [
                "processing_ms"
            ],

            "fusion_weights": [
                "cnn_weight",
                "cv_weight"
            ],

            "altitude": [
                "height"
            ]
        }

        for name, keys in groups.items():

            fig, ax = plt.subplots(
                figsize=(13, 6)
            )

            for key in keys:

                values = [

                    row.get(key)
                    if row.get(key) is not None
                    else np.nan

                    for row in self.records
                ]

                ax.plot(
                    frames,
                    values,
                    label=key
                )

            ax.set_title(
                name.replace("_", " ").title()
            )

            ax.set_xlabel("Frame")

            ax.grid(True, alpha=0.3)

            ax.legend()

            fig.tight_layout()

            fig.savefig(
                plots / f"{name}.png",
                dpi=200
            )

            plt.close(fig)

    def create_summary(self):

        from collections import Counter

        total = len(self.records)

        states = Counter(
            row["state"]
            for row in self.records
        )

        times = [
            row["processing_ms"]
            for row in self.records
        ]

        mean_time = float(
            np.mean(times)
        )

        summary = [

            "DJI TELLO HYBRID CONTROLLER V2",

            f"Mode: {MODE}",

            f"Frames processed: {total}",

            f"Mean processing time: "
            f"{mean_time:.2f} ms",

            f"Processing throughput: "
            f"{1000 / max(mean_time, 1e-8):.2f} FPS",

            "",

            "CONTROLLER STATES"
        ]

        for state, count in states.items():

            summary.append(
                f"{state}: {count} "
                f"({100 * count / total:.2f}%)"
            )

        labeled = [
            row for row in self.records
            if row["actual_steering"] is not None
        ]

        if labeled:

            actual = np.asarray([
                row["actual_steering"]
                for row in labeled
            ])

            cnn = np.asarray([
                row["cnn_steering"]
                for row in labeled
            ])

            final = np.asarray([
                row["final_steering"]
                for row in labeled
            ])

            summary.extend([

                "",

                "STEERING COMPARISON",

                f"CNN MAE: "
                f"{np.mean(np.abs(cnn - actual)):.6f}",

                f"Hybrid MAE: "
                f"{np.mean(np.abs(final - actual)):.6f}"
            ])

        (OUTPUT_DIR / "summary.txt").write_text(
            "\n".join(summary),
            encoding="utf-8"
        )

        print("\n".join(summary))


# ============================================================
# 12. COMMON FRAME PROCESSING
# ============================================================

def process_frame(
    frame,
    model,
    tracker,
    controller,
    height=None
):

    start = time.perf_counter()

    tensor, cv_image = preprocess_frame(
        frame
    )

    cnn = predict_steering(
        model,
        tensor
    )

    annotated, info = tracker.process(
        cv_image
    )

    command = controller.compute(
        cnn,
        info,
        height
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    return (
        annotated,
        cnn,
        info,
        command,
        elapsed_ms
    )


def make_record(
    index,
    cnn,
    info,
    command,
    elapsed_ms,
    actual=None,
    height=None,
    battery=None,
    dataset_index=None
):

    return {

        "frame": index,

        "dataset_index": dataset_index,

        "timestamp": time.time(),

        "mode": MODE,

        "actual_steering": actual,

        "cnn_steering": cnn,

        **info,

        **command,

        "height": height,

        "battery": battery,

        "processing_ms": elapsed_ms
    }


# ============================================================
# 13. OFFLINE DATASET SELECTION
# ============================================================

def get_offline_samples():

    csv_path = (
        DATASET_DIR / "labels.csv"
    )

    if not csv_path.is_file():

        raise FileNotFoundError(csv_path)

    dataset = SteeringDataset(
        csv_path
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "Dataset is empty."
        )

    if not TEST_ONLY:

        return dataset, list(
            range(len(dataset))
        )

    if not SPLIT_PATH.is_file():

        raise FileNotFoundError(
            f"Missing training split: {SPLIT_PATH}"
        )

    indices = []

    with SPLIT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["split"].lower() == "testing":

                indices.append(
                    int(row["dataset_index"])
                )

    indices = sorted(indices)

    if not indices:

        raise RuntimeError(
            "No testing samples found."
        )

    if len(indices) != len(set(indices)):

        raise RuntimeError(
            "Duplicate testing indices."
        )

    if (
        min(indices) < 0
        or max(indices) >= len(dataset)
    ):

        raise RuntimeError(
            "Dataset does not match training split."
        )

    return dataset, indices


# ============================================================
# 14. OFFLINE TESTING MODE
# ============================================================

def run_offline(model):

    print("\n[OFFLINE MODE]")

    print("No drone connection will be established.")

    dataset, indices = get_offline_samples()

    tracker = LaneTracker()

    controller = HybridController()

    recorder = Recorder()

    previous_index = None

    print(
        f"[OFFLINE] Testing frames: {len(indices)}"
    )

    try:

        for i, dataset_index in enumerate(
            indices,
            start=1
        ):

            loop_start = time.perf_counter()

            if (
                previous_index is not None
                and dataset_index != previous_index + 1
            ):

                tracker.reset()

                controller.reset()

            previous_index = dataset_index

            path, actual = dataset.samples[
                dataset_index
            ]

            frame = cv2.imread(
                str(path)
            )

            if frame is None:

                print(
                    f"[WARN] Invalid image: {path}"
                )

                tracker.reset()

                controller.reset()

                continue

            (
                annotated,
                cnn,
                info,
                command,
                elapsed_ms
            ) = process_frame(
                frame,
                model,
                tracker,
                controller
            )

            dashboard = draw_dashboard(
                annotated,
                cnn,
                info,
                command,
                i,
                actual=float(actual),
                elapsed_ms=elapsed_ms
            )

            record = make_record(
                i,
                cnn,
                info,
                command,
                elapsed_ms,
                actual=float(actual),
                dataset_index=dataset_index
            )

            recorder.write(
                dashboard,
                record
            )

            if SHOW_WINDOW:

                cv2.imshow(
                    WINDOW_NAME,
                    dashboard
                )

                remaining = (
                    1 / OFFLINE_FPS
                    - (
                        time.perf_counter()
                        - loop_start
                    )
                )

                delay = max(
                    1,
                    int(remaining * 1000)
                )

                key = cv2.waitKey(delay) & 0xFF

                if key in (27, ord("q")):

                    break

                if key == 32:

                    print("[OFFLINE] Paused.")

                    while True:

                        key = (
                            cv2.waitKey(50)
                            & 0xFF
                        )

                        if key in (
                            32,
                            27,
                            ord("q")
                        ):

                            break

                    if key in (27, ord("q")):

                        break

            if i % 50 == 0:

                print(
                    f"[OFFLINE] {i}/{len(indices)}"
                )

    finally:

        cv2.destroyAllWindows()

        recorder.close()


# ============================================================
# 15. LIVE DJI TELLO MODE
# ============================================================

def run_live(model):

    # Imported only in LIVE mode.

    from djitellopy import Tello

    print("\n[LIVE MODE]")

    print("Real drone commands will be enabled.")

    print(
        f"Hover-only trial: {LIVE_HOVER_ONLY}"
    )

    confirmation = input(
        "Type TAKEOFF to authorize flight: "
    )

    if confirmation != "TAKEOFF":

        print("[LIVE] Flight cancelled.")

        return

    tello = Tello()

    reader = None

    takeoff_attempted = False

    connected = False

    tracker = LaneTracker()

    controller = HybridController()

    recorder = Recorder()

    try:

        tello.connect()

        connected = True

        battery = tello.get_battery()

        print(f"[BATTERY] {battery}%")

        if battery < MIN_BATTERY_TAKEOFF:

            raise RuntimeError(
                "Battery below takeoff threshold."
            )

        tello.streamon()

        reader = tello.get_frame_read()

        print("[CAMERA] Waiting for video.")

        deadline = (
            time.monotonic() + 8.0
        )

        previous_object = None

        fresh_frames = 0

        while time.monotonic() < deadline:

            frame = reader.frame

            if (
                frame is not None
                and frame.size > 0
                and frame is not previous_object
            ):

                previous_object = frame

                fresh_frames += 1

                if fresh_frames >= 3:

                    break

            time.sleep(0.03)

        if fresh_frames < 3:

            raise RuntimeError(
                "No fresh camera frames."
            )

        print("[LIVE] Camera ready.")

        # No automatic takeoff retries.

        takeoff_attempted = True

        tello.takeoff()

        tello.send_rc_control(
            0, 0, 0, 0
        )

        flight_start = time.monotonic()

        last_frame_time = flight_start

        last_frame_object = None

        lost_since = None
        control_mode = "AUTO"
        manual_speed = 15
        manual_yaw = 20
        manual_keys = {
            ord("w"): (0, manual_speed, 0, 0),
            ord("s"): (0, -manual_speed, 0, 0),
            ord("a"): (-manual_speed, 0, 0, 0),
            ord("d"): (manual_speed, 0, 0, 0),
            ord("q"): (0, 0, 0, -manual_yaw),
            ord("e"): (0, 0, 0, manual_yaw),
            ord("r"): (0, 0, ALT_UD_LIMIT, 0),
            ord("f"): (0, 0, -ALT_UD_LIMIT, 0),
        }

        frame_number = 0

        print("[LIVE] Flight started.")

        while True:

            loop_start = time.monotonic()

            key = cv2.waitKey(1) & 0xFF
            if 65 <= key <= 90:
                key += 32
            if key == 27:
                print("[LIVE] Manual stop.")
                break

            switched = key in (ord("m"), ord("n"), 32)
            if switched:
                control_mode = {ord("m"): "MANUAL", ord("n"): "AUTO", 32: "HOVER"}[key]
                controller.reset()
                lost_since = None
                tello.send_rc_control(0, 0, 0, 0)
                print(f"[LIVE] Control mode: {control_mode}")

            if (
                loop_start - flight_start
                >= MAX_FLIGHT_TIME_SEC
            ):

                print("[SAFETY] Flight time limit.")

                break

            battery = tello.get_battery()

            if battery < MIN_BATTERY_FLIGHT:

                print("[SAFETY] Low battery.")

                break

            height = tello.get_height()

            if (
                height is None
                or height <= 0
                or height > MAX_ALTITUDE_CM
            ):

                print("[SAFETY] Invalid altitude.")

                break

            raw_frame = reader.frame

            fresh = (
                raw_frame is not None
                and raw_frame.size > 0
                and raw_frame is not last_frame_object
            )

            if not fresh:

                tello.send_rc_control(
                    0, 0, 0, 0
                )

                if (
                    time.monotonic()
                    - last_frame_time
                    > FRAME_TIMEOUT_SEC
                ):

                    print(
                        "[SAFETY] Camera timeout."
                    )

                    break

                time.sleep(0.02)

                continue

            last_frame_object = raw_frame

            last_frame_time = time.monotonic()

            # DJITelloPy/PyAV frame is RGB.
            # OpenCV preprocessing expects BGR.

            frame = cv2.cvtColor(
                raw_frame.copy(),
                cv2.COLOR_RGB2BGR
            )

            frame_number += 1

            (
                annotated,
                cnn,
                info,
                command,
                elapsed_ms
            ) = process_frame(
                frame,
                model,
                tracker,
                controller,
                height
            )

            if (
                time.monotonic()
                - last_frame_time
                > FRAME_TIMEOUT_SEC
            ):

                print(
                    "[SAFETY] Processing timeout."
                )

                break

            unsafe = command["state"] in [

                "LOST",

                "DEGRADED",

                "LOW_CONFIDENCE",

                "DISAGREEMENT"
            ]

            if unsafe and control_mode == "AUTO":

                if lost_since is None:

                    lost_since = time.monotonic()

                if (
                    time.monotonic() - lost_since
                    > MAX_LOST_TIME_SEC
                ):

                    print(
                        "[SAFETY] Tracking lost."
                    )

                    break

            else:

                lost_since = None

            # First trial: calculate commands,
            # but do not move horizontally.

            sent_lr = command["lr"]

            sent_fb = command["fb"]

            sent_ud = command["ud"]

            sent_yaw = command["yaw"]

            if control_mode == "MANUAL":
                sent_lr, sent_fb, sent_ud, sent_yaw = manual_keys.get(
                    key, (0, 0, 0, 0)
                )
            elif control_mode == "HOVER" or unsafe:
                sent_lr = sent_fb = sent_ud = sent_yaw = 0

            if switched:
                sent_lr = sent_fb = sent_ud = sent_yaw = 0

            if LIVE_HOVER_ONLY:
                sent_lr = sent_fb = sent_yaw = 0

            tello.send_rc_control(
                sent_lr,
                sent_fb,
                sent_ud,
                sent_yaw
            )

            dashboard = draw_dashboard(
                annotated,
                cnn,
                info,
                command,
                frame_number,
                height=height,
                battery=battery,
                elapsed_ms=elapsed_ms
            )

            cv2.putText(
                dashboard,
                f"{control_mode} | SENT RC: {sent_lr}, {sent_fb}, "
                f"{sent_ud}, {sent_yaw}",
                (10, dashboard.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            record = make_record(
                frame_number,
                cnn,
                info,
                command,
                elapsed_ms,
                height=height,
                battery=battery
            )

            record.update({

                "control_mode": control_mode,

                "sent_lr": sent_lr,

                "sent_fb": sent_fb,

                "sent_ud": sent_ud,

                "sent_yaw": sent_yaw
            })

            recorder.write(
                dashboard,
                record
            )

            if SHOW_WINDOW:

                cv2.imshow(
                    WINDOW_NAME,
                    dashboard
                )

            remaining = (
                1 / CONTROL_FPS
                - (
                    time.monotonic()
                    - loop_start
                )
            )

            if remaining > 0:

                time.sleep(remaining)

    except KeyboardInterrupt:

        print("[LIVE] Keyboard interrupt.")

    finally:

        # Land before generating plots or
        # performing expensive file operations.

        if connected:

            try:

                tello.send_rc_control(
                    0, 0, 0, 0
                )

            except Exception as error:

                print(
                    "[WARN] Stop command failed:",
                    error
                )

            if takeoff_attempted:

                try:

                    print("[LIVE] Landing.")

                    tello.land()

                except Exception as error:

                    print(
                        "[CRITICAL] Landing failed:",
                        error
                    )

                    print(
                        "Operator intervention required."
                    )

            try:

                tello.streamoff()

            except Exception as error:

                print(
                    "[WARN] Stream cleanup:",
                    error
                )

            try:

                tello.end()

            except Exception as error:

                print(
                    "[WARN] Connection cleanup:",
                    error
                )

        cv2.destroyAllWindows()

        recorder.close()


# ============================================================
# 16. MAIN PROGRAM
# ============================================================

def main():

    if MODE not in ("OFFLINE", "LIVE"):

        raise ValueError(
            "MODE must be OFFLINE or LIVE."
        )

    if MODE == "LIVE" and not SHOW_WINDOW:

        raise ValueError(
            "LIVE mode requires SHOW_WINDOW=True."
        )

    initialize()

    print("=" * 65)

    print("DJI TELLO HYBRID AUTONOMOUS CONTROLLER V2")

    print("=" * 65)

    print(f"Mode:    {MODE}")

    print(f"Model:   {MODEL_PATH}")

    print(f"Results: {OUTPUT_DIR}")

    model = load_model()

    if MODE == "OFFLINE":

        run_offline(model)

    else:

        run_live(model)

    print("\n" + "=" * 65)

    print("PROCESS COMPLETED")

    print(f"Results saved in: {OUTPUT_DIR}")

    print("=" * 65)


if __name__ == "__main__":

    main()

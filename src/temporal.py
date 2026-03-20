import csv
import os
import time
from collections import Counter

import cv2
import numpy as np
import pytesseract
import re

MIN_CONTOUR_AREA = 600
ASPECT_RATIO_MIN, ASPECT_RATIO_MAX = 2.0, 8.0
OUTPUT_WIDTH, OUTPUT_HEIGHT = 450, 140

REGEX_PATTERN = re.compile(r"[A-Z]{3}[0-9]{3}[A-Z]")
MAX_BUFFER_LENGTH = 5
SAVE_DELAY_SECONDS = 10

LOGGING_DIR = os.path.join("data", "logs")
CSV_OUTPUT_FILE = os.path.join(LOGGING_DIR, "plates_log.csv")

os.makedirs(LOGGING_DIR, exist_ok=True)
if not os.path.exists(CSV_OUTPUT_FILE):
    with open(CSV_OUTPUT_FILE, "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["Plate Number", "Timestamp"])

def locate_plate_regions(image_frame):
    grayscale = cv2.cvtColor(image_frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    edges_detected = cv2.Canny(blurred, 100, 200)

    contours, hierarchy = cv2.findContours(
        edges_detected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    possible_plates = []
    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < MIN_CONTOUR_AREA:
            continue

        min_rect = cv2.minAreaRect(contour)
        (_, _), (width, height), _ = min_rect
        if width <= 0 or height <= 0:
            continue

        aspect_ratio = max(width, height) / max(1.0, min(width, height))
        if ASPECT_RATIO_MIN <= aspect_ratio <= ASPECT_RATIO_MAX:
            possible_plates.append(min_rect)

    return possible_plates

def sort_corner_points(points):
    points_array = np.array(points, dtype=np.float32)
    sum_vals = points_array.sum(axis=1)
    diff_vals = np.diff(points_array, axis=1)

    top_l = points_array[np.argmin(sum_vals)]
    bottom_r = points_array[np.argmax(sum_vals)]
    top_r = points_array[np.argmin(diff_vals)]
    bottom_l = points_array[np.argmax(diff_vals)]

    return np.array([top_l, top_r, bottom_r, bottom_l], dtype=np.float32)

def perform_perspective_transform(image_frame, min_rect):
    points = cv2.boxPoints(min_rect)
    source_pts = sort_corner_points(points)

    destination_pts = np.array(
        [
            [0, 0],
            [OUTPUT_WIDTH - 1, 0],
            [OUTPUT_WIDTH - 1, OUTPUT_HEIGHT - 1],
            [0, OUTPUT_HEIGHT - 1],
        ],
        dtype=np.float32,
    )

    transform_matrix = cv2.getPerspectiveTransform(source_pts, destination_pts)
    transformed_img = cv2.warpPerspective(image_frame, transform_matrix, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
    return transformed_img

def extract_text_from_image(plate_image):
    grayscale = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    thresh_image = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    ocr_result = pytesseract.image_to_string(
        thresh_image,
        config=(
            "--psm 8 --oem 3 "
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        ),
    )

    formatted_text = ocr_result.upper().replace(" ", "").replace("-", "")
    return formatted_text

def get_regex_matched_plate(ocr_text):
    regex_match = REGEX_PATTERN.search(ocr_text)
    if regex_match:
        return regex_match.group(0)
    return None

def compute_most_frequent(buffer_list):
    if not buffer_list:
        return None
    return Counter(buffer_list).most_common(1)[0][0]

def execute_temporal_tracking():
    vid_stream = cv2.VideoCapture(0)
    if not vid_stream.isOpened():
        raise SystemError("Video capture failed to initialized.")

    history_buffer = []
    previously_logged_plate = None
    last_log_timestamp = 0

    while vid_stream.isOpened():
        ret_val, current_frame = vid_stream.read()
        if not ret_val:
            break

        display_img = current_frame.copy()
        plate_regions = locate_plate_regions(current_frame)

        if len(plate_regions) > 0:
            largest_rect = max(plate_regions, key=lambda r: r[1][0] * r[1][1])
            bounding_box = cv2.boxPoints(largest_rect).astype(int)
            cv2.polylines(display_img, [bounding_box], isClosed=True, color=(0, 255, 0), thickness=2)

            optimal_plate = perform_perspective_transform(current_frame, largest_rect)
            raw_ocr_text = extract_text_from_image(optimal_plate)
            matched_plate = get_regex_matched_plate(raw_ocr_text)

            if matched_plate is not None:
                history_buffer.append(matched_plate)
                if len(history_buffer) > MAX_BUFFER_LENGTH:
                    history_buffer.pop(0)

                agreed_plate = compute_most_frequent(history_buffer)

                txt_x = int(np.max(bounding_box[:, 0])) - 300
                txt_y = int(np.max(bounding_box[:, 1])) + 25
                cv2.putText(
                    display_img,
                    f"VERIFIED: {agreed_plate}",
                    (txt_x, txt_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                current_time_sec = time.time()
                is_new_plate = (agreed_plate != previously_logged_plate)
                is_cooldown_passed = (current_time_sec - last_log_timestamp) > SAVE_DELAY_SECONDS

                if agreed_plate and is_new_plate and is_cooldown_passed:
                    with open(CSV_OUTPUT_FILE, "a", newline="") as csv_file:
                        csv_writer = csv.writer(csv_file)
                        current_timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
                        csv_writer.writerow([agreed_plate, current_timestamp_str])

                    print(f"[STORED] {agreed_plate}")
                    previously_logged_plate = agreed_plate
                    last_log_timestamp = current_time_sec

        cv2.imshow("Temporal Verification System", display_img)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    vid_stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    execute_temporal_tracking()

import cv2
import numpy as np
import pytesseract
import re

MIN_CONTOUR_AREA = 600
ASPECT_RATIO_MIN, ASPECT_RATIO_MAX = 2.0, 8.0
OUTPUT_WIDTH, OUTPUT_HEIGHT = 450, 140

REGEX_PATTERN = re.compile(r"[A-Z]{3}[0-9]{3}[A-Z]")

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

    return ocr_result.strip().replace(" ", ""), thresh_image

def get_regex_matched_plate(ocr_text):
    formatted_text = ocr_text.upper().replace(" ", "")
    regex_match = REGEX_PATTERN.search(formatted_text)
    if regex_match:
        return regex_match.group(0)
    return None

def execute_validation_system():
    vid_stream = cv2.VideoCapture(0)
    if not vid_stream.isOpened():
        raise SystemError("Video capture failed to initialized.")

    while vid_stream.isOpened():
        ret_val, current_frame = vid_stream.read()
        if not ret_val:
            break

        display_img = current_frame.copy()
        plate_regions = locate_plate_regions(current_frame)

        status_msg = "Looking for vehicle license plate..."
        text_color = (0, 200, 255)
        optimal_plate = None
        thresh_image = None

        if len(plate_regions) > 0:
            largest_rect = max(plate_regions, key=lambda r: r[1][0] * r[1][1])
            bounding_box = cv2.boxPoints(largest_rect).astype(int)
            cv2.polylines(display_img, [bounding_box], isClosed=True, color=(0, 255, 0), thickness=2)

            optimal_plate = perform_perspective_transform(current_frame, largest_rect)
            raw_ocr_text, thresh_image = extract_text_from_image(optimal_plate)
            matched_plate = get_regex_matched_plate(raw_ocr_text)

            status_msg = "Checking Regex Validity"
            text_color = (0, 255, 0)

            txt_x = int(np.max(bounding_box[:, 0])) - 300
            txt_y = int(np.max(bounding_box[:, 1])) + 25
            txt_x = min(txt_x, display_img.shape[1] - 200)
            txt_y = min(txt_y, display_img.shape[0] - 10)

            if matched_plate:
                cv2.putText(
                    display_img,
                    f"PASS: {matched_plate}",
                    (txt_x, txt_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            else:
                if raw_ocr_text:
                    cv2.putText(
                        display_img,
                        f"RAW: {raw_ocr_text}",
                        (txt_x, txt_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2,
                    )

        cv2.putText(
            display_img,
            status_msg,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            text_color,
            2,
        )
        cv2.putText(
            display_img,
            "Press 'q' to exit",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Regex Validation Stage", display_img)
        if optimal_plate is not None:
            cv2.imshow("Transformed Plate View", optimal_plate)
        if thresh_image is not None:
            cv2.imshow("Binarized Image", thresh_image)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    vid_stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    execute_validation_system()

import cv2
import numpy as np

MIN_CONTOUR_AREA = 600
ASPECT_RATIO_MIN, ASPECT_RATIO_MAX = 2.0, 8.0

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

def execute_detection():
    vid_stream = cv2.VideoCapture(0)
    if not vid_stream.isOpened():
        raise SystemError("Video capture failed to initialized.")

    while vid_stream.isOpened():
        ret_val, current_frame = vid_stream.read()
        if not ret_val:
            break

        display_img = current_frame.copy()
        plate_regions = locate_plate_regions(current_frame)

        status_msg = "Scanning objects..."
        text_color = (0, 200, 255)

        if len(plate_regions) > 0:
            status_msg = "License Plate Found"
            text_color = (0, 255, 0)

            for region in plate_regions:
                bounding_box = cv2.boxPoints(region).astype(int)
                cv2.polylines(display_img, [bounding_box], isClosed=True, color=(0, 255, 0), thickness=2)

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

        cv2.imshow("Detection Module", display_img)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    vid_stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    execute_detection()

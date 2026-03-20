import cv2
import numpy as np

MIN_CONTOUR_AREA = 600
ASPECT_RATIO_MIN, ASPECT_RATIO_MAX = 2.0, 8.0
OUTPUT_WIDTH, OUTPUT_HEIGHT = 450, 140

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

def execute_alignment():
    vid_stream = cv2.VideoCapture(0)
    if not vid_stream.isOpened():
        raise SystemError("Video capture failed to initialized.")

    while vid_stream.isOpened():
        ret_val, current_frame = vid_stream.read()
        if not ret_val:
            break

        display_img = current_frame.copy()
        plate_regions = locate_plate_regions(current_frame)
        optimal_plate = None

        status_msg = "Seeking license plate..."
        text_color = (0, 200, 255)

        if len(plate_regions) > 0:
            largest_rect = max(plate_regions, key=lambda r: r[1][0] * r[1][1])

            bounding_box = cv2.boxPoints(largest_rect).astype(int)
            cv2.polylines(display_img, [bounding_box], isClosed=True, color=(255, 0, 0), thickness=2)

            for (pt_x, pt_y) in bounding_box:
                cv2.circle(display_img, (pt_x, pt_y), 5, (0, 0, 255), -1)

            optimal_plate = perform_perspective_transform(current_frame, largest_rect)
            status_msg = "Plate properly aligned"
            text_color = (0, 255, 0)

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

        cv2.imshow("Alignment Module", display_img)
        if optimal_plate is not None:
            cv2.imshow("Transformed Plate View", optimal_plate)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    vid_stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    execute_alignment()

import cv2

def run_camera_feed():
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        raise SystemError("Unable to access the camera.")

    while video_capture.isOpened():
        success, img_frame = video_capture.read()
        if not success:
            break

        cv2.imshow("Live Feed", img_frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_camera_feed()

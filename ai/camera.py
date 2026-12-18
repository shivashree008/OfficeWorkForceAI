import cv2


class Webcam:

    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.camera = None

    def start(self):
        if self.camera is not None:
            return True

        self.camera = cv2.VideoCapture(self.camera_index)

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            print("Webcam could not be opened!")
            return False

        print("Webcam started!")
        return True

    def read(self):
        if self.camera is None:
            return False, None

        return self.camera.read()

    def stop(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None

        print("Webcam stopped!")
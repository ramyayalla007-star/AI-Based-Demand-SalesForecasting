import streamlit as st
import cv2
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av
import pygame

# Start sound system
pygame.mixer.init()
pygame.mixer.music.load("alarm.mp3")

st.set_page_config(
    page_title="Drowsiness Detection",
    page_icon="😴",
    layout="centered"
)

st.title("😴 Drowsiness Detection System")
st.write("This website uses your webcam to check for signs of drowsiness.")

st.info("Allow camera permission when your browser asks.")

# OpenCV Haar Cascade files
FACE_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
EYE_CASCADE = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"


class DrowsinessDetector(VideoProcessorBase):

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(FACE_CASCADE)
        self.eye_cascade = cv2.CascadeClassifier(EYE_CASCADE)
        self.closed_frames = 0
        self.status = "Waiting..."

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        if len(faces) == 0:

            self.status = "Face not detected"
            self.closed_frames = 0

            # Stop sound
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

        else:

            # Select largest face
            x, y, w, h = max(
                faces,
                key=lambda f: f[2] * f[3]
            )

            face_gray = gray[y:y+h, x:x+w]
            face_color = img[y:y+h, x:x+w]

            eyes = self.eye_cascade.detectMultiScale(
                face_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(20, 20)
            )

            # Face box
            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Eye boxes
            for ex, ey, ew, eh in eyes[:2]:

                cv2.rectangle(
                    face_color,
                    (ex, ey),
                    (ex+ew, ey+eh),
                    (255, 255, 0),
                    2
                )

            # Detect closed eyes
            if len(eyes) == 0:
                self.closed_frames += 1
            else:
                self.closed_frames = max(
                    0,
                    self.closed_frames - 2
                )

            # DROWSINESS
            if self.closed_frames >= 15:

                self.status = "⚠️ DROWSINESS DETECTED"

                # Start alarm
                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.play(-1)

                cv2.putText(
                    img,
                    "DROWSINESS DETECTED!",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

            # AWAKE
            else:

                self.status = "✅ ALERT / AWAKE"

                # Stop alarm
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()

                cv2.putText(
                    img,
                    "AWAKE",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    3
                )

        # Status text
        cv2.putText(
            img,
            self.status,
            (20, img.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


st.subheader("📷 Live Camera")

rtc_configuration = RTCConfiguration(
    {
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    }
)

ctx = webrtc_streamer(
    key="drowsiness-detection",
    video_processor_factory=DrowsinessDetector,
    rtc_configuration=rtc_configuration,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

st.markdown("---")

st.subheader("📌 How it works")

st.write(
    "1. Your webcam captures the face."
)

st.write(
    "2. The system detects the face and eyes."
)

st.write(
    "3. If the eyes are not detected for several consecutive frames, "
    "the system shows a drowsiness warning and plays an alarm."
)

st.write(
    "4. This is a student-project prototype and should not be treated "
    "as a safety-critical driving system."
)

st.warning(
    "Use good lighting and keep your face clearly visible to the camera."
)
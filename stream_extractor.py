"""
Stream Extractor: Resolves live YouTube stream to a direct OpenCV-compatible HLS/DASH URL.
"""
import time
import logging
import cv2
import yt_dlp

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class YouTubeLiveStream:
    def __init__(self, youtube_url: str):
        self.youtube_url = youtube_url
        self.stream_url = None
        self.cap = None
        self.ydl_opts = {
            'format': 'bestvideo[height<=720]/bestvideo/best',
            'quiet': True,
            'no_warnings': True,
        }

    def resolve_url(self) -> str:
        """Resolves the direct playable stream URL from YouTube."""
        logging.info(f"Extracting live stream URL for {self.youtube_url}...")
        with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
            info = ydl.extract_info(self.youtube_url, download=False)
            self.stream_url = info.get('url')
            if not self.stream_url:
                raise ValueError("Could not extract live stream URL from YouTube.")
        logging.info("Stream URL resolved successfully.")
        return self.stream_url

    def open(self):
        """Opens the video capture stream with retries."""
        if not self.stream_url:
            self.resolve_url()
        
        logging.info("Opening OpenCV VideoCapture stream...")
        self.cap = cv2.VideoCapture(self.stream_url)
        if not self.cap.isOpened():
            logging.warning("Failed to open stream. Re-resolving URL...")
            self.resolve_url()
            self.cap = cv2.VideoCapture(self.stream_url)
        return self.cap

    def read_frame(self):
        """Reads a single frame. Automatically re-connects on stream drops."""
        if self.cap is None or not self.cap.isOpened():
            self.open()

        ret, frame = self.cap.read()
        if not ret:
            logging.warning("Frame read failed. Stream may have refreshed or dropped. Reconnecting...")
            self.cap.release()
            time.sleep(2)
            self.resolve_url()
            self.cap = cv2.VideoCapture(self.stream_url)
            ret, frame = self.cap.read()

        return ret, frame

    def close(self):
        """Releases the video stream."""
        if self.cap:
            self.cap.release()
            logging.info("Video stream closed.")

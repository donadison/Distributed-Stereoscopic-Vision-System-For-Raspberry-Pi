# raspberry_send_changed_blocks_picamera2.py
import socket
import struct
import numpy as np
import cv2
from picamera2 import Picamera2
import time

SERVER_IP = 'XXXXXXXXX'
SERVER_PORT = 9999

sock = socket.socket()
sock.connect((SERVER_IP, SERVER_PORT))
print("Polaczono z serwerem!")

picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
picam2.configure(config)
picam2.start()

frame_w, frame_h = 640, 480
block_w, block_h = 80, 80
threshold = 15  # czulosc zmiany

previous_frame = None
frame_id = 0
refresh_interval = 60  # co 60 klatek = ok. 2 sekundy

while True:
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if previous_frame is None:
        previous_frame = frame.copy()

    frame_id += 1
    send_all_blocks = (frame_id == 1 or frame_id % refresh_interval == 0)

    for y in range(0, frame_h, block_h):
        for x in range(0, frame_w, block_w):
            block = frame[y:y+block_h, x:x+block_w]
            prev_block = previous_frame[y:y+block_h, x:x+block_w]

            diff = np.mean(np.abs(block.astype(np.int16) - prev_block.astype(np.int16)))
            if not send_all_blocks and diff < threshold:
                continue

            _, buffer = cv2.imencode('.jpg', block, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            data = buffer.tobytes()

            header = struct.pack(">HHI", x, y, len(data))
            sock.sendall(header + data)

    previous_frame = frame.copy()


picam2.close()
sock.close()

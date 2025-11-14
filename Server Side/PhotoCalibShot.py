import cv2
import socket
import struct
import numpy as np
import os

def recv_image(sock):
    data_len_bytes = sock.recv(4)
    if not data_len_bytes:
        return None
    data_len = struct.unpack(">L", data_len_bytes)[0]
    data = b''
    while len(data) < data_len:
        packet = sock.recv(data_len - len(data))
        if not packet:
            return None
        data += packet
    np_data = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(np_data, cv2.IMREAD_COLOR)

# Create output folder
os.makedirs("calib_images", exist_ok=True)

# Connect to both clients
sock_left = socket.socket()
sock_left.bind(('0.0.0.0', 9999))
sock_left.listen(1)
print("Waiting for LEFT camera...")
conn_left, _ = sock_left.accept()

sock_right = socket.socket()
sock_right.bind(('0.0.0.0', 9998))
sock_right.listen(1)
print("Waiting for RIGHT camera...")
conn_right, _ = sock_right.accept()

print("Connected. Press 's' to save stereo image pair, 'ESC' to quit.")
idx = 0

while True:

    conn_left.sendall(b"S")
    conn_right.sendall(b"S")

    frame_left = recv_image(conn_left)
    frame_right = recv_image(conn_right)

    if frame_left is not None and frame_right is not None:
        frame_left = cv2.resize(frame_left, (640, 480))
        frame_right = cv2.resize(frame_right, (640, 480))

        cv2.imshow("Left", frame_left)
        cv2.imshow("Right", frame_right)
        key = cv2.waitKey(1)
        if key == ord('a'):
            cv2.imwrite(f"calib_images/left_{idx:02d}.jpg", frame_left)
            cv2.imwrite(f"calib_images/right_{idx:02d}.jpg", frame_right)
            print(f"Saved image pair {idx}")
            idx += 1
        elif key == 27:
            break

cv2.destroyAllWindows()
conn_left.close()
conn_right.close()
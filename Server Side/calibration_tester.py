import cv2
import numpy as np
import glob
import os
import csv


# Code is multifunctional, it makes callibration file for subpixel corner detecion and without for 2 cameras
# Testing of diffrent ways of callibration (with and withoud subpixels corner deteciton) and for diffrent resolutions of test pictures

# Kod jest wielofunkcyjny, tworzy i testuje pliki kalibracyjne z oraz bez detekcji narożników subpixelowych dla 2 kamer 
# testowanie różnych sposobów kalibracji (z i bez subpixelowego wykrywania narożników) oraz różnych rozdzielczości obrazów testowych

#  Checkerboard setting
#  Ustawienia szachownicy
chessboard_size = (9, 6)
square_size = 0.025
MIN_IMAGES = 10

# Paths to pictures
# Ścieżki do obrazów
images_left = sorted(glob.glob("calib_images/left_*.jpg"))
images_right = sorted(glob.glob("calib_images/right_*.jpg"))

assert len(images_left) == len(images_right), "Niezgodna liczba obrazów lewy/prawy!"
assert len(images_left) >= MIN_IMAGES, f"Zbyt mało obrazów ({len(images_left)}). Minimum: {MIN_IMAGES}"

# Generate 3d checered Pattern
# Generowanie wzorca 3D szachownicy
objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

# Helper Function for corner detection
# Funkcja pomocnicza do wykrywania narożników
def process_images(use_subpix, subpix_criteria):
    objpoints = []
    imgpoints_left = []
    imgpoints_right = []

    for left_path, right_path in zip(images_left, images_right):
        imgL = cv2.imread(left_path)
        imgR = cv2.imread(right_path)
        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        retL, cornersL = cv2.findChessboardCorners(grayL, chessboard_size, None)
        retR, cornersR = cv2.findChessboardCorners(grayR, chessboard_size, None)

        if retL and retR:
            if use_subpix:
                cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), subpix_criteria)
                cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), subpix_criteria)

            objpoints.append(objp)
            imgpoints_left.append(cornersL)
            imgpoints_right.append(cornersR)

    return objpoints, imgpoints_left, imgpoints_right, grayL.shape[::-1]

# Function of stereo Callibration
# Funkcja kalibracji stereo
def stereo_calibrate(objpoints, imgpoints_left, imgpoints_right, img_shape, label):
    print(f"\n Kalibracja ({label})...")

    calib_criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_left, imgpoints_right,
        None, None, None, None, img_shape,
        flags=0,
        criteria=calib_criteria
    )

    R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
        mtxL, distL, mtxR, distR, img_shape, R, T, alpha=-1
    )

    filename = f"stereo_calib_{label}.npz"
    np.savez(filename,
             mtxL=mtxL, distL=distL,
             mtxR=mtxR, distR=distR,
             R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             validPixROI1=validPixROI1, validPixROI2=validPixROI2)

    # Display Summary
    # Wyświetl podsumowanie
    print(f" Kalibracja {label} zakończona.")
    print(" Błąd reprojekcji stereo:", ret)
    print("\n Macierz rotacji (R):\n", R)
    print("\n Wektor translacji (T):\n", T)
    print("\n Macierz fundamentalna (F):\n", F)

    return ret, R, T, F

# Save to CSV
# Zapis wyników do CSV
def save_to_csv(results):
    with open("calibration_results.csv", mode="w", newline="") as f:
        writer = csv.writer(f)
        header = ["Metoda", "RMS"] + \
                 [f"R_{i}{j}" for i in range(3) for j in range(3)] + \
                 ["T_x", "T_y", "T_z"] + \
                 [f"F_{i}{j}" for i in range(3) for j in range(3)]
        writer.writerow(header)

        for label, rms, R, T, F in results:
            row = [label, rms] + list(R.flatten()) + list(T.flatten()) + list(F.flatten())
            writer.writerow(row)

    print("Wyniki + macierze zapisano do calibration_results.csv")

# Kryterium dla cornerSubPix
# Subpix Criteria
subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Make 2 callibration files: with and withoud subpixels
# Wykonaj 2 kalibracje: bez i z subpixelem
results = []

# Without subpix
# Kalibracja bez subpixela
objpoints1, imgpointsL1, imgpointsR1, shape = process_images(False, subpix_criteria)
rms1, R1, T1, F1 = stereo_calibrate(objpoints1, imgpointsL1, imgpointsR1, shape, label="no_subpix")
results.append(["no_subpix", rms1, R1, T1, F1])

# With Subpix
# Kalibracja z subpixelem
objpoints2, imgpointsL2, imgpointsR2, shape = process_images(True, subpix_criteria)
rms2, R2, T2, F2 = stereo_calibrate(objpoints2, imgpointsL2, imgpointsR2, shape, label="subpix")
results.append(["subpix", rms2, R2, T2, F2])

# Save data to CSV
# Zapisz dane do CSV
save_to_csv(results)

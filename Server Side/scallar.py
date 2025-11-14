import numpy as np


#script for scalling calib file from lower to higher resolution

#please DONT USE IT for main usage if you Upscaling images. For scalling from higher to lover it gives good results

def scale_intrinsics(K, scale_x, scale_y):
    K_scaled = K.copy()
    K_scaled[0, 0] *= scale_x  # fx
    K_scaled[0, 2] *= scale_x  # cx
    K_scaled[1, 1] *= scale_y  # fy
    K_scaled[1, 2] *= scale_y  # cy
    return K_scaled

def scale_projection(P, scale_x, scale_y):
    P_scaled = P.copy()
    P_scaled[0, 0] *= scale_x
    P_scaled[0, 2] *= scale_x
    P_scaled[1, 1] *= scale_y
    P_scaled[1, 2] *= scale_y
    return P_scaled

def rescale_calibration(input_file, old_size, new_size, output_file):
    data = np.load(input_file)

    scale_x = new_size[0] / old_size[0]
    scale_y = new_size[1] / old_size[1]

    mtxL_scaled = scale_intrinsics(data["mtxL"], scale_x, scale_y)
    mtxR_scaled = scale_intrinsics(data["mtxR"], scale_x, scale_y)
    P1_scaled = scale_projection(data["P1"], scale_x, scale_y)
    P2_scaled = scale_projection(data["P2"], scale_x, scale_y)

    # Zapisz zaktualizowane dane
    np.savez(output_file,
             mtxL=mtxL_scaled, distL=data["distL"],
             mtxR=mtxR_scaled, distR=data["distR"],
             R=data["R"], T=data["T"], E=data["E"], F=data["F"],
             R1=data["R1"], R2=data["R2"],
             P1=P1_scaled, P2=P2_scaled, Q=data["Q"],
             validPixROI1=data.get("validPixROI1", None),
             validPixROI2=data.get("validPixROI2", None))

    print(f"Skonwertowano kalibrację z {old_size} do {new_size}")
    print(f"Zapisano do: {output_file}")


#PRZYKŁAD UŻYCIA:
original_resolution = (1640, 1232)  # rozdzielczość, w której wykonano kalibrację
target_resolution = (640, 480)      # rozdzielczość docelowa

rescale_calibration(
    input_file="stereo_calib_no_subpix.npz",
    old_size=original_resolution,
    new_size=target_resolution,
    output_file="scaled_calib_640x480.npz"
)
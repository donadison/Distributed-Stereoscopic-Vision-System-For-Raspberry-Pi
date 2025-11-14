import numpy as np
import matplotlib.pyplot as plt
import json

#script for testing heat maps between diffrent resolutions and diffrent technology of communication. 

#skrypt do testowania map głębii w zależności od roździelczości i różnych technologi komunikacyjnych


# === 1. Ścieżki do map głębi ===
# === 1. Ścieżki do map głębi ===
file1 = 'disparity_tcp.npy'
file2 = 'disparity_mqtt.npy'

# === 2. Wczytaj dane ===
# === 2. Wczytaj dane ===
disp1 = np.load(file1)
disp2 = np.load(file2)

# === 3. Sprawdź rozmiary ===
# === 3. Sprawdź rozmiary ===
if disp1.shape != disp2.shape:
    raise ValueError("Mapy głębi mają różne rozmiary!")

# === 4. Maska ważnych pikseli ===
# === 4. Maska ważnych pikseli ===
valid_mask = (disp1 > 0) & (disp2 > 0)
if not np.any(valid_mask):
    raise ValueError("Brak wspólnych pikseli z danymi.")

# === 5. Porównanie ===
# === 5. Porównanie ===
d1 = disp1[valid_mask]
d2 = disp2[valid_mask]
diff = d1 - d2

mae = np.mean(np.abs(diff))
mse = np.mean(diff**2)
rmse = np.sqrt(mse)
valid_count = np.sum(valid_mask)

# === 6. Wyniki do JSON ===
# === 6. Wyniki do JSON ===
result = {
    "plik1": file1,
    "plik2": file2,
    "MAE": round(float(mae), 4),
    "MSE": round(float(mse), 4),
    "RMSE": round(float(rmse), 4),
    "liczba_wspolnych_pikseli": int(valid_count)
}

json_file = "porownanie_map_glebi.json"
with open(json_file, "w") as f:
    json.dump(result, f, indent=4)
print(f"✅ Zapisano wyniki do pliku: {json_file}")

# === 7. Heatmapa różnic ===
# === 7. Heatmapa różnic ===
diff_map = np.zeros_like(disp1)
diff_map[valid_mask] = np.abs(disp1 - disp2)[valid_mask]

plt.imshow(diff_map, cmap='hot')
plt.colorbar(label="Różnica dysparycji")
plt.title("Heatmapa różnicy między mapami głębi")
plt.show()

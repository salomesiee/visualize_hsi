import os
import numpy as np
import matplotlib.pyplot as plt

import collections.abc
collections.Iterable = collections.abc.Iterable
collections.Mapping = collections.abc.Mapping
collections.MutableSet = collections.abc.MutableSet
collections.MutableMapping = collections.abc.MutableMapping

from specio import specread

# =========================
# 0) PATHS
# =========================

fsm_path = 'data/scan_puce.fsm' 
out_dir = "ftir_exports"
os.makedirs(out_dir, exist_ok=True)

# =========================
# 1) LOAD FSM
# =========================
spectra = specread(fsm_path)
wavenumbers = np.asarray(spectra.wavelength)     # (814,)
spectral_table = np.asarray(spectra.amplitudes)  # (1024, 814)
print(spectral_table.shape)

n_pixels, depths = spectral_table.shape
print(f"Loaded: n_pixels={n_pixels}, depths={depths}")

# =========================
# 2) REBUILD 3D CUBE (rows x cols x depths)
# =========================
rows, cols = 80, 80  # 32*32 = 1024

if rows * cols != n_pixels:
    raise ValueError(f"rows*cols ({rows*cols}) != n_pixels ({n_pixels}). Corrige rows/cols.")

# MATLAB reshape is column-major -> use order="F" to match MATLAB indexing
data_cube = spectral_table.reshape((rows, cols, depths), order="F")  # (32, 32, 814)

# =========================
# 3) EXPORT CSV
# =========================
spectra_csv = os.path.join(out_dir, "FTIR_Spectra_Pixel_Data.csv")
wn_csv = os.path.join(out_dir, "FTIR_Wavenumbers.csv")
coords_csv = os.path.join(out_dir, "FTIR_Pixel_Coordinates.csv")



np.savetxt(spectra_csv, spectral_table, delimiter=",", fmt="%.10g")
np.savetxt(wn_csv, wavenumbers, delimiter=",", fmt="%.10g")

# Coordonnées (Row, Col) en 1-based, ordre MATLAB (column-major)
Y_grid, X_grid = np.meshgrid(np.arange(1, rows + 1), np.arange(1, cols + 1), indexing="ij")
coords = np.column_stack([Y_grid.reshape(-1, order="F"), X_grid.reshape(-1, order="F")])
np.savetxt(coords_csv, coords, delimiter=",", fmt="%d")

print("Export Complete! Files:")
print(" -", spectra_csv)
print(" -", wn_csv)
print(" -", coords_csv)

# =========================
# 4) 2D MAP + CLICK SPECTRUM (RAW ONLY)
# =========================
img_mean = data_cube.mean(axis=2)

fig_map, ax_map = plt.subplots(num="Pixel Map - Click to Inspect")
im = ax_map.imshow(
    img_mean,
    origin="lower",
    interpolation="bilinear",
    cmap="hot"
)
fig_map.colorbar(im, ax=ax_map)
ax_map.set_title("Total Average Intensity (Pixel Coordinates)")
ax_map.set_xlabel("X-axis (Pixels)")
ax_map.set_ylabel("Y-axis (Pixels)")

fig_spec, ax_spec = plt.subplots(num="Spectral Response")

def on_click(event):
    if event.inaxes != ax_map or event.xdata is None or event.ydata is None:
        return

    col = int(np.round(event.xdata)) 
    row = int(np.round(event.ydata)) 

    if 0 <= row < rows and 0 <= col < cols:
        raw = data_cube[row, col, :]

        ax_spec.clear()
        ax_spec.grid(True)
        ax_spec.plot(wavenumbers, raw, color="black", linewidth=1.0, label="Raw")

        ax_spec.set_title(f"Pixel X: {col+1}, Y: {row+1}")
        ax_spec.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax_spec.set_ylabel("Intensity")
        ax_spec.invert_xaxis()
        ax_spec.legend()
        fig_spec.canvas.draw_idle()

fig_map.canvas.mpl_connect("button_press_event", on_click)
plt.show()

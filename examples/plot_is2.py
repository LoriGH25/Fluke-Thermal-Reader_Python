"""Plot a Fluke .is2 thermal image (needs matplotlib): python examples/plot_is2.py image.is2"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from fluke_thermal_reader import read_is2

image = read_is2(sys.argv[1])
data = image["data"]

plt.imshow(data, cmap="inferno")
plt.colorbar(label="Temperature (°C)")
for label, index, color in (("min", data.argmin(), "cyan"), ("max", data.argmax(), "red")):
    y, x = np.unravel_index(index, data.shape)
    plt.scatter(x, y, c=color, edgecolors="black", label=f"{label} {data[y, x]:.1f} °C")
plt.legend()
plt.title(f"{image['FileName']} - {image['CameraModel']}, emissivity {image['Emissivity']:.2f}")
plt.show()

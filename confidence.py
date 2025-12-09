import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("/path/to/events_log.csv")

conf = df["confidence"].astype(float).values
x = np.arange(len(conf))

# Compute running average
window = 20 
running_avg = pd.Series(conf).rolling(window=window, min_periods=1).mean()

# Plot
plt.figure(figsize=(16, 6))

plt.plot(x, conf, color="orange", linewidth=1.5, label="Raw Detection Confidence")
plt.plot(x, running_avg, color="deepskyblue", linestyle="--", linewidth=2.5,
         label="Running Average Confidence")

plt.title("YOLOv5 Person Detection Confidence Over Time", fontsize=22, pad=20)
plt.xlabel("Person Detection Events (Chronological)", fontsize=14)
plt.ylabel("YOLO Person Detection Confidence", fontsize=14)

plt.ylim(0.55, 1.0)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(fontsize=14)

plt.tight_layout()
plt.show()
import h5py
import numpy as np
import matplotlib.pyplot as plt

file_path = r"C:\Users\gobik\Downloads\RadioMod-R16 dataset.h5"

modulations = ["BPSK", "QPSK", "8PSK", "16QAM"]
class_indices = [0, 1, 2, 6]

with h5py.File(file_path, "r") as f:
    X = f["X"]
    Y = f["Y"][:]
    Z = f["Z"][:]

    labels = np.argmax(Y, axis=1)

    fig, axes = plt.subplots(4, 2, figsize=(12, 12))

    for row, (name, class_id) in enumerate(
        zip(modulations, class_indices)
    ):
        indices = np.where(
            (labels == class_id) & (Z == 20)
        )[0]

        sample = X[indices[0]]

        I = sample[:, 0]
        Q = sample[:, 1]

        axes[row, 0].plot(I, label="I")
        axes[row, 0].plot(Q, label="Q")
        axes[row, 0].set_title(name + " - I/Q Waveform")
        axes[row, 0].set_xlabel("Sample")
        axes[row, 0].set_ylabel("Amplitude")
        axes[row, 0].legend()

        axes[row, 1].scatter(I, Q, s=8)
        axes[row, 1].set_title(name + " - I/Q Constellation")
        axes[row, 1].set_xlabel("In-phase (I)")
        axes[row, 1].set_ylabel("Quadrature (Q)")
        axes[row, 1].grid(True)

    plt.tight_layout()
    plt.savefig("signal_visualization.png", dpi=300)
    plt.show()
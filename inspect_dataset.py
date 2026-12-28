import h5py
import numpy as np

file_path = r"C:\Users\gobik\Downloads\RadioMod-R16 dataset.h5"

with h5py.File(file_path, "r") as f:

    X = f["X"][:]
    Y = f["Y"][:]
    Z = f["Z"][:]

    print("SIGNAL DATA")
    print("Shape:", X.shape)

    print("\nLABEL DATA")
    print("Shape:", Y.shape)

    labels = np.argmax(Y, axis=1)
    print("Class distribution:")

    unique, counts = np.unique(labels, return_counts=True)

    for label, count in zip(unique, counts):
        print("Class", label, ":", count, "samples")

    print("\nZ DATA")
    print("Unique values:", np.unique(Z))
    print("Minimum:", np.min(Z))
    print("Maximum:", np.max(Z))

    print("\nFILE ATTRIBUTES")
    for key, value in f.attrs.items():
        print(key, ":", value)

    print("\nDATASET ATTRIBUTES")
    for name in ["X", "Y", "Z"]:
        print(name, dict(f[name].attrs))
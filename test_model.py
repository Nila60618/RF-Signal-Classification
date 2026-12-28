import h5py
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load saved model
model = joblib.load("rf_modulation_model.joblib")

# 2. Load dataset
file_path = r"C:\Users\gobik\Downloads\RadioMod-R16 dataset.h5"

with h5py.File(file_path, "r") as f:
    X = f["X"][:]
    Y = f["Y"][:]
    Z = f["Z"][:]

labels = np.argmax(Y, axis=1)

# 3. Select the same four modulation classes
class_ids = [0, 1, 2, 6]
class_names = ["BPSK", "QPSK", "8PSK", "16QAM"]

mask = np.isin(labels, class_ids)

signals = X[mask]
targets = labels[mask]
snr = Z[mask]

# 4. Use the SAME feature extraction method
def extract_features(signal):

    I = signal[:, 0]
    Q = signal[:, 1]

    amplitude = np.sqrt(I**2 + Q**2)

    phase = np.unwrap(np.arctan2(Q, I))
    phase_diff = np.diff(phase)

    features = []

    for values in [I, Q, amplitude, phase_diff]:

        mean = np.mean(values)
        std = np.std(values)
        centered = values - mean

        skewness = np.mean(centered**3) / (std**3 + 1e-10)
        kurtosis = np.mean(centered**4) / (std**4 + 1e-10)

        features.extend([
            mean,
            std,
            np.sqrt(np.mean(values**2)),
            np.median(values),
            np.percentile(values, 10),
            np.percentile(values, 90),
            skewness,
            kurtosis
        ])

    complex_signal = I + 1j * Q

    spectrum = np.abs(np.fft.fft(complex_signal))**2
    spectrum = spectrum / (np.sum(spectrum) + 1e-10)

    frequencies = np.fft.fftfreq(len(I))
    centroid = np.sum(frequencies * spectrum)

    bandwidth = np.sqrt(
        np.sum((frequencies - centroid)**2 * spectrum)
    )

    entropy = -np.sum(
        spectrum * np.log2(spectrum + 1e-10)
    )

    features.extend([
        centroid,
        bandwidth,
        entropy,
        np.max(spectrum)
    ])

    return features


# 5. Extract features
print("Extracting signal features...")

features = np.array([
    extract_features(signal) for signal in signals
])

print("Feature matrix:", features.shape)
print("Model expects:", model.n_features_in_, "features")

# 6. Recreate the original test split
snr_levels = ((snr + 10) / 2).astype(int)
strata = targets * 100 + snr_levels

indices = np.arange(len(targets))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=strata
)

# 7. Test the saved model on held-out signals
X_test = features[test_idx]
y_test = targets[test_idx]

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== SAVED MODEL TEST ==========")
print("Test samples:", len(y_test))
print(f"Classification accuracy: {accuracy * 100:.2f}%")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=class_ids,
    target_names=class_names
))

# 8. Display a few individual predictions
print("\n========== SAMPLE PREDICTIONS ==========")

for i in range(10):

    actual = class_names[class_ids.index(y_test[i])]
    predicted = class_names[class_ids.index(predictions[i])]

    result = "CORRECT" if actual == predicted else "INCORRECT"

    print(
        f"Sample {i+1}: Actual = {actual} | "
        f"Predicted = {predicted} | {result}"
    )

print("\nSaved model testing completed!")
import h5py
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load dataset
file_path = r"C:\Users\gobik\Downloads\RadioMod-R16 dataset.h5"

with h5py.File(file_path, "r") as f:
    X = f["X"][:]
    Y = f["Y"][:]
    Z = f["Z"][:]

labels = np.argmax(Y, axis=1)

# 2. Select four modulation classes
class_ids = [0, 1, 2, 6]
class_names = ["BPSK", "QPSK", "8PSK", "16QAM"]

mask = np.isin(labels, class_ids)

signals = X[mask]
targets = labels[mask]
snr = Z[mask]

print("Selected signals:", len(signals))

# 3. Extract signal features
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

    # Frequency-domain features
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


# 4. Prepare feature matrix
print("\nExtracting signal features...")

feature_names = [
    "I", "Q", "Amplitude", "Phase Difference"
]

stat_names = [
    "Mean", "Std", "RMS", "Median",
    "P10", "P90", "Skewness", "Kurtosis"
]

names = [
    f"{signal}_{stat}"
    for signal in feature_names
    for stat in stat_names
]

names.extend([
    "Spectral Centroid",
    "Spectral Bandwidth",
    "Spectral Entropy",
    "Peak Spectral Power"
])

features = np.array([
    extract_features(signal) for signal in signals
])

print("Feature matrix shape:", features.shape)

# 5. Split training and testing data
# Preserve class and SNR distribution in both sets.
snr_levels = ((snr + 10) / 2).astype(int)
strata = targets * 100 + snr_levels

X_train, X_test, y_train, y_test, snr_train, snr_test = (
    train_test_split(
        features,
        targets,
        snr,
        test_size=0.2,
        random_state=42,
        stratify=strata
    )
)

# 6. Train Random Forest
print("\nTraining Random Forest Classifier...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 7. Predictions and evaluation
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nOVERALL CLASSIFICATION ACCURACY")
print(f"{accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    labels=class_ids,
    target_names=class_names
))

# 8. Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=class_ids
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("RF Modulation Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# 9. Accuracy at different SNR levels
snr_accuracies = []

for level in sorted(np.unique(snr_test)):

    indices = snr_test == level

    score = accuracy_score(
        y_test[indices],
        predictions[indices]
    )

    snr_accuracies.append(score * 100)

plt.figure(figsize=(9, 5))

plt.plot(
    sorted(np.unique(snr_test)),
    snr_accuracies,
    marker="o"
)

plt.xlabel("SNR (dB)")
plt.ylabel("Classification Accuracy (%)")
plt.title("Classification Accuracy vs SNR")
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_vs_snr.png", dpi=300)
plt.show()

# 10. Feature importance
importance = model.feature_importances_
order = np.argsort(importance)[-15:]

plt.figure(figsize=(9, 6))

plt.barh(
    np.array(names)[order],
    importance[order]
)

plt.xlabel("Feature Importance")
plt.title("Top 15 Important Signal Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

print("\nProject execution completed!")
print("Results saved successfully.")
# Save trained model
joblib.dump(model, "rf_modulation_model.joblib")

print("Trained model saved successfully!")
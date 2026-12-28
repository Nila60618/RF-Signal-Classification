RF Signal Classification using Machine Learning

A simple learning project exploring how computers can identify different types of radio signals!

Ever wondered how a computer can recognize the type of a radio signal just by looking at its characteristics?

This project explores that idea using Python, signal processing and Machine Learning.

Using the RadioMod-R16 dataset, I developed a Random Forest classification model that learns from signal features and identifies different digital modulation schemes.

It's a small hands-on project built to explore the connection between signal processing and machine learning.

---

What does this project do?

The project takes radio signals as input, extracts useful information from them and uses a trained machine learning model to classify their modulation types.

The implementation focuses on four modulation schemes:

- BPSK
- QPSK
- 8PSK
- 16QAM

How does it work?

The basic workflow is:

Radio Signal → Feature Extraction → Random Forest Model → Modulation Classification

1. Dataset: Load radio signal samples containing in-phase (I) and quadrature (Q) components.
2. Signal Analysis: Visualize signal waveforms and constellation diagrams.
3. Feature Extraction: Calculate statistical and frequency-domain features from each signal.
4. Model Training: Train a Random Forest classifier using the extracted features.
5. Classification: Predict the modulation type of unseen test signals.
6. Evaluation: Analyze classification accuracy, confusion matrix and performance at different SNR levels.

Technologies Used

- Python
- NumPy
- h5py
- Matplotlib
- Scikit-learn
- Joblib

Project Results

The trained Random Forest model achieved:

94.52% Classification Accuracy

The model was evaluated using a held-out test set of 840 signals.

Other evaluation results include:

- Confusion matrix
- Classification report
- Classification accuracy versus SNR
- Signal feature importance

Visual Results

1. Signal Waveforms and Constellation Diagrams

Visualizing the I/Q characteristics of different modulation schemes.
<img width="3600" height="3600" alt="signal_visualization" src="https://github.com/user-attachments/assets/00ce879e-fe7e-4d79-8f45-f51fbb69ed61" />
 

2. Confusion Matrix

Understanding how accurately the model identifies each modulation type.
<img width="1920" height="1440" alt="confusion_matrix" src="https://github.com/user-attachments/assets/61cfbda7-cc60-4158-9757-e201f7ef5a21" />



3. Classification Accuracy vs SNR

Exploring how signal-to-noise ratio affects classification performance.
<img width="2700" height="1500" alt="accuracy_vs_snr" src="https://github.com/user-attachments/assets/a9a6ba29-4853-4603-a195-f238ae56c09f" />


4. Important Signal Features

Identifying which extracted features contribute most to the classification model.
<img width="2700" height="1800" alt="feature_importance" src="https://github.com/user-attachments/assets/c62d34eb-04b3-4989-8793-280dd2f8cef7" />



Learning Outcomes

Through this project, I explored:

- Understanding I/Q radio signal data.
- Visualizing digital modulation schemes.
- Extracting statistical and frequency-domain signal features.
- Applying Random Forest for signal classification.
- Evaluating machine learning models using classification metrics.
- Understanding the influence of SNR on classification performance.

---

A Small Step in My Learning Journey

This project helped me explore how machine learning can be applied to signal analysis and classification.

It is a beginner-level implementation, but an interesting step towards understanding signal processing, computational methods and intelligent systems.

There is always more to explore, and this is just the beginning!

Suggestions, feedback and ideas for improvement are always welcome. 🩷

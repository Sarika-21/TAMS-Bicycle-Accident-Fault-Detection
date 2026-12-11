# 🚴 TAMS Bicycle Accident Fault Detection

> Deep Learning based intelligent system for predicting bicycle accident fault using a **Temporal Attention Multi-Sensor Vision Network (TAMS)**.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Project Overview

Road accidents involving bicycles often require manual investigation. This project explores whether structured CycleCrash metadata can support a first-pass fault-category review. The saved TAMS_V2 checkpoint is metadata-only: it does not analyze video pixels or make a verified legal fault determination.

The saved model applies a hybrid neural architecture combining:

* Temporal CNN
* Non-Stationary Attention
* Parallel Neural Network

to predict the dataset's raw Fault labels from engineered crash metadata. Its validation results are preliminary and do not establish video-based detection or legal fault.

---

## 🎯 Objectives

* Evaluate metadata-based raw-label prediction on held-out CycleCrash records
* Present validation results and prediction sensitivity in a local demo
* Keep unsupported video and legal-fault claims out of the prototype
* Identify evidence needed before production deployment

---

## 🧠 Model Architecture

The implemented TAMS_V2 pipeline consumes 49 engineered metadata features:

1. **Feature engineering and standardization** – ordinal, target, frequency, missingness, and interaction features.
2. **Temporal CNN** – applies 1-D convolutions to the engineered metadata vector, not video frames.
3. **Non-stationary attention** – processes the CNN embedding.
4. **Parallel neural network and skip connection** – fuses learned features with a raw-feature projection.
5. **Fault classifier** – emits the dataset's raw labels `0` or `1`; their real-world semantics are not documented in this project.

---

## 📊 Dataset

Used the **CycleCrash Dataset**

The local CSV contains 3,002 metadata rows and 2,994 distinct video URL references. These references do not mean the videos are downloaded or processed locally. The TAMS notebook filters training data to the 982 records labeled `0` or `1`; `-1` and `N.A.` are excluded.

---

## ⚙️ Technologies Used

* Python
* PyTorch
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Plotly
* OpenCV

---

## 📈 Performance

| Held-out validation metric | Score |
| -------------------------- | ----- |
| Accuracy                   | 97.97% |
| Weighted precision         | 97.97% |
| Weighted recall            | 97.97% |
| Weighted F1                | 97.97% |
| MCC                        | 0.9582 |
| AUC                        | 0.9941 |

These values were reproduced from the saved checkpoint on the notebook's 197-row, stratified 80/20 CycleCrash metadata validation split. The saved notebook also reports five-fold CV mean F1 0.9664 (95% CI 0.9597–0.9731) and mean AUC 0.9948. Treat results as preliminary: target/frequency encodings are created before the train/validation split, and the checkpoint is selected using validation F1.

---

## 🚀 How to Run on Windows

For a fresh checkout, run these commands from the repository folder in Command Prompt. Python 3.13 (64-bit) and Git are recommended. If `.venv` already exists, skip the first command.

```cmd
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name tams-bicycle --display-name "TAMS Bicycle Fault Detection"
set TAMS_EPOCHS=1000
.venv\Scripts\python.exe -m notebook TAMS_Bicycle_Accident_Fault_Detection.ipynb
```

In the opened notebook, select the **TAMS Bicycle Fault Detection** kernel, then choose **Kernel → Restart & Run All**. The default training run uses 1,000 epochs and can take a long time on CPU. `set TAMS_EPOCHS=1` shortens the main training loop, but the notebook still runs five-fold cross-validation and its video-demo cells.

The notebook clones the CycleCrash metadata into `data\CycleCrash` and saves model artifacts to `Outputs\tams_v2_outputs`. A CUDA-capable GPU is recommended for full training.

### Local client demo

Install the requirements, then start the local FastAPI app from the repository root:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:8000` in a browser. The app reloads the saved TAMS checkpoint, reproduces the notebook's feature preprocessing, and runs real predictions on held-out validation metadata records. Prediction activity is stored locally in `Outputs\tams_v2_outputs\client_demo_activity.sqlite3`.

The dashboard opens in dark mode. Use the top-right theme control to switch instantly between dark and light modes; the choice is saved in browser local storage.

The client dashboard has seven navigation features: Dashboard, Video Upload, Live Detection, Fault Prediction, Analysis History, Reports & Model Performance, and About TAMS. Analysis history is stored locally; its CSV export follows the active history filters, and the evaluation report can be printed or saved through the browser's PDF option.

Video uploads are decoded temporarily for preview details (duration, frame count, and FPS), then discarded. Images are previewed locally only. The TAMS model does not use uploaded media frames, so Live Detection intentionally shows no generated cyclist overlays or event timeline. Do not present its metadata predictions as video-based analysis. The app uses raw Fault labels `0`/`1` until their semantics are documented.

For ONNX inference, keep `tams_v2.onnx.data` beside `tams_v2.onnx`.

### Google Colab

The notebook can also be opened in Google Colab and run with **Runtime → Run all**. Select a GPU runtime for faster training.

---

## 📂 Project Structure

```text
TAMS-Bicycle-Accident-Fault-Detection/
│── app.py
│── tams_inference.py
│── TAMS-Bicycle-Accident-Fault-Detection.ipynb
│── Final_project_report.pdf
│── requirements.txt
│── README.md
│── Outputs/tams_v2_outputs/
│   ├── client_demo.html
│   ├── tams_v2_weights.pth
│   ├── tams_v2.onnx (+ external weights)
│   └── tams_v2_config.json / tams_v2_report.html
│── data/CycleCrash/ (metadata and upstream source; video URLs are not local clips)
```
## 📊 Outputs and Results

### Confusion Matrix
![Confusion Matrix](Outputs/confusion_matrix.png)

### ROC Curve
![ROC Curve](Outputs/roc_curve.png)

### Accuracy Graph
![Accuracy](Outputs/accuracy_graph.png)

### Final output
![Final output](Outputs/final_output.png)

---

## 🌍 Future Enhancements

* Train and independently validate a video-based model before video inference
* Refit encoders within each training fold to prevent validation leakage
* Document and validate the meaning of raw Fault labels 0 and 1
* Mobile deployment
* Explainable AI dashboard
* Multi-class fault analysis

---

## 👩‍💻 Author

**Sarika Kamala**
Computer Science Engineering Student

GitHub: https://github.com/Sarika-21

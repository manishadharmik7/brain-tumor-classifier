# 🧠 Brain Tumor Classification using EfficientNet (MRI Images)

A deep learning project that classifies **Brain MRI images** into **Tumor** or **No Tumor** using **EfficientNetB0**, along with **Grad-CAM visualizations**, and a fully deployed **Streamlit web app on Heroku**.

This project provides:

* ✔️ A trained EfficientNet model (`best_model.keras`)
* ✔️ A production-ready **Streamlit** interface
* ✔️ **Grad-CAM heatmaps** to highlight tumor regions
* ✔️ End-to-end **deployment on Heroku**
* ✔️ Clean preprocessing pipeline & training code

---

## 🚀 Features

### **🔍 1. Brain Tumor Detection**

* Classifies MRI as:

  * **Tumor**
  * **Healthy / No Tumor**

### **📊 2. EfficientNet-Based Classifier**

* Transfer learning on **EfficientNetB0**
* Data augmentation
* Early stopping & checkpointing
* Balanced preprocessing for better performance

### **🔥 3. Grad-CAM Heatmaps**

* Generates heatmaps to show **where the model is focusing**
* Overlays heatmaps on the MRI for interpretability

### **🌐 4. Streamlit Web App**

* Clean UI
* Image upload
* Prediction + confidence score
* Grad-CAM overlay
* Fully responsive

### **☁️ 5. Heroku Deployment**

* `Procfile`
* `setup.sh`
* `requirements.txt`
* Auto-starts Streamlit on `$PORT`

---

## 🏗 Project Structure

```
brain-tumor-classification/
│── app.py
│── README.md
│── requirements.txt
│── Procfile
│── setup.sh
│── Dockerfile
│── gradcam_utils.py
│── .gitignore   ← (this file)
│── models/      
│── venv/       
│── dataset/  

```

---

## 🧪 Model Training

We trained the model on popular open-source brain tumor MRI datasets using:

* EfficientNetB0 (pretrained on ImageNet)
* Image augmentation
* Binary cross-entropy
* Adam optimizer
* Grad-CAM for interpretability

A clean preprocessing pipeline ensures consistent input shape, scaling, and augmentation.

---

## 🎯 Performance (Sample)

| Metric    | Result     |
| --------- | ---------- |
| Accuracy  | **94–96%** |
| Precision | **0.95**   |
| Recall    | **0.94**   |

(*Values depend on dataset splits*)

---

## 🖥 Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

---

## ☁️ Deployment (Heroku)

We use:

* **Procfile**
* **setup.sh**
* **Heroku Buildpacks**

Push to Heroku:

```bash
git push heroku main
```

---

## 📸 UI Preview

* Image upload
* Prediction output
* Confidence percentage
* Grad-CAM heatmap overlay

---

## 🧑‍💻 Tech Stack

* Python
* TensorFlow / Keras
* EfficientNet
* NumPy, OpenCV, PIL
* Streamlit
* Heroku

---

## 🙌 Acknowledgements

* Brain MRI open datasets
* EfficientNet research
* Streamlit team
* Grad-CAM paper

---



---

# 🦴 Bone Fracture Detection & Report Generation System

## 📌 Overview

This project is an **AI-powered Bone Fracture Detection System** that uses a trained YOLO model to detect fractures from medical images and automatically generates a detailed medical-style report.

It combines:

* 🤖 Deep Learning (YOLOv11)
* 🌐 Web Development (HTML, CSS, JavaScript)
* ⚙️ Backend API (Flask)

---

## 🚀 Features

* Upload X-ray image
* Detect bone fractures using trained YOLO model
* Display **annotated image**
* Generate **detailed medical report**
* Include:

  * Findings
  * Symptoms
  * Risk analysis
* Generate **custom patient report** with:

  * Name
  * Age
  * Village
  * Margin formatting (report-style output)

---

## 🧠 Project Workflow

### 1️⃣ Model Training (Jupyter Notebook)

* Dataset prepared and structured
* Training done using **YOLOv11**
* Training file: `.ipynb`
* Configuration:

  * `dataset.yaml`
  * Images + labels
* Output:

  * `best.pt` (trained model)
  * `last.pt` (last checkpoint)

---

### 2️⃣ Model Integration

* Trained model (`best.pt`) is loaded into backend
* Used for real-time prediction

---

### 3️⃣ Frontend Development

* Built using:

  * HTML
  * CSS
  * JavaScript

#### Features:

* Image upload UI
* Result display section
* Report view

---

### 4️⃣ Backend (Flask API)

* Built using **Flask**
* Handles:

  * Image upload
  * Model inference
  * Report generation

#### Flow:

```
User Upload → Flask API → YOLO Model → Prediction → Response
```

---

### 5️⃣ Output Generation

#### 🖼️ Annotated Image

* Detected fracture areas highlighted

#### 📄 Report Includes:

* Patient Details:

  * Name
  * Age
  * Village
* Findings
* Symptoms
* Risk Level
* Final Conclusion

---

## 📂 Project Structure

```
├── Dataset/
├── static/
├── templates/
├── app.py
├── best.pt
├── last.pt
├── yolo11n.pt
├── dataset.yaml
├── package.json
├── package-lock.json
├── .gitignore
├── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Flask App

```bash
python app.py
```

### 4. Open Browser

```
http://127.0.0.1:5000/
```

---

## 📊 Tech Stack

| Layer    | Technology            |
| -------- | --------------------- |
| AI Model | YOLOv11               |
| Backend  | Flask                 |
| Frontend | HTML, CSS, JavaScript |
| Language | Python                |

---

## 🧪 How It Works

1. User uploads X-ray image
2. Flask receives image
3. YOLO model processes image
4. Fracture detected (if present)
5. Annotated image generated
6. Report created with:

   * Findings
   * Symptoms
   * Risk
7. Final report displayed/downloaded


---

## 👨‍💻 Author

**Sunil Kumar Muduli**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!


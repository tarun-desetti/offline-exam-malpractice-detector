# 🛡️ Offline Examination Malpractice Detector

An AI-powered Computer Vision system designed to detect malpractice activities in offline examination halls using real-time video surveillance.

---

## 🚀 Project Overview

Offline Examination Malpractice Detector is a smart invigilation system that uses Deep Learning and Computer Vision techniques to monitor student behavior during exams and automatically detect suspicious activities.

The system reduces human dependency and improves fairness and transparency in traditional examination environments.

---

## 🎯 Problem Statement

Manual invigilation in large examination halls:

- Prone to human error  
- Cannot monitor all students simultaneously  
- Inefficient in large-scale setups  

This project builds an automated AI-based surveillance system to detect:

- Head turning (looking sideways)
- Looking back
- Suspicious body movements
- Abnormal posture
- Multiple person detection
- Unauthorized activity

---

## 🧠 Technologies Used

- Python  
- OpenCV  
- YOLO (Object Detection)  
- Deep Learning  
- Django  
- HTML, CSS, JavaScript  
- Bootstrap  

---

## 🏗️ System Architecture

1. Video input from CCTV / camera  
2. Frame extraction using OpenCV  
3. Person detection using YOLO  
4. Behavior analysis  
5. Suspicious activity classification  
6. Alert generation  

---

## 📂 Project Structure

offline-exam-malpractice-detector/

├── ML/                  # Detection models and scripts  
├── static/              # CSS, JS, images  
├── templates/           # HTML templates  
├── manage.py  
├── requirements.txt  
└── README.md  

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

git clone https://github.com/tarun-desetti/offline-exam-malpractice-detector.git  
cd offline-exam-malpractice-detector  

### 2️⃣ Create Virtual Environment

python -m venv venv  

Windows:  
venv\Scripts\activate  

Mac/Linux:  
source venv/bin/activate  

### 3️⃣ Install Dependencies

pip install -r requirements.txt  

### 4️⃣ Run the Project

python manage.py runserver  

---

## 📊 Features

- Real-time video monitoring  
- AI-based person detection  
- Suspicious movement detection  
- Automated alert system  
- Web dashboard interface  
- Scalable for large examination halls  

---

## 🔮 Future Improvements

- Cloud-based monitoring  
- Facial recognition integration  
- SMS / Email alert system  
- Centralized exam control panel  
- Multi-camera synchronization  

---

## 👨‍💻 Author

**Tarun Desetti**  
B.Tech CSE | Java | DSA | Web Development | Machine Learning  

📧 Email: tarundesetti@gmail.com  
🌍 India  

---
📑 Research Papers & Reports
Object Detection for Real-Time Malpractice Detection in Classrooms Using Computer Vision
[Journal of Information Systems Engineering and Management (2025)]
Explores YOLOv8-based object detection approaches tuned for exam settings.

DetectSus: Real-Time Malpractice Detection in Classrooms using Computer Vision
Final B.Tech project Phase 1 report covering methodology, system design, dataset usage, UML diagrams, basic flow and so on.

DetectSus: Real-Time Malpractice Detection in Classrooms using Computer Vision
Final B.Tech project Phase 2 report covering methodology, pilot deployment results, code working, output screenshots and so on.

These papers and reports detail the theoretical underpinnings and benchmark evaluations 
---
## ⭐ Support

If you found this project useful, consider giving it a star ⭐ on GitHub.

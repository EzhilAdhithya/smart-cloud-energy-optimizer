# ⚡ Smart Cloud Energy Optimizer

A serverless, cloud-based energy optimization system using AWS Lambda, API Gateway, and an ML model to detect power wastage in real-time.

## 🔗 Live Demo
Frontend: http://energy-project-frontend.s3-website-us-east-1.amazonaws.com  
API: https://z5hwv856uj.execute-api.us-east-1.amazonaws.com/predict

## 🧠 Architecture
Browser (S3 Static Website) → API Gateway → AWS Lambda → ML Model (S3)

## 🛠️ Tech Stack
- Frontend: HTML, CSS, JavaScript, Chart.js  
- Backend: Python (AWS Lambda)  
- Cloud: AWS S3, API Gateway, IAM, CloudWatch  
- ML: scikit-learn (Random Forest / LSTM-based logic)

## 🚀 How It Works
1. User enters Voltage & Current on the dashboard.
2. Frontend sends data to API Gateway.
3. Lambda loads ML model from S3 and predicts energy usage.
4. Result is sent back and visualized on the dashboard.
# 💻 Laptop Price Predicting Model

This project is a Machine Learning based web application that predicts the price of a laptop based on its specifications such as brand, processor, RAM, storage, and more.

## 📌 Features
- Trained using **XGBoost** and **Random Forest** models
- Visualizations of **feature importance** and **model performance**
- Flask-based web app with a simple UI for predictions
- Saves the trained model as `.pkl` file for deployment

## 🛠️ Tech Stack
- Python 🐍  
- Flask 🌐  
- Scikit-learn ⚡  
- XGBoost 📈  
- HTML/CSS (for frontend)

## 📂 Project Structure
├── app.py # Flask app
├── laptop_price_xgb.pkl # Trained model
├── index.html # Frontend template
├── feature importance.png # Feature importance visualization
├── random forest.png # Random forest results
├── actual vs predicted.png # Model performance visualization
└── top 20 features .png # Top 20 features graph

bash
Copy
Edit

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/AjitheswarAkkireddy/Laptop-price-analysis.git
   cd Laptop-price-analysis
Install dependencies:

bash
Copy
Edit
pip install -r requirements.txt
Run the Flask app:

bash
Copy
Edit
python app.py
Open the app in browser at:

cpp
Copy
Edit
http://127.0.0.1:5000/
📊 Results
Achieved good prediction accuracy using XGBoost

Important features include Processor, RAM, GPU, and Brand

✨ Author
👤 Ajitheswar Akkireddy

B.Tech (AI & DS) Student

Aspiring Software Developer

📌 GitHub: AjitheswarAkkireddy

sql
Copy
Edit

👉 Ee file ni repo root lo **README.md** ani save chesi commit & push cheyyi:  

```bash
git add README.md
git commit -m "Added README file"
git push

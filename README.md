# 🫀 Heart Disease Risk Predictor

A machine learning web application that predicts the risk of heart disease based on clinical parameters, built with **Python**, **Scikit-learn**, and **Streamlit**.

**Live Demo:** [your-app.streamlit.app](https://your-app.streamlit.app) <!-- update after deploy -->

---

## 🧠 Model

- **Algorithm:** Logistic Regression
- **Dataset:** Based on the UCI Cleveland Heart Disease dataset structure
- **Features:** 13 clinical parameters including age, blood pressure, cholesterol, ECG results, and more
- **Output:** Binary classification (Heart Disease Present / Not Present) + probability score

## 🔬 Features

- Interactive patient parameter input via sliders and dropdowns
- Real-time risk probability score
- Risk factor summary table with flag indicators
- Clean, professional UI with medical disclaimer

## 📁 Project Structure

```
heart-disease-predictor/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/heart-disease-predictor.git
cd heart-disease-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Click **Deploy** — your app is live in ~2 minutes!

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Scikit-learn | Logistic Regression model |
| Streamlit | Web app framework |
| NumPy / Pandas | Data processing |

## 👩‍💻 Author

**Kashish Garg**  
B.Tech CSE, IILM University, Greater Noida  
📧 kashishgarg375@gmail.com  
🔗 [LinkedIn](https://linkedin.com)

---

> ⚕️ *This application is for educational purposes only and is not a substitute for professional medical advice.*

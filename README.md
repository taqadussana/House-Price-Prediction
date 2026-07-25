# 🏠 House Price Prediction Dashboard (Pakistan Edition)

An AI-powered house price prediction web application built with **Python**, **Scikit-learn**, **Streamlit**, and **Plotly**. The project predicts residential property prices using a Machine Learning regression model and presents the results through an interactive dashboard designed for the Pakistani real estate market.

**Live Demo:** https://house-price-predictt.streamlit.app/

---

## Features

- Machine Learning-based house price prediction
- Interactive Streamlit dashboard
- Pakistan-specific property locations
- Plot size selection (Marla & Kanal)
- Real-time price prediction
- Interactive visualizations using Plotly
- Feature importance analysis
- Model performance metrics (R², MAE, RMSE)
- Downloadable prediction report
- Responsive and modern user interface

---

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Plotly
- Joblib

---

## Dashboard Preview

<img width="100%" src="images/dashboard.png">

*<img width="1917" height="967" alt="image" src="https://github.com/user-attachments/assets/8cee3951-e263-4859-a92d-07155c16ea7b" />
*

---

## Project Structure

```text
House-Price-Prediction/
│
├── app_pakistan.py          # Streamlit dashboard
├── train_model.py           # Model training script
├── house_data.csv           # Dataset
├── model.pkl                # Trained model
├── metrics.json             # Model evaluation metrics
├── requirements.txt
└── README.md
```

---

## Machine Learning Model

The application uses a **Random Forest Regressor** to estimate property prices.

The workflow includes:

- Data preprocessing
- Model training
- Prediction generation
- Model evaluation
- Feature importance visualization

Performance metrics displayed inside the dashboard include:

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

---

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/House-Price-Prediction.git

cd House-Price-Prediction
```

---

### 2. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Train the model

```bash
python train_model.py
```

This generates:

- model.pkl
- metrics.json

---

### 5. Launch the application

```bash
streamlit run app_pakistan.py
```

The application will open in your browser at:

```
http://localhost:8501
```

---

## Deployment

The application is deployed using **Streamlit Community Cloud**.

To deploy your own copy:

1. Push the project to GitHub.
2. Visit Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select your repository.
5. Set the main file as:

```text
app_pakistan.py
```

6. Click **Deploy**.

---

## How It Works

1. Select a property location.
2. Choose the plot size.
3. Adjust house features.
4. Click **Predict Price**.
5. View the predicted property value.
6. Explore feature importance.
7. Download the prediction report.

---

## Future Improvements

- Live property listing integration
- Deep Learning models
- Interactive maps
- Mortgage affordability calculator
- Price trend forecasting
- User authentication
- Database support
- API integration

---

## Disclaimer

This application is intended for educational and portfolio purposes.

The model is trained using publicly available housing data and demonstrates the complete Machine Learning workflow. It should not be considered a substitute for professional real estate valuation.

---

## Author

**Taqadus Sana**

AI & Machine Learning Developer

LinkedIn: https://www.linkedin.com/in/taqadus-sana/

GitHub: https://github.com/yourusername

---

## License

This project is licensed under the MIT License.

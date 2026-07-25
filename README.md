# 🏠 House Price Prediction Dashboard

An AI-powered house price prediction app built with **Streamlit**, **Scikit-learn**, and **Plotly**.
Includes a dark, professional UI, model accuracy display, feature importance chart, a
neighborhood profile selector, an animated price gauge, and a downloadable prediction report.

## Features

- 🎨 Modern dark dashboard UI
- 📍 Neighborhood / area profile selector (auto-fills realistic inputs)
- 📊 Live model accuracy metrics (R², MAE, RMSE)
- 📈 Interactive feature-importance chart
- 💵 Animated price gauge
- 📥 Downloadable prediction report (.txt)

## Project Structure

```
House-Price-Prediction/
│
├── app.py               # Streamlit dashboard (US / dark green-gold theme)
├── app_pakistan.py       # Pakistan-localized version (PKR, Marla/Kanal, local areas)
├── train_model.py        # Trains and saves the model + metrics
├── house_data.csv        # Dataset
├── model.pkl             # Trained model (generated)
├── metrics.json           # Accuracy + feature importance (generated)
├── requirements.txt
└── README.md
```

### Pakistan Edition (`app_pakistan.py`)

Same trained model underneath, but repackaged for a Pakistani client demo:

- Prices shown in **PKR (Lac / Crore)** instead of USD
- Area selector uses real Pakistani localities: DHA Lahore/Karachi, Bahria Town,
  F-7/F-8 Islamabad, Clifton, Gulberg, Model Town, Gulshan-e-Iqbal, Old City areas
- **Plot Size selector** (5 Marla / 7 Marla / 10 Marla / 1 Kanal / 2 Kanal) scales
  the estimate the way real listings do
- Field labels reworded for local context (e.g. "School Quality Index",
  "Main Road / Highway Access", "Community Development Index")
- The USD→PKR exchange rate is a constant near the top of the file
  (`USD_TO_PKR`) — update it to the current rate before a client demo

To run it, use the exact same steps as `app.py` but launch:

```bash
streamlit run app_pakistan.py
```

## Run Locally (VS Code)

1. Open the folder in VS Code, then open a terminal in it.

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   Windows PowerShell:
   ```bash
   .\venv\Scripts\Activate.ps1
   ```
   Mac/Linux:
   ```bash
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Train the model (creates `model.pkl` and `metrics.json`):

   ```bash
   python train_model.py
   ```

5. Run the app:

   ```bash
   streamlit run app.py
   ```

   It opens at `http://localhost:8501`.

## Deploy for FREE on Streamlit Community Cloud

1. Create a new GitHub repository (e.g. `house-price-prediction`).
2. Push this whole folder to it — **make sure `model.pkl` and `metrics.json` are included**
   (run `train_model.py` locally first so those files exist before pushing).
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/<your-username>/house-price-prediction.git
   git push -u origin main
   ```
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click **New app**.
5. Select your repository and branch.
6. Set the main file path to `app.py`.
7. Click **Deploy**.

In 1–2 minutes you'll get a public URL like:

```
https://house-price-predict.streamlit.app
```

Add that link to your Fiverr gig/portfolio, or take a few screenshots of the dashboard
(gauge, charts, dark UI) for your gig gallery.

## Notes for Freelance Presentation

- Mention it's a **Random Forest Regression** model — clients recognize this as "real ML."
- Show the R² score on the dashboard — it's already visible as a metric card.
- The neighborhood selector is a nice touch for demos: pick a preset, hit Predict, and the
  gauge/report update live — it demos well in a 30-second video for your gig.

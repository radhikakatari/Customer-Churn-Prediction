# Customer Churn Prediction System

This project replicates the design philosophy of the provided disease prediction reference project and implements a Streamlit app that predicts telecom customer churn.

Project structure

```
customer-churn-prediction/
│
├── app.py
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # place the CSV here
├── models/
│   ├── churn_model.sav
│   ├── scaler.sav
│   └── feature_columns.pkl
├── Model/
│   └── train_model.ipynb
├── requirements.txt
└── README.md
```

Quick start

1. Place the dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` into the `dataset/` folder.
2. Create a virtual environment and install requirements:

```bash
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
```

3. Train the model (this creates artifacts under `models/`):

```bash
# Open the notebook and run all cells, or run it from jupyter
jupyter notebook Model/train_model.ipynb
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

Notes and design choices

- Preprocessing and training are implemented in `Model/train_model.ipynb`.\n
- The notebook saves: `churn_model.sav`, `scaler.sav`, `feature_columns.pkl`, `numeric_features.pkl`.\n
- `app.py` loads these artifacts once per session (via Streamlit caching) and provides a sidebar navigation with `Home`, `Prediction`, and `About` pages.

If you want, I can run the training here (if you upload the CSV) or I can help adjust mappings/encoding to match a different preprocessing strategy.

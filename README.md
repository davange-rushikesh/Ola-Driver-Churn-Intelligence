# Ola Driver Churn Intelligence

A Streamlit dashboard that uses a saved scikit-learn model to estimate a driver's churn probability and present a risk band, feature importance, and rule-based business context.

## Features

- Driver profile inputs transformed using the feature recipes in the training notebook.
- Churn probability for the trained positive class (`1`), with low, medium, and high display bands.
- Random Forest impurity-based feature importance.
- Responsive dark dashboard with Plotly visualizations.
- Local loading of the saved model; no credentials or external API calls are required.

## Project files

```text
Ola-Driver-Churn/
├── app.py
├── ola_churn_pipeline.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

The original raw-data CSV and training notebook may remain in your local workspace. They are excluded from Git by `.gitignore` and are not needed to run the deployed dashboard.

## Model and feature notes

- `ola_churn_pipeline.pkl` contains a scikit-learn `Pipeline` whose final estimator is a `RandomForestClassifier`. The loaded model expects 19 named features in the order checked by the app.
- The model artifact was serialized with scikit-learn 1.8.0. Keep that version in the deployment environment when loading the pickle.
- The notebook creates the target as `1` when `LastWorkingDate` is present and `0` otherwise, then aggregates monthly records by driver.
- The notebook does not record human-readable mappings for the numeric gender and education values. The app therefore accepts source codes rather than assigning unverified labels.
- Income and business transformations, grade change, rating flags, and age/rating categories follow the notebook's feature-engineering code. The log-business transform uses the training-dataset minimum mean business value (`-197932.85714285713`) calculated from the local source CSV.
- Numeric input bounds follow the observed training data ranges to limit out-of-range model inputs.
- The pipeline has no scaler or preprocessing transformer; the required transformations are performed before the model call in `app.py`. The CSV's filename includes “scaler,” but it is raw monthly data, not a fitted scaler.
- The model's reported confidence is the probability assigned to its predicted class. It is not model accuracy. The repository does not claim accuracy or other validation metrics.
- Risk bands are display thresholds over the churn probability: Low `< 0.35`, Medium `0.35` to `< 0.65`, High `>= 0.65`. They do not override the classifier's prediction.
- Feature importance is Random Forest impurity-based importance and should not be read as a causal explanation.
- The explanation panel contains rule-based profile context, not model-generated reasoning or feature attribution.

## Local verification

The app and saved artifact were checked in the local Python 3.14.6 environment:

- Python syntax validation and `pip check` passed.
- Streamlit `AppTest` rendered the app, ran a prediction, and rendered both Plotly charts without app exceptions.
- Invalid business-maximum and rating-maximum inputs displayed validation errors.
- Reconstructing the notebook's features for all 2,381 drivers in the local CSV produced finite probabilities in `[0, 1]` that summed to 1 for every row.
- Low/medium/high threshold boundary checks passed.

These are functional checks only; they do not measure or claim model accuracy.

## Requirements

The pinned dependencies below match the environment used to load and test the saved model:

- Python 3.14.6
- Streamlit 1.67.0
- Pandas 3.1.1
- NumPy 2.5.5
- scikit-learn 1.8.0
- Joblib 1.6.0
- Plotly 7.2.0

Use the same Python version locally and in Community Cloud where possible. If one of the pinned versions is unavailable for the selected Python runtime, use the Python version used for verification rather than changing the scikit-learn version independently of the model artifact.

## Run locally

From the project directory in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Screenshots

Add current screenshots here after running the application, for example:

```text
![Dashboard](screenshots/dashboard.png)
![Prediction](screenshots/prediction.png)
```

## Upload to GitHub

Create an empty GitHub repository named `Ola-Driver-Churn`, then run these commands from the project directory. Replace `<YOUR-GITHUB-USERNAME>` with your account name:

```powershell
git init -b main
git add app.py ola_churn_pipeline.pkl requirements.txt README.md .gitignore
git commit -m "Prepare Ola Driver Churn Intelligence app"
git remote add origin https://github.com/<YOUR-GITHUB-USERNAME>/Ola-Driver-Churn.git
git push -u origin main
```

The model file is 4,121,922 bytes (about 3.93 MiB), below GitHub's 100 MB per-file limit. The raw CSV and notebook are intentionally not included by those upload commands.

## Deploy with Streamlit Community Cloud

1. Push the files above to the `main` branch of your GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and select **Create app**.
3. Choose the `Ola-Driver-Churn` repository, the `main` branch, and `app.py` as the entrypoint.
4. Open **Advanced settings** and choose Python 3.14, matching the verified local runtime.
5. Leave the secrets field empty; this app requires no secrets.
6. Select **Deploy** and check the application logs if dependency installation or model loading fails.
7. Test a prediction after deployment and confirm that the page renders the prediction, gauge, and feature-importance chart.

Community Cloud installs packages from `requirements.txt` when it is in the repository root or next to the app entrypoint. See the [official dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Important model safety note

Joblib model files use Python pickle serialization. Only load `ola_churn_pipeline.pkl` from a source you trust; loading a malicious or tampered pickle can execute code.

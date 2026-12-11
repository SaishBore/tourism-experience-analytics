# Tourism Experience Analytics

Predicts attraction ratings and visit mode, recommends attractions, and shows insights in a Streamlit app.

**Author:** Saish Bhalchandra Bore [LinkedIn](https://www.linkedin.com/in/saish-bore-59068926b)

**Live app:** https://tourism-experience-analytics-09.streamlit.app/

## Run the app

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Rebuild everything (in this order)

The Excel files must be in the `data` folder.

```
python step1_inspect.py
python step2_clean.py
python step3_eda.py
python step4_regression.py
python step5_classification.py
python step6_recommend.py
```

## Results

| Task | Best method | Score |
|---|---|---|
| Rating prediction | Linear Regression | R² 0.085, MSE 0.929 |
| Visit mode prediction | Gradient Boosting | Accuracy 0.523, macro F1 0.300 |
| Recommendation | Hybrid | MAP@5 0.456, hit rate@5 72.7% |

Accuracy is limited: 68% of users have only one visit. See the project report for details.

## Contents

- `data/`: source Excel files
- `step1` to `step6` scripts: inspection, cleaning, analysis and models
- `app.py`: Streamlit app
- `charts/`: exploratory charts
- `*.csv`: cleaned data and model results
- `*.joblib`: saved models

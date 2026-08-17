# Medicine Demand Prediction using Machine Learning

A simple regression project that predicts medicine demand from historical sales-style data.

## Workflow
1. Generate/load historical data
2. Clean and preprocess the data
3. Create features
4. Split into training and testing data
5. Train Linear Regression and Random Forest Regression
6. Compare MAE, RMSE and R²
7. Save the better model

## Run
```bash
pip install -r requirements.txt
python train.py
```

The script creates `medicine_demand.csv`, trains the models, prints evaluation metrics,
and saves the selected model as `medicine_demand_model.joblib`.

> For an interview, be clear that this demo uses generated sample data. Replace it with your
> actual project dataset/results when available.

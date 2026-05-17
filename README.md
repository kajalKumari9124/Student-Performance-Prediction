# Student Performance Prediction

This project uses a Machine Learning model to predict student performance based on various demographic and academic factors.

## Requirements
```bash
pip install -r requirements.txt
```

## How to Run

1. **Generate Dataset:**
   Generate the synthetic dataset containing student demographics, study hours, and test scores.
   ```bash
   python data_generator.py
   ```

2. **Train Model:**
   Train the Random Forest Regressor and evaluate its performance.
   ```bash
   python model.py
   ```

The script will output the Mean Squared Error (MSE) and R-squared score, and save the trained model as `model.pkl`.

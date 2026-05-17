import pandas as pd
import numpy as np

np.random.seed(42)
num_samples = 500

# Features: study hours, previous scores, extracurriculars, sleep hours
study_hours = np.random.uniform(1, 10, num_samples)
previous_scores = np.random.uniform(40, 100, num_samples)
extracurriculars = np.random.choice([0, 1], num_samples)
sleep_hours = np.random.uniform(4, 10, num_samples)

# Target: current score (some linear combination + noise)
current_scores = (
    study_hours * 3 +
    previous_scores * 0.5 +
    extracurriculars * 2 +
    sleep_hours * 1.5 +
    np.random.normal(0, 5, num_samples)
)

# Cap scores at 100
current_scores = np.clip(current_scores, 0, 100)

df = pd.DataFrame({
    'study_hours': study_hours,
    'previous_scores': previous_scores,
    'extracurriculars': extracurriculars,
    'sleep_hours': sleep_hours,
    'current_score': current_scores
})

df.to_csv('dataset.csv', index=False)
print("dataset.csv generated successfully with 500 samples.")

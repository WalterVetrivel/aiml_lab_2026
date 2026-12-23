import pandas as pd
import numpy as np
import os

directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Datasets')

# 1. spam.csv
print("Downloading spam.csv...")
try:
    spam_url = "https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
    df_spam = pd.read_csv(spam_url, encoding='latin-1')
    df_spam.to_csv(os.path.join(directory, 'spam.csv'), index=False)
    print("Saved spam.csv")
except Exception as e:
    print(f"Error downloading spam.csv: {e}")

# 2. heart.csv
print("Downloading heart.csv...")
try:
    heart_url = "https://raw.githubusercontent.com/dataprofessor/data/master/heart-disease-cleveland.csv"
    df_heart = pd.read_csv(heart_url)
    # The lab manual seems to use 'heartdisease' as the target column. 
    # The downloaded file might have 'target' or 'num'.
    if 'num' in df_heart.columns:
        df_heart.rename(columns={'num': 'heartdisease'}, inplace=True)
    elif 'target' in df_heart.columns:
        df_heart.rename(columns={'target': 'heartdisease'}, inplace=True)
    df_heart.to_csv(os.path.join(directory, 'heart.csv'), index=False)
    print("Saved heart.csv")
except Exception as e:
    print(f"Error downloading heart.csv: {e}")

# 3. Salary_Data.csv
print("Downloading Salary_Data.csv...")
try:
    salary_url = "https://raw.githubusercontent.com/krishnaik06/simple-Linear-Regression/master/Salary_Data.csv"
    df_salary = pd.read_csv(salary_url)
    df_salary.to_csv(os.path.join(directory, 'Salary_Data.csv'), index=False)
    print("Saved Salary_Data.csv")
except Exception as e:
    print(f"Error downloading Salary_Data.csv: {e}")

# 4. 50_Startups.csv
print("Downloading 50_Startups.csv...")
try:
    startups_url = "https://raw.githubusercontent.com/Avik-Jain/100-Days-Of-ML-Code/master/datasets/50_Startups.csv"
    df_startups = pd.read_csv(startups_url)
    df_startups.to_csv(os.path.join(directory, '50_Startups.csv'), index=False)
    print("Saved 50_Startups.csv")
except Exception as e:
    print(f"Error downloading 50_Startups.csv: {e}")

# 5. apples_and_oranges.csv
print("Generating apples_and_oranges.csv...")
# Based on common SVM examples and manual context
data_ao = {
    'Weight In Grams': [120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 115, 125, 135, 145, 155, 165, 175, 185, 195, 205],
    'Size in cm': [6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4, 7.6, 7.8, 5.9, 6.1, 6.3, 6.5, 6.7, 6.9, 7.1, 7.3, 7.5, 7.7],
    'Class': ['Orange', 'Orange', 'Orange', 'Orange', 'Orange', 'Apple', 'Apple', 'Apple', 'Apple', 'Apple',
              'Orange', 'Orange', 'Orange', 'Orange', 'Orange', 'Apple', 'Apple', 'Apple', 'Apple', 'Apple']
}
df_ao = pd.DataFrame(data_ao)
df_ao.to_csv(os.path.join(directory, 'apples_and_oranges.csv'), index=False)
print("Saved apples_and_oranges.csv")

# 6. customer_purchases.csv
print("Generating customer_purchases.csv...")
data_cp = {
    'Amount': [20, 25, 30, 40, 50, 60, 70, 80, 90],
    'Frequency': [2, 2, 1, 1, 3, 4, 3, 2, 1]
}
df_cp = pd.DataFrame(data_cp)
df_cp.to_csv(os.path.join(directory, 'customer_purchases.csv'), index=False)
print("Saved customer_purchases.csv")

# 7. animals.csv
print("Generating animals.csv...")
data_animals = {
    'Hair': [1, 1, 0, 0, 1, 0],
    'Feathers': [0, 0, 1, 1, 0, 0],
    'Eggs': [0, 0, 1, 1, 0, 1],
    'Milk': [1, 1, 0, 0, 1, 0]
}
df_animals = pd.DataFrame(data_animals)
df_animals.to_csv(os.path.join(directory, 'animals.csv'), index=False)
print("Saved animals.csv")

# 8. boston.csv
print("Downloading boston.csv...")
try:
    # load_boston was removed from scikit-learn in version 1.2, so the file is taken from an older release
    boston_url = "https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.1.3/sklearn/datasets/data/boston_house_prices.csv"
    df_boston = pd.read_csv(boston_url, skiprows=1)
    df_boston.to_csv(os.path.join(directory, 'boston.csv'), index=False)
    print("Saved boston.csv")
except Exception as e:
    print(f"Error downloading boston.csv: {e}")

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

#Load the dataset
df = pd.read_csv('../data/Housing.csv')

#preprocessing the data

#convert binary categorical (Yes/No) to numerical (1/0)
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']

for col in binary_cols:
    df[col] = df[col].map({'yes':1, 'no':0})

#one-hot encoding for the 'furnishingstatus'
df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)

#features and target variables
X = df.drop('price', axis=1)
y = df['price']

#split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#train
model = LinearRegression()
model.fit(X_train, y_train)

#Save Model
joblib.dump(model, "../model/model.pkl")

#save column order and names as it changes a order and might miss some
#columns if not explicitly preserved
joblib.dump(X.columns.tolist(), "../model/columns.pkl")

print("MODEL TRAINED!!!!")



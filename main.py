import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = pd.DataFrame({
    'study_hours':[1,2,3,4,5,6,7,8],
    'attendance':[60,65,70,75,80,85,90,95],
    'score':[40,45,50,60,68,75,85,92]
})

X = data[['study_hours','attendance']]
y = data['score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, pred))
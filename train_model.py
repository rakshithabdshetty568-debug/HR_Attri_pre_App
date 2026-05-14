import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Data
data = {
    'Age': [25, 45, 30, 50, 28, 35],
    'Salary': [25000, 80000, 40000, 90000, 30000, 50000],
    'JobRole': ['Sales', 'Manager', 'Engineer', 'Manager', 'Sales', 'Engineer'],
    'JobSatisfaction': [80, 90, 70, 95, 60, 75],
    'Experience': [1, 20, 5, 25, 2, 10],
    'OverTime': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No'],
    'WorkLifeBalance': [70, 85, 75, 90, 60, 80],
    'Department': ['HR', 'IT', 'IT', 'HR', 'Sales', 'IT'],
    'Attrition': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No']
}

df = pd.DataFrame(data)

# Encoding
le_job = LabelEncoder()
le_ot = LabelEncoder()
le_dept = LabelEncoder()
le_attr = LabelEncoder()

df['JobRole'] = le_job.fit_transform(df['JobRole'])
df['OverTime'] = le_ot.fit_transform(df['OverTime'])
df['Department'] = le_dept.fit_transform(df['Department'])
df['Attrition'] = le_attr.fit_transform(df['Attrition'])

X = df.drop('Attrition', axis=1)
y = df['Attrition']

model = RandomForestClassifier()
model.fit(X, y)

# Save
pickle.dump(model, open('model/model.pkl', 'wb'))
pickle.dump(le_job, open('model/job_encoder.pkl', 'wb'))
pickle.dump(le_ot, open('model/overtime_encoder.pkl', 'wb'))
pickle.dump(le_dept, open('model/dept_encoder.pkl', 'wb'))

print("Model saved!")
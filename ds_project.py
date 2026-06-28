import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression

# Read Dataset
df = pd.read_csv("covid_19_india.csv")

# Display Dataset
print(df)

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nShape of Dataset")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# -----------------------------
# COVID Case Analysis
# -----------------------------

print("\nCOVID-19 Analysis")

print("Total Confirmed Cases :", df["Confirmed"].sum())
print("Total Recoveries :", df["Cured"].sum())
print("Total Deaths :", df["Deaths"].sum())

# -----------------------------
# Statewise Confirmed Cases
# -----------------------------

state_cases = df.groupby("State/UnionTerritory")["Confirmed"].sum()

print("\nStatewise Confirmed Cases")
print(state_cases)

state_cases.head(10).plot(kind="bar")

plt.title("Statewise Confirmed Cases")
plt.xlabel("State")
plt.ylabel("Confirmed Cases")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# Statewise Recoveries
# -----------------------------

state_recovery = df.groupby("State/UnionTerritory")["Cured"].sum()

state_recovery.head(10).plot(kind="bar")

plt.title("Statewise Recoveries")
plt.xlabel("State")
plt.ylabel("Recovered Cases")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# Trend Chart
# -----------------------------

trend = df.groupby("Date")[["Confirmed", "Cured", "Deaths"]].sum()

trend.plot(figsize=(10,5))

plt.title("COVID-19 Trend in India")
plt.xlabel("Date")
plt.ylabel("Number of Cases")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# Scatter Plot
# -----------------------------

sns.scatterplot(x="Confirmed", y="Deaths", data=df)

plt.title("Confirmed Cases vs Deaths")
plt.xlabel("Confirmed Cases")
plt.ylabel("Deaths")
plt.show()

# -----------------------------
# Correlation Heatmap
# -----------------------------

corr = df[["Confirmed", "Cured", "Deaths"]].corr()

sns.heatmap(corr, annot=True)

plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# Linear Regression Prediction
# -----------------------------

X = df[["Confirmed"]]
y = df["Deaths"]

model = LinearRegression()

model.fit(X, y)

predicted = model.predict([[50000]])

print("\nPrediction Using Linear Regression")
print("If Confirmed Cases = 50000")
print("Predicted Deaths =", int(predicted[0]))

# -----------------------------
# Conclusion
# -----------------------------

print("\nConclusion")
print("This project analyzes COVID-19 data of India.")
print("It shows total confirmed cases, recoveries and deaths.")
print("Statewise comparison helps identify affected states.")
print("Trend charts show the spread of COVID-19 over time.")
print("Correlation heatmap shows the relationship between different variables.")
print("Linear Regression is used for simple prediction.")
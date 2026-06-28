import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
df=pd.read_csv("covid_19_india.csv")

print(df)
print(df.head())
print(df.info())
print(df.shape)
total_cases = df["Confirmed"].sum()
print("total no. of confirmed cases",total_cases)

total_recoveries = df["Cured"].sum()
print("Total no. of recovries",total_recoveries)

total_deaths = df["Deaths"].sum()
print("Total no. of deaths",total_deaths)

#STATEWISE COMPARISON
latest = df.groupby("State/UnionTerritory").last()
print(latest.head())

#TOP 10 STATES WITH HIGHEST CASES


top10 = latest.sort_values(
    by="Confirmed",
    ascending=False
).head(10)

print(top10["Confirmed"])

plt.figure(figsize=(10,5))

sns.barplot(
    x=top10.index,
    y=top10["Confirmed"]
)

plt.xticks(rotation=45)

plt.title("Top 10 States by Cases")

plt.show()

# #RCOVERIES
daily = df.groupby("Date")[["Confirmed","Cured"]].sum()

daily.plot(figsize=(10,5))

plt.title("Cases and Recoveries Trend")

plt.show()

#DEATH ANALYSIS

top_deaths = latest.sort_values(
    by="Deaths",
    ascending=False
).head(10)

print(top_deaths["Deaths"])

plt.figure(figsize=(10,5))

sns.barplot(
    x=top_deaths.index,
    y=top_deaths["Deaths"]
)

plt.xticks(rotation=45)

plt.title("Top 10 States by Deaths")

plt.show()

corr = df[
    ["Confirmed","Cured","Deaths"]
].corr()

sns.heatmap(
    corr,
    annot=True
)

plt.show()

#PREDICTION 
df["Date"] = pd.to_datetime(df["Date"])
#PREDICTION MODEL
#This model predicts total confirmed cases in India for the next 7 days.
#Linear Regression finds a simple trend line from old data and uses it for future dates.

daily_cases = df.groupby("Date")["Confirmed"].sum().reset_index()
daily_cases["Day_Number"] = range(1, len(daily_cases) + 1)

x = daily_cases[["Day_Number"]]
y = daily_cases["Confirmed"]

model = LinearRegression()
model.fit(x, y)

last_day = daily_cases["Day_Number"].max()
future_days = pd.DataFrame({
    "Day_Number": range(last_day + 1, last_day + 8)
})

predicted_cases = model.predict(future_days)

future_dates = pd.date_range(
    start=daily_cases["Date"].max() + pd.Timedelta(days=1),
    periods=7
)

prediction_result = pd.DataFrame({
    "Date": future_dates,
    "Predicted Confirmed Cases": predicted_cases.astype(int)
})

print("Prediction for next 7 days")
print(prediction_result)

plt.figure(figsize=(10,5))
plt.plot(daily_cases["Date"], daily_cases["Confirmed"], label="Actual Confirmed Cases")
plt.plot(prediction_result["Date"], prediction_result["Predicted Confirmed Cases"], marker="o", label="Predicted Confirmed Cases")
plt.title("COVID-19 Confirmed Cases Prediction")
plt.xlabel("Date")
plt.ylabel("Confirmed Cases")
plt.legend()
plt.xticks(rotation=45)
plt.show()



#SUMMARY/CONCLUSION
print("Conclusion") 
print("Maharashtra had one of the highest numbers of COVID-19 cases.")
print("Recovery numbers increased over time.")
print("States with more cases also had more recoveries.")
print("Deaths increased with the increase in confirmed cases.")
print("The trend charts clearly show the spread of COVID-19 in India.")


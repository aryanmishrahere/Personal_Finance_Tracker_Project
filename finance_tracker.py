import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import os

DATA_FILE = "finance_data.csv"

# Create file if not exists
if not os.path.exists(DATA_FILE):
    df = pd.DataFrame(columns=["Month", "Income", "Expenses", "Savings"])
    df.to_csv(DATA_FILE, index=False)

df = pd.read_csv(DATA_FILE)

print("\n--- Personal Finance Tracker ---")

def get_float_input(prompt):
    while True:
        try:
            value = float(input(prompt))
            if value < 0:
                print("Please enter a positive number.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a numeric value.")

month = len(df) + 1

income = get_float_input("Enter your monthly income: ")
expenses = get_float_input("Enter your monthly expenses: ")

savings = income - expenses

new_data = {
    "Month": month,
    "Income": income,
    "Expenses": expenses,
    "Savings": savings
}

df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
df.to_csv(DATA_FILE, index=False)

print(f"\nMonth {month} data saved successfully!")
print(f"Savings: ₹{savings}")

# ML Prediction (minimum 3 records)
if len(df) >= 3:
    X = df[["Month"]]
    y = df["Savings"]

    model = LinearRegression()
    model.fit(X, y)

    future_months = [[month + 1], [month + 2], [month + 3]]
    predictions = model.predict(future_months)

    print("\nPredicted Savings for Next 3 Months:")
    for i, pred in enumerate(predictions, start=month + 1):
        print(f"Month {i}: ₹{int(pred)}")

    plt.figure()
    plt.plot(df["Month"], y, marker="o", label="Actual Savings")
    plt.plot(df["Month"], model.predict(X), linestyle="--", label="Predicted Trend")
    plt.xlabel("Month")
    plt.ylabel("Savings")
    plt.title("Monthly Savings Trend")
    plt.legend()
    plt.grid(True)
    plt.show()
else:
    print("\nAdd data for at least 3 months to see predictions.")

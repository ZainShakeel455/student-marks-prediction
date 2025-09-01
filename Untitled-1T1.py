# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Step 2: Create a sample dataset (you can replace this with CSV later)
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [20, 25, 35, 40, 50, 60, 65, 75, 85, 95]
}
df = pd.DataFrame(data)

# Step 3: Split data into features (X) and labels (y)
X = df[["Hours_Studied"]]  # input
y = df["Marks"]            # output

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Test the model
y_pred = model.predict(X_test)

print("Predicted Marks for Test Set:", y_pred)
print("Actual Marks for Test Set:", y_test.values)

# Step 7: Run the model on new data
new_hours = [[7.5]]  # Example: student studied 7.5 hours
predicted_marks = model.predict(new_hours)
print("Predicted Marks for 7.5 study hours:", predicted_marks[0])

# Step 8: (Optional) Visualize
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Hours vs Marks Prediction")
plt.show()
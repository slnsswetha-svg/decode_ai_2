# ==========================================
# AI Data Classification Using Iris Dataset
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# Load Dataset
# ==========================================

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = y

print("=" * 50)
print("IRIS DATASET")
print("=" * 50)

print("\nFirst 5 Rows:\n")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nTarget Classes:")
print(iris.target_names)

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n" + "=" * 50)
print("TRAIN TEST SPLIT")
print("=" * 50)

print("Training Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================
# Train Model
# ==========================================

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# ==========================================
# Prediction on Test Data
# ==========================================

y_pred = model.predict(X_test)

print("\nPredicted Labels:")
print(y_pred)

print("\nActual Labels:")
print(y_test)

# ==========================================
# Model Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"Accuracy : {accuracy*100:.2f}%")

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:\n")
print(cm)

# ==========================================
# Predict New Flower
# ==========================================

print("\n" + "=" * 50)
print("PREDICT YOUR OWN FLOWER")
print("=" * 50)

try:

    sepal_length = float(input("Enter Sepal Length (cm): "))
    sepal_width = float(input("Enter Sepal Width (cm): "))
    petal_length = float(input("Enter Petal Length (cm): "))
    petal_width = float(input("Enter Petal Width (cm): "))

    new_flower = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(new_flower)

    flower_name = iris.target_names[prediction[0]]

    print("\nPredicted Flower Species:", flower_name)

except ValueError:
    print("\nInvalid input! Please enter only numbers.")

# ==========================================
# Visualizations
# ==========================================
# ==========================================
# VISUALIZATION MENU
# ==========================================

plot_df = df.copy()

plot_df["Species"] = plot_df["Species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

while True:

    print("\n==============================")
    print("VISUALIZATION MENU")
    print("==============================")
    print("1. Scatter Plot")
    print("2. Pair Plot")
    print("3. Confusion Matrix Heatmap")
    print("4. Histograms (All Features)")
    print("5. Exit")

    choice = input("\nEnter your choice (1-5): ")

    if choice == "1":

        plt.figure(figsize=(8,6))

        sns.scatterplot(
            data=plot_df,
            x="sepal length (cm)",
            y="petal length (cm)",
            hue="Species",
            s=100
        )

        plt.title("Scatter Plot")
        plt.show()

    elif choice == "2":

        sns.pairplot(plot_df, hue="Species")
        plt.show()

    elif choice == "3":

        plt.figure(figsize=(6,5))

        sns.heatmap(
            cm,
            annot=True,
            cmap="Blues",
            fmt="d",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names
        )

        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        plt.show()

    elif choice == "4":

        plt.figure(figsize=(10,8))

        plt.subplot(2,2,1)
        sns.histplot(df["sepal length (cm)"], kde=True)
        plt.title("Sepal Length")

        plt.subplot(2,2,2)
        sns.histplot(df["sepal width (cm)"], kde=True)
        plt.title("Sepal Width")

        plt.subplot(2,2,3)
        sns.histplot(df["petal length (cm)"], kde=True)
        plt.title("Petal Length")

        plt.subplot(2,2,4)
        sns.histplot(df["petal width (cm)"], kde=True)
        plt.title("Petal Width")

        plt.tight_layout()
        plt.show()

    elif choice == "5":
        print("\nThank you for using the AI Flower Classification System!")
        break

    else:
        print("\nInvalid choice! Please enter a number between 1 and 5.")

    # Confusion Matrix Heatmap
    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        cmap="Blues",
        fmt="d",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.show()

print("\nProject Completed Successfully!")
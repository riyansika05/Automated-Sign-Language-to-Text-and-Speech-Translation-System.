import os
import csv
import pickle
import numpy as np


# ==========================================
# SETTINGS
# ==========================================

DATASET_DIR = "dataset"
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "sign_model.pkl")

ALPHABETS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Number of nearest samples used for prediction
K = 5


# ==========================================
# CREATE MODEL FOLDER
# ==========================================

os.makedirs(MODEL_DIR, exist_ok=True)


print("\n==========================================")
print("     SIGN LANGUAGE MODEL TRAINING")
print("==========================================\n")


# ==========================================
# LOAD A-Z DATA
# ==========================================

X = []
y = []


for letter in ALPHABETS:

    csv_file = os.path.join(
        DATASET_DIR,
        letter,
        "data.csv"
    )

    if not os.path.exists(csv_file):

        print(f"{letter}: data.csv NOT FOUND")
        continue

    count = 0

    with open(
        csv_file,
        "r",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            # 1 label + 63 landmark values
            if len(row) != 64:
                continue

            try:

                label = row[0].upper()

                features = [
                    float(value)
                    for value in row[1:]
                ]

                X.append(features)
                y.append(label)

                count += 1

            except ValueError:

                continue

    print(f"{letter}: {count} samples loaded")


# ==========================================
# CHECK DATA
# ==========================================

if len(X) == 0:

    print("\nERROR: No valid training data found.")
    print("Please check dataset folders.")
    exit()


# Convert to NumPy arrays

X = np.array(
    X,
    dtype=np.float32
)

y = np.array(y)


print("\n==========================================")
print("TOTAL SAMPLES :", len(X))
print("TOTAL FEATURES:", X.shape[1])
print("TOTAL CLASSES  :", len(np.unique(y)))
print("CLASSES        :", sorted(np.unique(y)))
print("==========================================\n")


# ==========================================
# NORMALIZE FEATURES
# ==========================================

mean = np.mean(
    X,
    axis=0
)

std = np.std(
    X,
    axis=0
)

std[std == 0] = 1

X_normalized = (
    X - mean
) / std


# ==========================================
# SAVE TRAINING DATA
# ==========================================

model_data = {

    "X": X_normalized,

    "y": y,

    "mean": mean,

    "std": std,

    "k": K,

    "classes": sorted(
        np.unique(y)
    )
}


# ==========================================
# SAVE MODEL
# ==========================================

with open(
    MODEL_FILE,
    "wb"
) as file:

    pickle.dump(
        model_data,
        file
    )


# ==========================================
# SIMPLE TRAINING CHECK
# ==========================================

print("Checking training data...")

correct = 0

# Check maximum 500 random samples
test_count = min(
    500,
    len(X_normalized)
)

indices = np.random.choice(
    len(X_normalized),
    test_count,
    replace=False
)


for index in indices:

    sample = X_normalized[index]

    # Calculate distance from all samples
    distances = np.linalg.norm(
        X_normalized - sample,
        axis=1
    )

    # Ignore itself
    distances[index] = np.inf

    # Get nearest K samples
    nearest_indices = np.argsort(
        distances
    )[:K]

    nearest_labels = y[
        nearest_indices
    ]

    # Majority vote
    labels, counts = np.unique(
        nearest_labels,
        return_counts=True
    )

    prediction = labels[
        np.argmax(counts)
    ]

    if prediction == y[index]:
        correct += 1


accuracy = (
    correct / test_count
) * 100


print("\n==========================================")
print("MODEL TRAINING COMPLETED")
print("==========================================")

print(
    f"Training check accuracy: {accuracy:.2f}%"
)

print(
    f"\nModel saved successfully:"
)

print(
    MODEL_FILE
)

print("\n==========================================")
print("NEXT STEP:")
print("Run sign_detection.py")
print("==========================================")
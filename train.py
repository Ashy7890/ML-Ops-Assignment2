from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from joblib import dump

def main():
    print("Downloading Olivetti dataset...")
    data = fetch_olivetti_faces(shuffle=True, random_state=42)
    X = data.data
    y = data.target

    print("Splitting into train/test (70/30)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    print("Training DecisionTreeClassifier...")
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)

    print("Saving model to savedmodel.pth ...")
    dump({'model': clf, 'X_test': X_test, 'y_test': y_test}, 'savedmodel.pth')
    print("Training complete.")

if __name__ == "__main__":
    main()

from pathlib import Path
import cv2, joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from common import faces_and_embeddings

X_train, y_train, X_test, y_test = [], [], [], []
for folder in sorted(p for p in Path("dataset").iterdir() if p.is_dir()):
    embs = []
    for path in sorted(folder.glob("*.jpg")):
        img = cv2.imread(str(path))
        _, e = faces_and_embeddings(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if len(e) == 1:            # skip images with no face or several faces
            embs.append(e[0])
    if len(embs) < 5:
        print("Not enough good images for", folder.name)
        continue
    cut = int(len(embs) * 0.8)     # last 20% of each student kept for testing
    X_train += embs[:cut]; y_train += [folder.name] * cut
    X_test += embs[cut:];  y_test += [folder.name] * (len(embs) - cut)

models = {"SVM": SVC(kernel="linear"), "KNN": KNeighborsClassifier(n_neighbors=3)}
scores = {}
for label, model in models.items():
    pred = model.fit(X_train, y_train).predict(X_test)
    scores[label] = accuracy_score(y_test, pred)
    print(f"\n{label}: accuracy = {scores[label]:.3f}")
    print(classification_report(y_test, pred))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=45)
    plt.title(label); plt.tight_layout(); plt.savefig(f"confusion_{label}.png"); plt.close()

best = max(scores, key=scores.get)
X, y = np.array(X_train + X_test), np.array(y_train + y_test)
centroids = {n: X[y == n].mean(axis=0) for n in np.unique(y)}
joblib.dump({"model": models[best].fit(X, y), "centroids": centroids}, "model.joblib")
print("Saved best model:", best)

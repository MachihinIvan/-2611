# -2611

ZIP = "/content/oscillograms_4215884057_2836413600.zip"


import zipfile, os, numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Распаковка
with zipfile.ZipFile(ZIP) as z:
    z.extractall("/content/oscillograms")

# Загрузка данных
BASE = "/content/oscillograms"
dirs = sorted(os.listdir(BASE))
X, y = [], []
for label, d in enumerate(dirs):
    folder = os.path.join(BASE, d)
    for fname in sorted(f for f in os.listdir(folder) if f.endswith('.xlsx')):
        wb = load_workbook(os.path.join(folder, fname), read_only=True)
        vals = [row[1] for i, row in enumerate(wb.active.iter_rows(values_only=True)) if i > 0]
        X.append(vals); y.append(label)

X = np.array(X)

# Признаки
Xf = np.abs(np.fft.rfft(X, axis=1))
X_feat = np.hstack([X, Xf])
X_train, X_test, y_train, y_test = train_test_split(X_feat, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Обучение
clf = MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=300, early_stopping=True, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Метрики
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1:        {f1_score(y_test, y_pred):.4f}")
print(f"Всего: {len(X)}, на класс: {len(X)//2}, train: {len(y_train)}, test: {len(y_test)}, test на класс: {len(y_test)//2}")

# Матрица ошибок
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap='Blues')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Прибор 1","Прибор 2"])
ax.set_yticklabels(["Прибор 1","Прибор 2"])
ax.set_xlabel("Предсказание")
ax.set_ylabel("Истинный класс")
ax.set_title("Матрица ошибок")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=130)
plt.show()

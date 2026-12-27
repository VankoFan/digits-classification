from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "images"
RESULTS = ROOT / "results"


def metrics_by_class(cm, digit):
    """Для выбранной цифры считаем все остальные классы отрицательными."""
    TP = cm[digit, digit]
    FP = np.sum(cm[:, digit]) - TP
    FN = np.sum(cm[digit, :]) - TP
    TN = np.sum(cm) - TP - FP - FN
    if TP + FP == 0:
        precision = np.nan
    else:
        precision = TP / (TP + FP)
    if TP + FN == 0:
        recall = np.nan
    else:
        recall = TP / (TP + FN)

    if 2 * TP + FP + FN == 0:
        f1 = np.nan
    else:
        f1 = 2 * TP / (2 * TP + FP + FN)
    metric_dict = {
        "digit": digit,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    return metric_dict


def analyze_data(X, y, images):
    print("Размеры массивов X, y и images", X.shape, y.shape, images.shape)
    print("Диапазон яркости", np.min(X), np.max(X))
    print("Пропуски в X", np.sum(np.isnan(X)))
    classes, count = np.unique(y, return_counts=True)
    print("Количество изображений каждой цифры", count)

    plt.figure(figsize=(9, 3.5))
    bars = plt.bar(classes, count, color="#15796e")
    plt.bar_label(bars, padding=3)
    plt.ylim(0, 210)
    plt.xticks(classes)
    plt.xlabel("Цифра")
    plt.ylabel("Число изображений")
    plt.title("Распределение цифр в наборе Digits")
    plt.tight_layout()
    plt.savefig(IMAGES / "class_distribution.png", dpi=150)


def show_errors(X_valid, y_valid, predict_val):
    mask_val = y_valid == predict_val
    fact_loss = y_valid[~mask_val]
    wrong_predictions = predict_val[~mask_val]
    wrong_images = X_valid[~mask_val]
    print("Ошибки на валидации", len(fact_loss))
    if len(fact_loss) == 0:
        return

    classes, count = np.unique(fact_loss, return_counts=True)
    print("Больше всего ошибок у цифр", classes[count == np.max(count)])

    # Один индекс связывает картинку, правильную цифру и прогноз.
    rows = (len(fact_loss) + 4) // 5
    plt.figure(figsize=(9, 2 * rows + 0.7))
    plt.suptitle("Ошибки на валидации  •  метка → прогноз", fontsize=15)
    for i in range(len(fact_loss)):
        plt.subplot(rows, 5, i + 1)
        plt.imshow(wrong_images[i].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
        plt.title(f"{fact_loss[i]} → {wrong_predictions[i]}", color="#a93724")
        plt.axis("off")
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(IMAGES / "prediction_errors.png", dpi=150)


def evaluate(y_true, predicted, name, title):
    cm = confusion_matrix(y_true, predicted, labels=range(10))
    results = []
    for digit in range(10):
        metric_dict = metrics_by_class(cm, digit)
        results.append(metric_dict)

    metrics = pd.DataFrame(results)
    errors = np.sum(metrics["FN"])
    # В этой задаче каждая ошибка добавляет один FN и один FP.
    assert errors == np.sum(y_true != predicted)
    assert errors == np.sum(metrics["FP"])
    print(title, "• ошибок", errors, "• Accuracy", accuracy_score(y_true, predicted))
    print(metrics.sort_values(by="f1"))
    metrics.to_csv(RESULTS / f"{name}_metrics.csv", index=False)

    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(cmap="Blues", colorbar=False)
    plt.title(f"{title} • матрица ошибок")
    plt.xlabel("Прогноз")
    plt.ylabel("Фактическая цифра")
    plt.tight_layout()
    plt.savefig(IMAGES / f"{name}_matrix.png", dpi=150)


def main():
    IMAGES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # 1. Каждая строка X содержит 64 значения яркости.
    digits = load_digits()
    X = digits.data
    y = digits.target
    images = digits.images
    analyze_data(X, y, images)

    # 2. Сначала выделяем 20% на валидацию, затем четверть остатка на тест.
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_train, y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train
    )

    # 3. Обучаем оба шага Pipeline на Train.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X_train, y_train)
    predict_train = pipeline.predict(X_train)
    predict_val = pipeline.predict(X_valid)

    comparison = [{
        "model": "LogisticRegression",
        "train_accuracy": accuracy_score(y_train, predict_train),
        "valid_accuracy": accuracy_score(y_valid, predict_val)
    }]

    # 4. Оставляем те же преобразованные признаки, что и в исходном эксперименте.
    x_train_scaler = pipeline["scaler"].transform(X_train)
    x_valid_scaler = pipeline["scaler"].transform(X_valid)
    depths = [2, 5, 10, None]
    for depth in depths:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
        tree.fit(x_train_scaler, y_train)
        pred_train = tree.predict(x_train_scaler)
        pred_val = tree.predict(x_valid_scaler)
        comparison.append({
            "model": f"Tree max_depth={depth}",
            "train_accuracy": accuracy_score(y_train, pred_train),
            "valid_accuracy": accuracy_score(y_valid, pred_val)
        })
        print("Ограничение глубины", depth, "• фактическая глубина", tree.get_depth())

    table = pd.DataFrame(comparison)
    print(table)
    table.to_csv(RESULTS / "comparison.csv", index=False)

    # 5. По Accuracy на валидации выбрана логистическая регрессия.
    show_errors(X_valid, y_valid, predict_val)
    evaluate(y_valid, predict_val, "validation", "Валидация")

    # 6. Проверяем выбранную модель без повторного обучения.
    predict_test = pipeline.predict(X_test)
    evaluate(y_test, predict_test, "test", "Тест")
    print(classification_report(y_test, predict_test, digits=4))
    plt.show()


if __name__ == "__main__":
    main()

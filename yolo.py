"""
Дообучение YOLO на датасете (классы: accident, car)
"""

from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np
import shutil

# ========== НАСТРОЙКИ ==========
DATASET_PATH = r"E:\PycharmProjects\Different_NN\Car Accident yolo"
EPOCHS = 100
BATCH_SIZE = 8
IMGSZ = 416
WORKERS = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "training_results_v8"

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# ===============================


def save_plots(results_path, save_dir):
    """Сохранение только совместных графиков"""

    csv_path = Path(results_path) / "results.csv"
    if not csv_path.exists():
        print(f"Файл результатов не найден: {csv_path}")
        return

    data = pd.read_csv(csv_path)
    plt.style.use('default')

    # 1. Совместный график mAP50 и mAP50:95
    fig, ax = plt.subplots(figsize=(10, 6))
    if 'metrics/mAP50(B)' in data.columns:
        ax.plot(data['epoch'], data['metrics/mAP50(B)'], label='mAP50',
                color='green', linewidth=2, marker='o')
    if 'metrics/mAP50-95(B)' in data.columns:
        ax.plot(data['epoch'], data['metrics/mAP50-95(B)'], label='mAP50:95',
                color='purple', linewidth=2, marker='s', linestyle='--')
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('mAP')
    ax.set_title('mAP50 и mAP50:95')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_dir / 'map_combined.png', dpi=300)
    plt.close()

    # 2. Совместный график Precision и Recall
    fig, ax = plt.subplots(figsize=(10, 6))
    if 'metrics/precision(B)' in data.columns:
        ax.plot(data['epoch'], data['metrics/precision(B)'], label='Precision',
                color='blue', linewidth=2, marker='^')
    if 'metrics/recall(B)' in data.columns:
        ax.plot(data['epoch'], data['metrics/recall(B)'], label='Recall',
                color='red', linewidth=2, marker='v')
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('Значение')
    ax.set_title('Precision и Recall')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_dir / 'precision_recall_combined.png', dpi=300)
    plt.close()

    # 3. Совместный график FNR и FPR для ДТП
    recall = data['metrics/recall(B)'].values if 'metrics/recall(B)' in data.columns else None
    precision = data['metrics/precision(B)'].values if 'metrics/precision(B)' in data.columns else None

    if recall is not None and precision is not None:
        fnr = 1 - recall
        fpr = 1 - precision

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(data['epoch'], fnr, label='FNR (пропущенные ДТП)',
                color='red', linewidth=2, marker='o')
        ax.plot(data['epoch'], fpr, label='FPR (ложные срабатывания)',
                color='blue', linewidth=2, marker='s')
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Доля ошибок')
        ax.set_title('FNR и FPR для класса ДТП')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(save_dir / 'fnr_fpr_combined.png', dpi=300)
        plt.close()

    # Сохраняем лучшие результаты
    if 'metrics/mAP50(B)' in data.columns:
        best_idx = data['metrics/mAP50(B)'].idxmax()
        best_map50 = data['metrics/mAP50(B)'].max()
        best_map = data['metrics/mAP50-95(B)'].max() if 'metrics/mAP50-95(B)' in data.columns else 0
        best_precision = data['metrics/precision(B)'].max() if 'metrics/precision(B)' in data.columns else 0
        best_recall = data['metrics/recall(B)'].max() if 'metrics/recall(B)' in data.columns else 0

        with open(save_dir / 'best_results.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("ЛУЧШИЕ РЕЗУЛЬТАТЫ\n")
            f.write("=" * 50 + "\n")
            f.write(f"Лучший mAP50: {best_map50:.4f}\n")
            f.write(f"Лучший mAP50:95: {best_map:.4f}\n")
            f.write(f"Лучший Precision: {best_precision:.4f}\n")
            f.write(f"Лучший Recall: {best_recall:.4f}\n")
            f.write(f"Лучший FNR: {1 - best_recall:.4f}\n")
            f.write(f"Лучший FPR: {1 - best_precision:.4f}\n")

    plt.close('all')


def save_confusion_matrix(model, data_yaml, save_path):
    """Сохранение матрицы ошибок"""
    try:
        results = model.val(data=data_yaml, conf=0.25, iou=0.45)
        if hasattr(results, 'confusion_matrix') and results.confusion_matrix is not None:
            matrix = results.confusion_matrix.matrix[:3, :3]
            row_sums = matrix.sum(axis=1)
            matrix_norm = np.divide(matrix, row_sums[:, np.newaxis], where=row_sums[:, np.newaxis] != 0)
            matrix_norm = np.nan_to_num(matrix_norm)

            fig, ax = plt.subplots(figsize=(10, 8))
            classes = ['ДТП', 'Автомобиль', 'Фон']
            im = ax.imshow(matrix_norm, interpolation='nearest', cmap='Blues')
            ax.figure.colorbar(im, ax=ax)
            ax.set(xticks=np.arange(3), yticks=np.arange(3), xticklabels=classes, yticklabels=classes,
                   title='Матрица ошибок', ylabel='Истинная метка', xlabel='Предсказанная метка')
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

            for i in range(3):
                for j in range(3):
                    if matrix_norm[i, j] > 0:
                        ax.text(j, i, f'{matrix_norm[i, j]:.2%}', ha="center", va="center",
                                color="white" if matrix_norm[i, j] > 0.5 else "black")
            plt.tight_layout()
            plt.savefig(save_path, dpi=300)
            plt.close()
    except Exception as e:
        print(f"Матрица ошибок не сохранена: {e}")


if __name__ == "__main__":
    print("=" * 50)
    print("ОБУЧЕНИЕ YOLO")
    print("=" * 50)
    print(f"Устройство: {DEVICE}")

    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Очистка старых папок
    runs_dir = Path("runs/train")
    if runs_dir.exists():
        for old_run in runs_dir.glob("accident_detection*"):
            shutil.rmtree(old_run, ignore_errors=True)

    # Обучение
    model = YOLO("yolov8n.pt")
    model.train(
        data=DATASET_PATH + "/data.yaml",
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMGSZ,
        workers=WORKERS,
        device=DEVICE,
        name="accident_detection",
        project="runs/train",
        exist_ok=True,
        plots=False
    )

    results_path = Path("runs/train/accident_detection")

    # Создание графиков
    print("\nСоздание графиков...")
    save_plots(results_path, save_dir)

    # Матрица ошибок
    print("Создание матрицы ошибок...")
    save_confusion_matrix(model, DATASET_PATH + "/data.yaml", save_dir / 'confusion_matrix.png')

    # Итоговый отчёт
    with open(save_dir / 'training_summary.txt', 'w', encoding='utf-8') as f:
        f.write(f"Модель: YOLOv8\nЭпохи: {EPOCHS}\nУстройство: {DEVICE}\n")
        f.write(f"Лучшая модель: {results_path / 'weights/best.pt'}\n")
        f.write("Классы: 0=ДТП, 1=Автомобиль\n")

    print("\n" + "=" * 50)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print(f"Результаты: {save_dir.absolute()}")
    print(f"Модель: {results_path / 'weights/best.pt'}")
    print("=" * 50)
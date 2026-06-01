"""
Partial Fine-Tuning YOLO: заморозка Backbone (слои 0-9), обучение Neck и Head
Ранняя остановка: 30 эпох без улучшения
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
SAVE_DIR = "training_results_freeze_backbone"

# Параметры partial fine-tuning
FREEZE_LAYERS = 10
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.0003
PATIENCE = 30

# Умеренная аугментация
AUGMENTATION = {
    'hsv_h': 0.01, 'hsv_s': 0.5, 'hsv_v': 0.3,
    'degrees': 3.0, 'translate': 0.05, 'scale': 0.3,
    'shear': 1.0, 'perspective': 0.0, 'flipud': 0.0,
    'fliplr': 0.5, 'mosaic': 0.3, 'mixup': 0.1, 'copy_paste': 0.1,
}

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# ===============================


def save_plots(results_path, save_dir):
    """Сохранение совместных графиков"""

    csv_path = Path(results_path) / "results.csv"
    if not csv_path.exists():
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
    ax.set_title('mAP50 и mAP50:95 (Partial Fine-Tuning)')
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
    ax.set_title('Precision и Recall (Partial Fine-Tuning)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_dir / 'precision_recall_combined.png', dpi=300)
    plt.close()

    # 3. Совместный график FNR и FPR
    recall = data['metrics/recall(B)'].values if 'metrics/recall(B)' in data.columns else None
    precision = data['metrics/precision(B)'].values if 'metrics/precision(B)' in data.columns else None

    if recall is not None and precision is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(data['epoch'], 1 - recall, label='FNR (пропущенные ДТП)',
                color='red', linewidth=2, marker='o')
        ax.plot(data['epoch'], 1 - precision, label='FPR (ложные срабатывания)',
                color='blue', linewidth=2, marker='s')
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Доля ошибок')
        ax.set_title('FNR и FPR для ДТП (Partial Fine-Tuning)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(save_dir / 'fnr_fpr_combined.png', dpi=300)
        plt.close()

    # Сохраняем лучшие результаты
    if 'metrics/mAP50(B)' in data.columns:
        best_idx = data['metrics/mAP50(B)'].idxmax()
        with open(save_dir / 'best_results.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("ЛУЧШИЕ РЕЗУЛЬТАТЫ (Partial Fine-Tuning)\n")
            f.write("=" * 50 + "\n")
            f.write(f"Лучший mAP50: {data['metrics/mAP50(B)'].max():.4f}\n")
            f.write(
                f"Лучший mAP50:95: {data['metrics/mAP50-95(B)'].max() if 'metrics/mAP50-95(B)' in data.columns else 0:.4f}\n")
            f.write(
                f"Лучший Precision: {data['metrics/precision(B)'].max() if 'metrics/precision(B)' in data.columns else 0:.4f}\n")
            f.write(
                f"Лучший Recall: {data['metrics/recall(B)'].max() if 'metrics/recall(B)' in data.columns else 0:.4f}\n")
            f.write(f"\nРанняя остановка: patience={PATIENCE}\n")
            f.write(f"Всего эпох: {len(data)}\n")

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
                   title='Матрица ошибок (Partial Fine-Tuning)', ylabel='Истинная метка', xlabel='Предсказанная метка')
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
    print("PARTIAL FINE-TUNING YOLO (заморозка Backbone)")
    print("=" * 50)
    print(f"Устройство: {DEVICE}")
    print(f"Заморожено слоев: {FREEZE_LAYERS} (Backbone)")
    print(f"Ранняя остановка: {PATIENCE} эпох без улучшения")

    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Очистка старых папок
    runs_dir = Path("runs/train")
    if runs_dir.exists():
        for old_run in runs_dir.glob("accident_partial*"):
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
        name="accident_partial",
        project="runs/train",
        exist_ok=True,
        plots=False,
        # Partial fine-tuning параметры
        freeze=FREEZE_LAYERS,
        lr0=LEARNING_RATE,
        lrf=0.01,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        # Аугментация
        **AUGMENTATION,
        # Дополнительно
        cos_lr=True,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
    )

    results_path = Path("runs/train/accident_partial")

    # Создание графиков
    print("\nСоздание графиков...")
    save_plots(results_path, save_dir)

    # Матрица ошибок
    print("Создание матрицы ошибок...")
    save_confusion_matrix(model, DATASET_PATH + "/data.yaml", save_dir / 'confusion_matrix.png')

    # Итоговый отчёт
    with open(save_dir / 'training_summary.txt', 'w', encoding='utf-8') as f:
        f.write(f"Метод: Partial Fine-Tuning (заморозка Backbone)\n")
        f.write(f"Заморожено слоев: {FREEZE_LAYERS}\n")
        f.write(f"Эпохи: {EPOCHS}, patience: {PATIENCE}\n")
        f.write(f"LR: {LEARNING_RATE}, Weight decay: {WEIGHT_DECAY}\n")
        f.write(f"Лучшая модель: {results_path / 'weights/best.pt'}\n")

    print("\n" + "=" * 50)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print(f"Результаты: {save_dir.absolute()}")
    print(f"Модель: {results_path / 'weights/best.pt'}")
    print("=" * 50)
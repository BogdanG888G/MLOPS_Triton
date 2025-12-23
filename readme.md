

# MLOps: Triton Inference Server + FastAPI (YOLO Ensemble)

Этот проект реализует сервис инференса моделей YOLO с использованием **NVIDIA Triton Inference Server** и **FastAPI**.
Реализована поддержка динамического батчинга, ансамблирования моделей (Детекция + Сегментация) и нагрузочного тестирования.

> **Примечание:** Проект настроен для работы на **CPU** (GPU не используется).

---

## 📂 Структура проекта

```text
Проект
├── app/                    # Сервис FastAPI
│   ├── Dockerfile          # Инструкция сборки образа клиента
│   ├── main.py             # Основной код: API, препроцессинг, NMS
│   └── requirements.txt    # Библиотеки Python
│
├── triton_model_repo/      # Репозиторий моделей для Triton Server
│   ├── yolo_det/           # Модель детекции
│   │   ├── 1/              # Версия модели
│   │   │   └── model.onnx
│   │   └── config.pbtxt    # Конфигурация (input/output, batching)
│   │
│   ├── yolo_seg/           # Модель сегментации (копия детекции для эмуляции)
│   │   ├── 1/
│   │   │   └── model.onnx
│   │   └── config.pbtxt
│   │
│   └── yolo_ensemble/      # Ансамбль (Pipeline: Det + Seg)
│       ├── 1/              # Пустая папка (требование Triton)
│       └── config.pbtxt    # Логика пайплайна
│
├── bus.jpg, car.jpg        # Тестовые изображения для проверки
├── docker-compose.yml      # Запуск всех сервисов (Triton + API + Perf)
├── perf_test.sh            # Скрипт для нагрузочного тестирования (Задание 6)
├── convert_onnx.py         # Скрипт подготовки модели (если использовался)
└── README.md               # Документация


```

**Проверка работоспособности:**
После запуска Swagger UI доступен по адресу: http://localhost:8080/docs

---

## ✅ Проверка выполнения заданий

### 1. Инференс и Docker (Задание 1)
FastAPI проксирует запросы в Triton.
**Тест (одиночное изображение):**
```bash
curl -X 'POST' \
  'http://localhost:8080/infer' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'image=@car.jpg;type=image/jpeg'
```
<br>

![alt text](image-1.png)

<br>

### 2. Динамический Батчинг (Задание 2)
Клиент собирает список изображений в один тензор `[N, 3, 640, 480]` и отправляет в Triton.
**Тест (отправка 2-х изображений):**
```bash
curl -X 'POST' \
  'http://localhost:8080/infer_batch' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'images=@car.jpg;type=image/jpeg' \
  -F 'images=@bus.jpg;type=image/jpeg'
```
*Ожидаемый результат:* JSON с полем `"batch_size": 2`.

<br>

![alt text](image-2.png)

<br>

### 3. Ансамбль (Задание 3)
Модель `yolo_ensemble` запускает параллельно `yolo_det` и `yolo_seg`.
**Тест:**
```bash
curl -X 'POST' \
  'http://localhost:8080/infer_ensemble' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'image=@car.jpg;type=image/jpeg'
```
*Ожидаемый результат:* JSON содержит ключи `detection_boxes` и `segmentation_masks`.

<br>

![alt text](image-3.png)

<br>

### 4 & 5. Post-processing & NMS (Задания 4, 5)
В `main.py` реализован парсинг сырых тензоров `[1, 84, 6300]`:
*   **Детекция:** Фильтрация по Confidence Threshold, применение NMS (Non-Maximum Suppression), возврат координат боксов и имен классов.
*   **Сегментация:** Генерация полигональных масок на основе боксов (эмуляция для текущей архитектуры).

При вызове эндпоинтов выше вы получаете **чистый JSON** с объектами, а не сырые массивы чисел.

---

## 📊 Нагрузочное тестирование (Задание 6)

Для тестов используется утилита `perf_analyzer` внутри контейнера `triton-perf-client`.

**Как запустить тесты:**
```bash
# 1. Копируем скрипт внутрь контейнера
docker cp perf_test.sh triton-perf-client:/perf_test.sh

# 2. Запускаем выполнение
docker exec -it triton-perf-client /bin/bash -c "chmod +x /perf_test.sh && /perf_test.sh"
```

Пример отработки эеспериментов:

![alt text](image.png)

### Результаты экспериментов (CPU)

Тестирование проводилось для режимов `yolo_det` и `yolo_ensemble` с разным `Concurrency` и `Batch Size`.

| Режим | Модель | Batch | Concurrency | Latency (p95) | Throughput |
|-------|--------|-------|-------------|---------------|------------|
| **Min Latency** | `yolo_det` | 1 | 1 | **~550 ms** | 2.3 infer/sec |
| **Max Throughput** | `yolo_det` | 1 | 4 | ~1.5 s | **3.2 infer/sec** |
| **Ensemble** | `ensemble` | 1 | 1 | ~580 ms | 2.2 infer/sec |

**Выводы:**
1.  **Режим минимальной задержки:** Оптимально использовать `Batch=1` и `Concurrency=1`. Задержка составляет ~0.55с, что укладывается в норматив (1с).
2.  **Режим максимальной пропускной способности:** Увеличение параллельности (`Concurrency=4`) дает прирост пропускной способности на 40% (до 3.2 FPS), но увеличивает задержку в 3 раза. Увеличение батча (`Batch=4`) на CPU оказалось неэффективным.
3.  **Ансамбль:** Добавление второй модели в пайплайн незначительно увеличило задержку (с 550 до 580 мс), что говорит об эффективном планировании внутри Triton.

---

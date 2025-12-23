#!/bin/bash

# Настройки
URL="triton:8001"
PROTOCOL="grpc"
SHAPE="images:3,640,480"

echo "========================================"
echo "🚀 Starting Triton Performance Tests (CPU Mode)"
echo "========================================"

# Функция для запуска теста
run_test() {
    MODEL=$1
    BATCH=$2
    CONCURRENCY=$3
    
    echo ""
    echo "----------------------------------------"
    echo "🧪 Testing: Model=$MODEL | Batch=$BATCH | Concurrency=1:$CONCURRENCY"
    echo "----------------------------------------"
    
    # --measurement-interval 15000: Ждем 15 секунд (чтобы успеть прогнать медленные запросы)
    # --stability-percentage 999: Отключаем строгую проверку стабильности (чтобы получить хоть какие-то цифры на CPU)
    
    perf_analyzer -m $MODEL -u $URL -i $PROTOCOL \
        --shape $SHAPE \
        -b $BATCH \
        --concurrency-range 1:$CONCURRENCY \
        --measurement-interval 15000 \
        --stability-percentage 999 \
        --percentile 95
}

# 1. Тест одиночной модели
# Concurrency 1 (Один поток) - Базовая латентность
run_test "yolo_det" 1 1

# Concurrency 4 - Проверка throughput
run_test "yolo_det" 1 4

# 2. Тест с батчем (Batch 4)
run_test "yolo_det" 4 2

# 3. Тест Ансамбля (Самый тяжелый)
# Только concurrency 1, иначе на CPU будем ждать вечность
run_test "yolo_ensemble" 1 1

# Ансамбль с батчем 2
run_test "yolo_ensemble" 2 1

echo ""
echo "✅ Tests Completed!"
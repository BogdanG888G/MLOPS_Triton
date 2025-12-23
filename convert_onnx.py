import onnx
from onnx import helper, shape_inference

def fix_model_completely(input_path, output_path):
    """
    Делаем модель совместимой с динамическим батчем в Triton.
    Вместо фиксированного [1, ...] ставим ["batch", ...].
    """
    print(f"📦 Загружаем: {input_path}")
    model = onnx.load(input_path)
    
    # 1. Меняем opset (обычно 17-19 самые стабильные для Triton/ORT)
    for opset in model.opset_import:
        if opset.domain == "":
            opset.version = 19
    model.ir_version = 9
    
    # 2. ДЕЛАЕМ ВХОД ДИНАМИЧЕСКИМ: ["batch", 3, 640, 480]
    # Если оставить [1, ...], Triton не сможет менять размер батча!
    for i, inp in enumerate(model.graph.input):
        if inp.name == "images":
            print(f"\n🔧 Исправляем вход '{inp.name}' на динамический батч...")
            fixed_shape = helper.make_tensor_value_info(
                "images",
                inp.type.tensor_type.elem_type,
                ["batch", 3, 640, 480]  # "batch" позволяет менять кол-во картинок
            )
            model.graph.input[i].CopyFrom(fixed_shape)
    
    # 3. ДЕЛАЕМ ВЫХОД ДИНАМИЧЕСКИМ: ["batch", 84, 6300]
    # 6300 якорей корректно для 640x480. (Для 640x640 было бы 8400)
    for i, out in enumerate(model.graph.output):
        if out.name == "output0":
            print(f"🔧 Исправляем выход '{out.name}' на динамический батч...")
            fixed_shape = helper.make_tensor_value_info(
                "output0",
                out.type.tensor_type.elem_type,
                ["batch", 84, 6300] 
            )
            model.graph.output[i].CopyFrom(fixed_shape)
    
    # 4. Обновляем информацию о размерностях внутри графа
    print("\n🧠 Запускаем shape inference...")
    try:
        model = shape_inference.infer_shapes(model)
    except Exception as e:
        print(f"⚠️ Warning при shape_inference (игнорируем, если модель работает): {e}")

    # 5. Сохраняем
    onnx.save(model, output_path)
    print(f"\n✅ Модель сохранена: {output_path}")
    print("Теперь в конфиге Triton можно ставить max_batch_size > 0")

if __name__ == "__main__":
    fix_model_completely(
        "model.onnx", 
        "triton_model_repo/yolo_det/1/model.onnx"
    )
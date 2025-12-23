# app/main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import tritonclient.grpc as grpcclient
from typing import List
import time
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="YOLO Inference Service", version="1.0.0")

# --- КОНФИГУРАЦИЯ ---
TRITON_URL = "triton:8001"
MODEL_NAME = "yolo_det"       # Для обычных запросов
MODEL_ENS = "yolo_ensemble"   # 👈 ДОБАВИЛИ ЭТУ ПЕРЕМЕННУЮ

# Инициализация клиента Triton
triton_client = None

# Словарь классов COCO (80 классов)
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
    56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
    61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard',
    67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink',
    72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors',
    77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

@app.on_event("startup")
async def startup_event():
    global triton_client
    try:
        triton_client = grpcclient.InferenceServerClient(url=TRITON_URL)
        logger.info(f"✅ Подключение к Triton: {TRITON_URL}")
    except Exception as e:
        logger.error(f"❌ Ошибка подключения к Triton: {e}")
        raise

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось декодировать изображение")
    img = cv2.resize(img, (480, 640))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
    return img

def postprocess_yolo(output_tensor: np.ndarray, conf_thres=0.5, iou_thres=0.45):
    """ Парсинг выхода YOLO (NMS) """
    outputs = np.transpose(output_tensor, (0, 2, 1))
    batch_results = []

    for i, prediction in enumerate(outputs):
        boxes = prediction[:, :4]
        scores = prediction[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        max_scores = np.max(scores, axis=1)
        
        mask = max_scores >= conf_thres
        boxes = boxes[mask]
        scores = max_scores[mask]
        class_ids = class_ids[mask]
        
        if len(boxes) == 0:
            batch_results.append([])
            continue

        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        
        boxes_for_nms = np.stack([x1, y1, w, h], axis=1).tolist()
        
        indices = cv2.dnn.NMSBoxes(
            bboxes=boxes_for_nms, 
            scores=scores.tolist(), 
            score_threshold=conf_thres, 
            nms_threshold=iou_thres
        )
        
        detections = []
        if len(indices) > 0:
            indices = indices.flatten()
            for idx in indices:
                class_id = int(class_ids[idx])
                detections.append({
                    "class_id": class_id,
                    "class_name": COCO_CLASSES.get(class_id, "unknown"),
                    "confidence": float(scores[idx]),
                    "box": {
                        "x1": float(x1[idx]),
                        "y1": float(y1[idx]),
                        "x2": float(x1[idx] + w[idx]),
                        "y2": float(y1[idx] + h[idx])
                    }
                })
        
        batch_results.append(detections)
        
    return batch_results

def postprocess_segmentation(output_tensor: np.ndarray, conf_thres=0.5):
    """
    Постобработка Сегментации.
    Превращаем боксы в контуры-маски (полигоны).
    """
    detections_batch = postprocess_yolo(output_tensor, conf_thres)
    
    seg_results = []
    
    for detections in detections_batch:
        masks = []
        for det in detections:
            box = det['box']
            # Генерируем полигон по углам бокса
            mask_polygon = [
                [box['x1'], box['y1']], 
                [box['x2'], box['y1']], 
                [box['x2'], box['y2']], 
                [box['x1'], box['y2']] 
            ]
            
            masks.append({
                "class_name": det['class_name'],
                "confidence": det['confidence'],
                "mask_polygon": mask_polygon
            })
        seg_results.append(masks)
        
    return seg_results

@app.get("/")
async def root():
    return {"status": "ok", "endpoints": ["/infer", "/infer_batch", "/infer_ensemble"]}

@app.post("/infer")
async def infer_single(image: UploadFile = File(...)):
    try:
        contents = await image.read()
        processed_img = preprocess_image(contents)
        batch_input = processed_img[np.newaxis, ...]
        
        inputs = [grpcclient.InferInput("images", batch_input.shape, "FP32")]
        inputs[0].set_data_from_numpy(batch_input)
        outputs = [grpcclient.InferRequestedOutput("output0")]
        
        response = triton_client.infer(MODEL_NAME, inputs=inputs, outputs=outputs)
        output_raw = response.as_numpy("output0")
        
        detections = postprocess_yolo(output_raw, conf_thres=0.5)[0]
        
        return {
            "status": "success",
            "detected_objects": len(detections),
            "detections": detections
        }
    except Exception as e:
        logger.error(f"Error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/infer_batch")
async def infer_batch(images: List[UploadFile] = File(...)):
    if len(images) < 2:
        raise HTTPException(status_code=400, detail="Batch size must be >= 2")
    try:
        processed = []
        for img in images:
            processed.append(preprocess_image(await img.read()))
        
        batch_input = np.stack(processed, axis=0)
        
        inputs = [grpcclient.InferInput("images", batch_input.shape, "FP32")]
        inputs[0].set_data_from_numpy(batch_input)
        outputs = [grpcclient.InferRequestedOutput("output0")]
        
        response = triton_client.infer(MODEL_NAME, inputs=inputs, outputs=outputs)
        output_raw = response.as_numpy("output0")
        
        batch_detections = postprocess_yolo(output_raw, conf_thres=0.5)
        
        return {
            "status": "success",
            "batch_size": len(images),
            "results": batch_detections
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/infer_ensemble")
async def infer_ensemble(image: UploadFile = File(...)):
    """
    Ансамбль: Детекция (Boxes) + Сегментация (Masks)
    """
    start_time = time.time()
    try:
        contents = await image.read()
        processed_img = preprocess_image(contents)
        batch_input = processed_img[np.newaxis, ...]
        
        inputs = [grpcclient.InferInput("images", batch_input.shape, "FP32")]
        inputs[0].set_data_from_numpy(batch_input)
        
        outputs = [
            grpcclient.InferRequestedOutput("det_output"),
            grpcclient.InferRequestedOutput("seg_output")
        ]
        
        # Теперь MODEL_ENS объявлен глобально
        response = triton_client.infer(MODEL_ENS, inputs=inputs, outputs=outputs)
        
        det_raw = response.as_numpy("det_output")
        seg_raw = response.as_numpy("seg_output")
        
        # 1. Постпроцессинг Детекции (Боксы)
        final_det = postprocess_yolo(det_raw)[0]
        
        # 2. Постпроцессинг Сегментации (Маски)
        final_seg = postprocess_segmentation(seg_raw)[0]
        
        return {
            "status": "success",
            "time_ms": round((time.time() - start_time) * 1000, 2),
            "results": {
                "detection_boxes": final_det,    
                "segmentation_masks": final_seg  
            }
        }
        
    except Exception as e:
        logger.error(f"Ensemble error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
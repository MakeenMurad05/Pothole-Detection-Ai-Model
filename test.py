            # --- Here is the training code ---



 # !pip install ultralytics roboflow -q #
print("✅ تم التثبيت.")

# 2. تنزيل الداتاست الجديدة (Pothole Detection)
# !pip install roboflow #

from roboflow import Roboflow
rf = Roboflow(api_key="BTBYG3SzyBIm0s0GkGJd")
project = rf.workspace("model-training-6ezyd").project("pothole-detection-9uyrx")
version = project.version(3)
dataset = version.download("yolov8")

# ========================================================
# 3. البحث عن ملف البيانات
import glob
yaml_files = glob.glob('/content/**/data.yaml', recursive=True)

if yaml_files:
    dataset_yaml_path = yaml_files[0]
    print(f"✅ ملف البيانات الجديد: {dataset_yaml_path}")

    # 4. بدء التدريب
    from ultralytics import YOLO

    print("🚀 جاري تدريب المودل للتمييز بين الحفر...")

    # نستخدم yolov8n.pt كبداية
    model = YOLO('yolov8n.pt')

    model.train(
        data=dataset_yaml_path,
        epochs=70,       # 50 دورة كافية، ولو تبي دقة خارقة ديرها 70
        imgsz=640,
        batch=16,
        name='Pothole Detection' # سميناه اسم مميز
    )
else:
    print("❌ لم يتم العثور على الداتاست، تأكد من لصق كود Roboflow بشكل صحيح.")

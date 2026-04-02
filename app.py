import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np


import cv2
import os
import numpy as np

import random # تأكد من إضافة هذا السطر في أعلى الملف

tab1, tab2 = st.tabs(["إدخال بيانات", "تقييم النموذج"])

with tab1:
    
    st.set_page_config(page_title="Pothole Detector", layout="wide")
    st.title("🚜 واجهة اكتشاف الحفر")

    # تحميل النموذج
    @st.cache_resource
    def load_model():
        return YOLO('best.pt') # تأكد أن الملف في نفس المجلد

    model = load_model()

    uploaded_file = st.file_uploader("اختر صورة للكشف عن الحفر...", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='الصورة المرفوعة', use_column_width=True)
    
        if st.button('بدء الفحص 🚀'):
            # تشغيل النموذج
            results = model.predict(image, conf=0.4)
        
            # رسم النتائج على الصورة
            res_plotted = results[0].plot()
            res_plotted = res_plotted[:, :, ::-1] 

            st.image(res_plotted, caption='نتائج الاكتشاف', width=500)
            st.success(f"تم العثور على {len(results[0].boxes)} حفرة.")
         
with tab2:



    # إعداد المسارات (تأكد أن المجلدات موجودة في مشروعك بهذا الاسم)
    test_img_dir = "test/images"
    test_label_dir = "test/labels"

    # الحصول على قائمة بأول 10 صور
    if os.path.exists(test_img_dir):
        #image_files = [f for f in os.listdir(test_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))][:10]

        # جلب كل الصور المتاحة أولاً
        all_images = [f for f in os.listdir(test_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

        # اختيار 10 صور عشوائية منها
        image_files = random.sample(all_images, min(len(all_images), 10))
        
        for file_name in image_files:
            st.divider()
            cols = st.columns(2) # عمود للحقيقة وعمود للتوقع
            
            img_path = os.path.join(test_img_dir, file_name)
            label_path = os.path.join(test_label_dir, file_name.rsplit('.', 1)[0] + '.txt')
            
            # --- 1. رسم النتيجة الحقيقية (Ground Truth) ---
            img_gt = cv2.imread(img_path)
            h, w, _ = img_gt.shape
            
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f.readlines():
                        cls, x, y, nw, nh = map(float, line.split())
                        # تحويل إحداثيات YOLO إلى إحداثيات بكسل
                        x1 = int((x - nw/2) * w)
                        y1 = int((y - nh/2) * h)
                        x2 = int((x + nw/2) * w)
                        y2 = int((y + nh/2) * h)
                        cv2.rectangle(img_gt, (x1, y1), (x2, y2), (0, 255, 0), 3) # لون أخضر للحقيقة
                        cv2.putText(img_gt, "True", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # --- 2. تشغيل التوقع (Prediction) ---
            results = model.predict(img_path, conf=0.4)
            img_pred = results[0].plot() # YOLO يرسم الصناديق باللون الأحمر افتراضياً
            
            # --- 3. العرض في التبويبات ---
            with cols[0]:
                st.image(img_gt[:, :, ::-1], caption=f"الحقيقة (Ground Truth): {file_name}", use_container_width=True)
            with cols[1]:
                # تحويل BGR إلى RGB للتوقع أيضاً
                st.image(img_pred[:, :, ::-1], caption=f"توقع النموذج (Prediction): {file_name}", use_container_width=True)
                
            # --- 4. توضيح الفرق ---
            actual_count = 0
            if os.path.exists(label_path):
                with open(label_path, 'r') as f: actual_count = len(f.readlines())
            pred_count = len(results[0].boxes)
            
            if actual_count == pred_count:
                st.success(f"✅ تطابق: الحقيقة {actual_count} | التوقع {pred_count}")
            else:
                st.warning(f"⚠️ فرق: الحقيقة {actual_count} | التوقع {pred_count}")

    else:
        st.error("لم يتم العثور على مجلد test_data. تأكد من وجود الصور والملصقات.")
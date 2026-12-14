# ملخص التقدم (التحديث 2): Smart Exam Cheating Detection

> احفظه في `docs/PROGRESS.md` (يستبدل القديم). آخر تحديث: 11 ديسمبر 2026.

## الفكرة
موديل **YOLO11n واحد** بيكشف لايف من كاميرا اللاب 6 كلاسات: `phone` و`face_front` و`face_left` و`face_right` و`face_up` و`face_down`. الهدف: **كشف** الموبايل واتجاه الراس فقط (من غير قرار غش/مش غش).
قاعدة اليمين والشمال: حسب اللي ظاهر في الصورة (الوش ناحية يمين الصورة = `face_right`)، **والكاميرا لايف من غير mirror**.

## اللي خلص
- Python 3.12.7 + `venv` + `ultralytics` + `opencv-python`، والكاميرا شغالة.
- هيكل الفولدرات: `configs` و`data/raw` و`docs` و`models` و`scripts` و`src` و`tests` + (`.dockerignore` و`.gitignore` و`Dockerfile` و`README.md` و`requirements.txt` لسه فاضيين).
- تصوير حوالي 1087 صورة بـ `scripts/collect_data.py`، وبعد التنضيف **999 صورة**.
- التعليم على Roboflow (Bounding Box) وتم رفعهم للداتا.
  - Workspace: `alis-workspace-gdtsi`
  - Project: `exam-proctoring-nlolf`
  - Version: `1` (**2411 صورة** بعد Augmentation 3x: سطوع ±15% وتمويه حتى 2px وضوضاء 1.49%، من غير flip، وResize 640×640)
  - التقسيم: 706 تدريب / 195 مراجعة / 98 اختبار.
- التدريب على Colab (T4): `yolo11n.pt`، 50 epoch، حوالي 23 دقيقة.

## نتيجة التدريب (على صور المراجعة)
| المقياس | القيمة |
|---|---|
| Precision | 0.983 |
| Recall | 0.985 |
| mAP50 | 0.990 |
| mAP50-95 | 0.774 |

لكل كلاس mAP50-95: face_down 0.765، face_front 0.757، face_left 0.798، face_right 0.785، face_up 0.797، phone 0.744.
حجم الموديل 5.5MB.

**تنبيه:** الأرقام أحلى من الواقع لأن الصور اتصورت متتالية (التدريب والمراجعة شبه بعض). الاختبار الحقيقي هو التجربة الحية.

## الملفات المهمة
- `models/best.pt`: الموديل المتدرب (**لازم يتنزّل من Colab ويتحط هنا، وعمل نسخة احتياطية**).
- `src/live_detect.py`: التشغيل اللايف.
- الـ API Key بتاع Roboflow **سري**: ما يترفعش على GitHub.

## الخطوة الجاية بالظبط
1. تأكد إن `best.pt` في فولدر `models`، و`live_detect.py` في فولدر `src`.
2. من فولدر المشروع:
   ```
   venv\Scripts\activate
   python src/live_detect.py
   ```
3. الخروج: `q` أو `Esc` أو اقفل النافذة.
4. جرّب: بص يمين/شمال/فوق/تحت، وطلّع موبايل (في إيدك وتحت قريب من حافة الكادر)، وإضاءة مختلفة، وشخص تاني قدام الكاميرا.
5. ابعت رقم الـ FPS، وإيه اللي اتكشف صح وإيه غلط.
6. لو في حالة بتفشل: نصوّر صور زيادة للحالة دي، نعلّمها في Roboflow، نعمل Version جديد، ونعيد التدريب.
   - ممكن نرفع `--conf` (الافتراضي 0.5) لو فيه كشف غلط كتير.

## الباقي بعد كده
1. تظبيط الموديل حسب التجربة.
2. `README.md` وتنظيف المشروع.
3. GitHub: `.gitignore` يتجاهل `venv/` و`data/` و`models/*.pt` وأي ملف فيه API Key.
4. Docker: `Dockerfile` للتشغيل على صور وفيديوهات (الكاميرا اللايف من جوه Docker على ويندوز صعبة، فالعرض بـ `python` عادي).
5. تجربة كل السيناريوهات قبل العرض بكام يوم.

## ملاحظات
- Ultralytics YOLO ترخيصه **AGPL-3.0**، اذكره في التقرير.
- الموديل بيكشف **لفّة الراس** مش حركة العين لوحدها (حد معروف).

## مشاكل قابلتنا وحلها
- `python` مش موجود: تثبيت Python 3.12 مع Add to PATH.
- PyTorch `WinError 126 / shm.dll`: تثبيت VC++ Redistributable (https://aka.ms/vs/17/release/vc_redist.x64.exe).
- أخطاء إملائية في أسماء الملفات (`scr`، `Dokerfile`، `requirmements`): اتصلحت.
- `q` مش بتقفل: الكيبورد عربي أو Caps Lock أو النافذة مش عليها الفوكس، أو `Ctrl+C` في الـ Terminal.
- في Roboflow: Polygon بدل Bounding Box (غلط)، وزرار Add to Dataset في شاشة التعليم بيضيف صورة واحدة، والإضافة الجماعية من صفحة الـ Job.
## مشكلة معروفة (11 ديسمبر)
- face_right ضعيف في التجربة الحية، والموديل بيفضّل face_left عليه.
- الخطة: افحص الكلاسين في Roboflow، صوّر ~150 صورة face_right (و50 face_left) بتنوع أكبر، Version جديد، إعادة تدريب.
- الكود فيه --swap-lr (تبديل الأسماء وقت العرض) وبيعرض اتجاه واحد للوش.
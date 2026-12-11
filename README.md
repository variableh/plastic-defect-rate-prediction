# بستهٔ تحویل: پیش‌بینی نرخ مردودی تولید

## فایل‌ها
- `notebook.ipynb`: کد، بررسی داده، تحلیل اکتشافی، آموزش و ارزیابی دو مدل.
- `report.md`: گزارش کوتاه نتایج و محدودیت‌ها.
- `data/raw/modelo.xlsx`: دادهٔ ورودی پروژه.
- `outputs/test_predictions.csv`: یک پیش‌بینی برای هر سفارش آزمون، همراه با شناسهٔ ردیف اصلی و پیش‌بینی هر دو مدل.
- `outputs/model_comparison.csv`: MAE اعتبارسنجی و آزمون برای هر دو مدل و مدل منتخب.
- `outputs/top10_errors.csv`: ده سفارش با بیشترین خطای مطلق مدل منتخب.
- `outputs/selected_baseline.joblib`: مدل منتخب نهایی.
- `outputs/catboost_candidate.cbm`: مدل CatBoost آموزش‌دیده برای مقایسه؛ مدل منتخب نهایی نیست.

## اجرا
از پوشهٔ اصلی پروژه اجرا کنید:

```powershell
python -m pip install pandas numpy matplotlib scikit-learn catboost openpyxl jupyter
jupyter notebook notebook.ipynb
```

سپس در Jupyter گزینهٔ **Restart Kernel and Run All Cells** را اجرا کنید. نوت‌بوک فایل‌های خروجی را به‌صورت خودکار در پوشهٔ `outputs/` می‌نویسد. مسیر داده در نوت‌بوک نسبت به پوشهٔ اصلی پروژه است.

## هدف و تصمیم مدل
نرخ مردودی برابر است با `rejected_products / total_production * 100` و MAE بر حسب واحد درصد گزارش می‌شود. تقسیم داده بر اساس تاریخ و با حفظ تمام سفارش‌های یک روز در یک بخش انجام می‌شود. انتخاب بین Baseline و CatBoost فقط با MAE اعتبارسنجی و آستانهٔ بهبود عملی ۰٫۰۱ واحد درصد انجام می‌شود.

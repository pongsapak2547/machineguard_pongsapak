# Xenu Machine Guard: ทำนายเครื่องจักรขัดข้องล่วงหน้าด้วย MLP

**CS461 Final Project: AI for Business Solutions** · Track 3.3 Predictive Maintenance

**สมาชิกกลุ่ม Xenu**

- ดำรงค์ สว่างวงศ์
- ชิษณุพงศ์ มัดจุปะ
- พงศภัค สงวนสุทธิ์

## ภาพรวม

โรงงานจำนวนมากรอให้เครื่องเสียก่อนค่อยซ่อม สายการผลิตจึงหยุดโดยไม่ได้วางแผน มีของเสียในไลน์ และต้องจ่ายค่าซ่อมฉุกเฉิน โปรเจกต์นี้เทรน **MLP ด้วย PyTorch** ให้อ่านค่าเซนเซอร์ 5 ตัวกับเกรดสินค้า แล้วประเมินความน่าจะเป็นที่เครื่องจะเสีย ถ้าเกินเกณฑ์จะแจ้งให้ส่งช่างเข้าตรวจก่อนเครื่องพัง เพื่อเปลี่ยนการซ่อมฉุกเฉินเป็นการซ่อมตามแผน

**โมเดลสุดท้าย (T027):** MLP 15 → 128 → 128 → 1 (18,689 parameters) · Adam lr 0.0036 · batch 16 · Dropout 0.05 · L2 0.0001 · สูงสุด 150 epochs + Early Stopping (patience 25) คืนน้ำหนักของ epoch ที่ validation loss ต่ำสุด · เกณฑ์แจ้งเตือน 0.21 เลือกจากผล out-of-fold ของ train + validation ให้ต้นทุนรวมต่ำสุด

**Input 15 ตัว:** เซนเซอร์ 5 · เกรดสินค้า 3 (one-hot) · feature ทางฟิสิกส์ 3 (Temp diff, Power, Strain) · feature ตามกลไกการเสีย 4 (`strain_ratio`, `power_out`, `heat_risk`, `wear_200`)

| อยากดู | ไปที่ |
|---|---|
| รายงาน (5 หน้า) และสไลด์นำเสนอ | [รายงาน PDF](docs/Xenu_CS461_Final_Report.pdf) · [สไลด์ PDF](docs/Xenu_CS461_Slides.pdf) · ไฟล์ Word/PowerPoint และแบบฟอร์มเสนอหัวข้ออยู่ใน [`docs/`](docs/) |
| ผลเทียบกับ Baseline | [ผลบนชุดทดสอบ](#ผลบนชุดทดสอบ-1500-เครื่อง-เสียจริง-51-เครื่อง) |
| การเทียบ Optimizer, Learning rate และ Regularization | [Model Tuning & Optimization](#model-tuning--optimization) |
| การเพิ่ม feature และที่มาของโมเดลสุดท้าย | [เพิ่ม feature ตามกลไกการเสีย](#เพิ่ม-feature-ตามกลไกการเสีย-แล้วจูนใหม่) |
| ผลทุกการทดลองเป็นตาราง | [`results/experiment_models.csv`](results/experiment_models.csv) และ [`results/experiment_runs.csv`](results/experiment_runs.csv) |
| ส่วนเสริม LSTM ทำนายอายุที่เหลือ | [`extension_lstm/`](extension_lstm/README.md) |
| เว็บสาธิต | [วิธีรัน Web App](#วิธีรัน-web-app) หรือดับเบิลคลิก `start_web.bat` บน Windows |
| โค้ดทุกขั้นตอนในไฟล์เดียว | [โน้ตบุ๊ก Colab](notebooks/Xenu_Predictive_Maintenance_MLP.ipynb) |

![หน้าแรกของ Web App](figures/web_home.png)

### ผลบนชุดทดสอบ (1,500 เครื่อง เสียจริง 51 เครื่อง)

| โมเดล | Threshold | จับได้ | Recall | Precision | F1 | PR-AUC | แจ้งเตือนผิด | ต้นทุนรวม* |
|---|---|---|---|---|---|---|---|---|
| ไม่ใช้ระบบ | – | 0/51 | 0.000 | – | 0.000 | 0.034 | 0 | 510 |
| Baseline (ตั้งค่าตาม Week 12, เทรนใหม่) | 0.50 | 25/51 | 0.490 | 0.676 | 0.568 | 0.670 | 12 | 272 |
| MLP ตัวแรก (64-32, 11 features) | 0.18 | 45/51 | 0.882 | 0.625 | 0.732 | 0.850 | 27 | 87 |
| **โมเดลสุดท้าย (T027)** | **0.21** | **45/51** | **0.882** | **0.818** | **0.849** | **0.926** | **10** | **70** |

\* ต้นทุนรวม = 10 × พลาดเครื่องเสีย + 1 × แจ้งเตือนผิด สัดส่วน 10:1 เป็นสมมติฐานของกลุ่ม

**หมายเหตุเรื่อง Baseline:** ใช้การตั้งค่าเดียวกับที่นำเสนอใน Week 12 (MLP 32-16, Adam lr 0.001, batch 64, 100 epochs) แต่เทรนใหม่ด้วยโค้ดชุดปัจจุบัน ตัวเลขจึงต่างจากสไลด์ Week 12 (บน validation: F1 0.630 เทียบกับ 0.673, PR-AUC 0.678 เทียบกับ 0.707)

**ความนิ่งของผล** (เทรน 5 seeds เกณฑ์เดิม วัดบนชุดทดสอบ ค่าเฉลี่ย ± SD)

| โมเดล | PR-AUC | พลาด | แจ้งเตือนผิด | ต้นทุนรวม |
|---|---|---|---|---|
| Baseline | 0.684 ± 0.024 | 24.4 ± 1.5 | 10.4 ± 2.7 | 254.4 ± 14.3 |
| MLP ตัวแรก (11 features) | 0.808 ± 0.032 | 8.8 ± 2.4 | 30.0 ± 2.3 | 118.0 ± 23.8 |
| **โมเดลสุดท้าย (T027)** | **0.919 ± 0.008** | **6.4 ± 0.8** | **9.8 ± 1.2** | **73.8 ± 8.4** |

**เทียบกับโมเดลพื้นฐานและกฎ** (เกณฑ์ของโมเดลที่ใช้ 15 features เลือกจาก out-of-fold วิธีเดียวกัน)

| โมเดล | Threshold | PR-AUC | จับได้ | แจ้งเตือนผิด | ต้นทุนบนชุดทดสอบ | ต้นทุน CV** |
|---|---|---|---|---|---|---|
| Logistic Regression · 15 features | 0.09 | 0.903 | 45/51 | 58 | 118 | 557.2 |
| MLP ตัวแรก (64-32) · 11 features | 0.18 | 0.850 | 45/51 | 27 | 87 | 728.9 |
| Random Forest · 15 features, 300 ต้น | 0.24 | 0.925 | 44/51 | 2 | 72 | 443.1 |
| กฎ 3 ข้อ (ไม่ใช้โมเดล) · HDF, PWF, OSF ตามเอกสาร | – | 0.867 | 44/51 | 0 | 70 | 450.0 |
| **MLP (โมเดลสุดท้าย) · 15 features, 128-128** | **0.21** | **0.926** | **45/51** | **10** | **70** | **499.8** |

\** ค่าเฉลี่ยต่อรอบของ 5-Fold ซ้ำ 10 รอบ บน train + validation 8,500 เครื่อง (เสียจริง 288) ของ T027 มาจากรอบยืนยัน

**สรุปตามจริง:** บนชุดทดสอบ ต้นทุนของ MLP (70), กฎ 3 ข้อ (70) และ Random Forest (72) ใกล้เคียงกัน แต่ในการตรวจสอบไขว้ Random Forest และกฎมีต้นทุนต่ำกว่า MLP กลุ่มจึงไม่ได้สรุปว่า MLP ดีกว่า กฎแม่นมากเพราะ AI4I เป็นข้อมูลจำลองที่สร้างจากกฎชุดนี้เอง กลุ่มเลือก MLP เพราะโจทย์ CS461 กำหนดให้เทรนโมเดล Deep Learning เองเป็นแกนหลัก ถ้าใช้งานจริงกับข้อมูลตารางแบบนี้ Random Forest เป็นตัวเลือกที่ควรพิจารณา

### Error analysis (ชุดทดสอบ เกณฑ์ 0.21)

คำนวณจากโมเดลที่ใช้งานจริงด้วย `experiments/error_analysis.py` คอลัมน์ TWF–RNF ใช้เฉพาะตอนวิเคราะห์ ไม่ได้เป็น input ของโมเดล

| ชนิดความเสียหาย | TWF | HDF | PWF | OSF | RNF |
|---|---|---|---|---|---|
| จับได้ / ทั้งหมด | 2/8 | 18/18 | 13/13 | 15/15 | 0/0 |

ชุดทดสอบไม่มีเครื่องที่ label ว่าเสียจาก RNF และบางเครื่องเสียจากมากกว่า 1 สาเหตุ

**เครื่องที่โมเดลพลาด (เสียจริงแต่ไม่แจ้งเตือน) ทั้งหมด 6 เครื่อง**

| รหัสเครื่อง | เกรด | อากาศ (K) | กระบวนการ (K) | รอบหมุน (rpm) | แรงบิด (Nm) | สึก (นาที) | ความน่าจะเป็น | ชนิดความเสียหายจริง |
|---|---|---|---|---|---|---|---|---|
| L56354 | L | 297.8 | 308.9 | 1,871 | 25.6 | 200 | 0.095 | TWF |
| L55379 | L | 299.2 | 310.7 | 1,737 | 27.0 | 225 | 0.094 | TWF |
| M22286 | M | 300.0 | 311.4 | 1,692 | 29.0 | 216 | 0.078 | TWF |
| H32278 | H | 300.6 | 309.4 | 1,380 | 47.6 | 246 | 0.060 | TWF |
| L55870 | L | 297.1 | 308.5 | 1,323 | 44.4 | 207 | 0.022 | TWF |
| M16856 | M | 298.4 | 308.0 | 1,416 | 38.2 | 198 | 0.000 | TWF |

**แจ้งเตือนผิด 5 อันดับที่ความน่าจะเป็นสูงสุด** (จากทั้งหมด 10 ครั้ง)

| รหัสเครื่อง | เกรด | อากาศ (K) | กระบวนการ (K) | รอบหมุน (rpm) | แรงบิด (Nm) | สึก (นาที) | ความน่าจะเป็น | ตัวชี้วัดใกล้/เกินเกณฑ์ |
|---|---|---|---|---|---|---|---|---|
| L55787 | L | 297.5 | 308.4 | 1,433 | 50.0 | 218 | 0.701 | Strain ใกล้เกณฑ์, การสึก เกินเกณฑ์ |
| L54857 | L | 300.6 | 311.7 | 1,428 | 52.6 | 208 | 0.587 | Strain ใกล้เกณฑ์, การสึก เกินเกณฑ์ |
| L54250 | L | 300.7 | 310.7 | 1,333 | 61.0 | 177 | 0.565 | Power ใกล้เกณฑ์, Strain ใกล้เกณฑ์ |
| L47597 | L | 297.4 | 308.4 | 1,394 | 50.1 | 213 | 0.433 | Strain ใกล้เกณฑ์, การสึก เกินเกณฑ์ |
| L53166 | L | 300.6 | 310.7 | 1,440 | 52.5 | 200 | 0.378 | Strain ใกล้เกณฑ์, การสึก เกินเกณฑ์ |

**รูปแบบที่พบ**

1. **เครื่องที่พลาดเป็น TWF ทั้งหมด:** 6 เครื่อง (พลาด 6 จาก 8 เคสของ TWF) ทุกเครื่องสึกตั้งแต่ 198 นาทีขึ้นไป โมเดลให้ความน่าจะเป็นต่ำ (สูงสุด 0.095) สอดคล้องกับที่ TWF เกิดแบบสุ่มเมื่อสึก 200–240 นาที ส่วน HDF, PWF และ OSF จับได้ครบ
2. **แจ้งเตือนผิดกระจุกที่เครื่องสึกมาก:** 9 จาก 10 ครั้งเป็นเครื่องที่สึกตั้งแต่ 200 นาที และ 10 ครั้งมีตัวชี้วัดอย่างน้อย 1 ตัวใกล้หรือเกินเกณฑ์
3. **เทียบกับ MLP ตัวแรก:** จับได้เท่ากัน (45 เครื่อง) แต่แจ้งเตือนผิดลดจาก 27 เหลือ 10 ครั้ง

"ใกล้เกณฑ์" = ห่างจากเกณฑ์ของตัวชี้วัดไม่เกิน 10% ตารางและรูปแบบชุดเดียวกันนี้แสดงในแท็บ "เกี่ยวกับโมเดล" ของ Web App และในหัวข้อ 9.1 ของโน้ตบุ๊ก Colab

ผลละเอียดทั้งหมดอยู่ในแท็บ "เกี่ยวกับโมเดล" ของ Web App: การทดลองแต่ละปัจจัย, ชุดผสม, Learning curve, Confusion matrix, Recall แยกตามชนิดความเสียหาย และ Error analysis

## Model Tuning & Optimization

ปรับทีละปัจจัยจาก Baseline รวม 32 การตั้งค่า แล้วรวมเทคนิคที่ได้ผล ทุกการตั้งค่าเทรน 5 seeds และเลือกจาก **Validation PR-AUC เฉลี่ย** โดยไม่แตะชุดทดสอบ

### รอบที่ 1: ปรับทีละปัจจัย

| ปัจจัย | Validation PR-AUC (เฉลี่ย 5 seeds) | ค่าที่ใช้ใน MLP ตัวแรกและเหตุผล |
|---|---|---|
| **Optimizer** | SGD 0.379 · RMSprop 0.650 · Adam 0.682 · SGD+Momentum 0.698 | Adam: ใกล้เคียง SGD+Momentum และไม่ต้องจูน momentum เพิ่ม |
| **Learning rate** (Adam) | 0.0001: 0.379 · 0.0003: 0.516 · 0.001: 0.682 · 0.003: 0.725 · 0.01: 0.737 | 0.003: ค่า 0.01 ดีกว่าเล็กน้อยเมื่อปรับเดี่ยว แต่ชุดรวมที่ใช้ 0.01 ได้แค่ 0.667 |
| **LR schedule** (lr 0.003) | คงที่ 0.725 · StepLR 0.685 · Cosine 0.695 · Plateau 0.702 | ค่าคงที่: schedule ไม่ช่วย |
| **Batch size** | 16: 0.723 · 32: 0.688 · 64: 0.682 · 128: 0.640 · 256: 0.570 | 32: ดีกว่า Baseline และอยู่ในชุด (b) ที่ได้ผลรวมสูงสุด |
| **Regularization** | ไม่ใช้ 0.682 · Dropout 0.2 0.616 · L2 0.685 · Early Stopping 0.697 · BatchNorm 0.743 | Early Stopping: BatchNorm ดีเมื่อปรับเดี่ยว แต่ลดผลเมื่อรวมเทคนิค |
| **Hidden layers** | 32-16: 0.682 · 64-32: 0.727 · 128-64: 0.749 · 64-64-32: 0.696 | 64-32: ได้ผลรวมดีที่สุดด้วยพารามิเตอร์น้อยกว่า |
| **Feature engineering** | 8 features: 0.682 · 11 features: 0.773 | 11 features: ช่วยมากที่สุด |
| **Class weight** | ไม่ใช้ 0.682 · Balanced 0.600 | ไม่ใช้: แก้ที่เกณฑ์แจ้งเตือนแทน |

![เปรียบเทียบ optimizer: validation loss และ PR-AUC ต่อ epoch](figures/fig1_optimizer_curves.png)

### รอบที่ 2: รวมเทคนิค

เอาค่าที่ดีที่สุดของทุกปัจจัยมารวมกันตรงๆ แล้วผลแย่ลง เพราะแต่ละปัจจัยมีผลต่อกัน จึงต้องวัดผลของทั้งชุด

| การตั้งค่า (ทุกชุดใช้ 11 features) | PR-AUC |
|---|---|
| (a) ค่าที่ดีที่สุดของทุกปัจจัย: SGD+Momentum 0.01, batch 16, BatchNorm, 128-64 | 0.695 ± 0.016 |
| (a) เหมือนข้างบนแต่ใช้ Adam 0.01 | 0.667 ± 0.051 |
| **(b) MLP ตัวแรก: Adam 0.003, batch 32, Early Stopping, 64-32** | **0.799 ± 0.021** |
| (c) ชุด (b) เพิ่ม BatchNorm | 0.771 ± 0.014 |
| (d) ชุด (b) แต่ใช้ 128-64 | 0.791 ± 0.015 |

### ก่อนและหลังจูน

![Train loss และ validation loss ของ Baseline และโมเดลสุดท้าย](figures/fig6_train_val_loss.png)

### การค้นหาต่อบน 11 features

หลังได้ MLP ตัวแรก (64-32) กลุ่มค้นหาต่อด้วย Random Search เพื่อดูว่ามีการตั้งค่าที่ดีกว่าชัดเจนหรือไม่ **ทุกขั้นใช้เฉพาะข้อมูล train และ validation**

1. **Random Search 60 การตั้งค่า × 5 seeds** (`random_search.py`): ตัวที่ดีที่สุดได้ Validation PR-AUC 0.815 ± 0.007 เทียบกับ 0.799 ± 0.021 ของ MLP ตัวแรก แต่เมื่อตรวจซ้ำด้วย 5-Fold 10 รอบ ผลต่างยังไม่มีนัยสำคัญทางสถิติ (0.815 เทียบกับ 0.794, corrected t = 1.19)
2. **Random Search 200 การตั้งค่า** (`wider_search.py`): คัดด้วย 5-Fold 1 รอบ แล้ววัดตัวที่ดีที่สุดซ้ำด้วย seed และการแบ่ง fold ชุดใหม่อีก 10 รอบ เกณฑ์แจ้งเตือนของแต่ละ fold เลือกจากอีก 4 fold

ผลเฉลี่ยต่อรอบบน 8,500 เครื่อง (เสียจริง 288 เครื่อง)

| การตั้งค่า | จำนวนโมเดล | PR-AUC | พลาด | แจ้งเตือนผิด | ต้นทุน |
|---|---|---|---|---|---|
| **MLP ตัวแรก (64-32)** | 1 ตัว | 0.804 | 51.0 | 219.1 | 728.9 |
| MLP ตัวแรก (64-32) | 5 ตัวเฉลี่ยกัน | 0.834 | **49.3** | 167.2 | 660.2 |
| W057 (128-128, Adam 0.0056, Dropout 0.05, L2 0.0001, Cosine) | 1 ตัว | 0.832 | 51.4 | 158.4 | 672.4 |
| W057 | 5 ตัวเฉลี่ยกัน | **0.851** | 51.7 | **123.7** | **640.7** |

กลุ่มกำหนดไว้ก่อนว่าจะเปลี่ยนโมเดลเมื่อ**พลาดน้อยลงและต้นทุนลดลงชัดเจน**เท่านั้น แบบที่ผ่านทั้งสองข้อคือ MLP 64-32 จำนวน 5 ตัวเฉลี่ยกัน จึงนำไปวัดบนชุดทดสอบ

| ชุดทดสอบ 1,500 เครื่อง | Threshold (จาก validation) | จับได้ | Precision | PR-AUC | แจ้งเตือนผิด | ต้นทุน |
|---|---|---|---|---|---|---|
| **MLP 1 ตัว** | 0.18 | 45/51 | **0.625** | **0.850** | **27** | **87** |
| MLP 5 ตัวเฉลี่ยกัน | 0.10 | **46/51** | 0.465 | 0.844 | 53 | 103 |

บนชุดทดสอบ 5 ตัวเฉลี่ยกันจับเพิ่มได้ 1 เครื่อง แต่แจ้งเตือนผิดเกือบเท่าตัว กลุ่มจึงใช้ MLP ตัวเดียวต่อ แล้วหันไปเพิ่ม feature แทน **การตัดสินใจนี้ทำหลังเห็นผลชุดทดสอบของทั้งสองแบบ** และชุดทดสอบมีเครื่องเสียเพียง 51 เครื่อง จึงยังสรุปไม่ได้ว่าแบบไหนดีกว่าในระยะยาว

![ผล Random Search 60 การตั้งค่าเทียบกับ MLP ตัวแรก](figures/fig12_random_search.png)

### เพิ่ม feature ตามกลไกการเสีย แล้วจูนใหม่

**1. เช็กกฎในเอกสารของชุดข้อมูลก่อน** (train + validation 8,500 เครื่อง)

| ชนิด | กฎ | ติดป้าย | กฎจับได้ตรง |
|---|---|---|---|
| HDF | อุณหภูมิต่างกันไม่ถึง 8.6 K และรอบหมุนต่ำกว่า 1,380 rpm | 97 | 97 |
| PWF | กำลังต่ำกว่า 3,500 W หรือสูงกว่า 9,000 W | 82 | 82 |
| OSF | การสึก × แรงบิด เกิน 11,000 (L) / 12,000 (M) / 13,000 (H) | 83 | 83 |
| TWF | สุ่มเวลาเสียในช่วงสึก 200–240 นาที | 38 จาก 662 เครื่องที่สึกตั้งแต่ 200 นาที | ไม่มีกฎตายตัว |
| RNF | สุ่ม 0.1% ไม่ขึ้นกับเซนเซอร์ | 17 (label ว่าเสีย 1) | ไม่มีกฎ |

**2. เพิ่ม 4 features** ที่คำนวณจากเซนเซอร์และขีดจำกัดในเอกสาร: `strain_ratio` (Strain ÷ เพดานของเกรด), `power_out`, `heat_risk` และ `wear_200` แล้ว **3. สุ่มจูนใหม่ 120 การตั้งค่า** วัดด้วย 5-Fold ซ้ำ 10 รอบ ค่าเฉลี่ยของโมเดลเดี่ยว 5 seeds

| ขั้น | PR-AUC | พลาด | แจ้งเตือนผิด | ต้นทุน |
|---|---|---|---|---|
| MLP 64-32, 11 features | 0.804 | 51.0 | 219.1 | 728.9 |
| + strain_ratio | 0.809 | 52.1 | 203.2 | 723.8 |
| + ครบ 4 features (15 features) | 0.900 | 46.2 | 60.5 | 522.9 |
| **จูนใหม่: 128-128 (T027)** | 0.906 | 45.4 | 43.8 | 497.8 |

![ต้นทุนจากการตรวจสอบไขว้ของแต่ละขั้น](figures/fig13_rule_features.png)

**4. ยืนยัน T027 ด้วยการแบ่งข้อมูลและ seed ชุดใหม่** (5-Fold 10 รอบ รอบละ 2 seeds) โดยทั้งสองโมเดลเลือกเกณฑ์จาก out-of-fold ของรอบนั้นด้วยวิธีเดียวกัน และตั้งกติกาไว้ก่อนว่าต้องพลาดไม่มากกว่าเดิมและต้นทุนต่ำกว่าอย่างน้อย 8 ใน 10 รอบ: ต้นทุนลดจาก 532.5 เหลือ 499.8, พลาด 47.9 → 45.6 และชนะ **9 ใน 10 รอบ**

**5. ล็อกเกณฑ์ 0.21 แล้ววัดชุดทดสอบครั้งเดียว** เกณฑ์มาจาก out-of-fold รวมของรอบยืนยัน ถ้าโรงงานมีสัดส่วนต้นทุนต่างไป เกณฑ์ที่เหมาะจะเปลี่ยนตามนี้ (ค่าเฉลี่ยต่อรอบบน 8,500 เครื่อง)

| พลาด : แจ้งผิด | เกณฑ์ | พลาด | แจ้งเตือนผิด | Recall | Precision |
|---|---|---|---|---|---|
| 5:1 | 0.27 | 46.7 | 23.6 | 0.838 | 0.911 |
| 10:1 | 0.21 | 45.3 | 33.4 | 0.843 | 0.879 |
| 20:1 | 0.03 | 12.9 | 531.0 | 0.955 | 0.341 |
| 50:1 | ≤ 0.02 | 10.1 | 597.1 | 0.965 | 0.318 |

ช่วงเกณฑ์ที่ค้นคือ 0.02–0.98 ที่ 50:1 ได้ค่าต่ำสุดของช่วงพอดี เกณฑ์ที่เหมาะจริงอาจต่ำกว่านั้น

![ต้นทุนรวม, Recall, Precision และ F1 ตามเกณฑ์แจ้งเตือน](figures/fig7_threshold.png)

**สิ่งที่ต้องรู้เมื่ออ่านผลนี้**

- AI4I เป็นข้อมูลจำลองที่สร้างจากกฎ HDF, PWF และ OSF ข้างต้น คะแนนที่เพิ่มจึงมาจากความรู้เรื่องกลไกการเสียที่ใส่เข้าไป ไม่ใช่เพราะโมเดลเรียนจากเซนเซอร์ได้เก่งขึ้นเอง feature เหล่านี้คำนวณได้ก่อนเครื่องเสีย จึงไม่ใช่ data leakage
- ชุดทดสอบเคยใช้วัด MLP ตัวแรก, แบบ 5 ตัวเฉลี่ยกัน และ MLP 64-32 ที่ใช้ 15 features มาก่อน (ผลของตัวหลังคือ 46/51, แจ้งผิด 22, ต้นทุน 72) แต่ไม่ได้ใช้เลือก feature, การตั้งค่า หรือเกณฑ์ของ T027

## โมเดลดูค่าไหน (SHAP)

คำนวณ Shapley value ของ log-odds แบบ exact กับเครื่องทดสอบ 1,500 เครื่อง ค่าเฉลี่ย |SHAP| สูงสุดคือ `power_out` (0.62), `heat_risk` (0.59), `strain_ratio` (0.52) และค่าที่สำคัญเปลี่ยนไปตามชนิดความเสียหาย ใน Web App กดดูได้ทีละเครื่อง SHAP บอกว่าโมเดลใช้ค่าไหนตัดสิน ไม่ได้พิสูจน์ว่าค่านั้นทำให้เครื่องเสีย

![ค่า SHAP เฉลี่ยของทุกเครื่องและแยกตามชนิดความเสียหาย](figures/fig11_shap.png)

## ROC และการย่อโมเดล

- **ROC AUC** บนชุดทดสอบ: Baseline 0.970, โมเดลสุดท้าย 0.983 ([กราฟ](figures/fig10_roc_curve.png)) กลุ่มใช้ PR-AUC เป็นหลักเพราะข้อมูลมีเครื่องเสียเพียง 3.39%
- **ONNX float32** แจ้งเตือนเหมือน PyTorch ทุกเครื่อง ใช้เวลา 42 ไมโครวินาทีต่อเครื่อง เทียบกับ 68 ไมโครวินาทีของ PyTorch
- **ONNX int8** ไฟล์ 23.5 KB เทียบกับ 74.0 KB ของ float32 จับได้ 45/51 แจ้งผิด 10 ต้นทุน 70 (PyTorch 70) Web App ใช้ `model.pt`

## โครงสร้างไฟล์

```
machineguard_pongsapak/
├── data/ai4i2020.csv              ข้อมูล AI4I 2020 จาก UCI
├── src/
│   ├── data.py                    เตรียมข้อมูล, feature engineering, แบ่ง 70/15/15
│   ├── model.py                   โมเดล MLP (PyTorch)
│   ├── rules.py                   ขีดจำกัดของเครื่องตามเอกสารชุดข้อมูล ใช้สร้าง 4 features และอธิบายผล
│   ├── shapley.py                 Shapley value แบบ exact ใช้ทั้งในเว็บและการวิเคราะห์
│   └── train.py                   training loop, optimizer, scheduler, early stopping, metrics, set_seed
├── experiments/
│   ├── run_experiments.py         tuning รอบ 1 (เปลี่ยนทีละปัจจัย) และรอบ 2 (ชุดผสม) × 5 seeds บน validation
│   ├── export_summary.py          สรุปผล tuning → models/summary.json
│   ├── extra_analysis.py          ชุดผสม, learning curve, confusion matrix, recall แยกชนิด, LR/RF/กฎ → models/analysis.json
│   ├── error_analysis.py          เครื่องที่พลาดและแจ้งเตือนผิดบนชุดทดสอบ → models/analysis.json (errors)
│   ├── random_search.py           Random Search 60 การตั้งค่า × 5 seeds → results/random_search.json
│   ├── repeated_cv.py             ตรวจซ้ำตัวที่ดีที่สุดด้วย 5-Fold 10 รอบ → results/repeated_cv.json
│   ├── wider_search.py            Random Search 200 การตั้งค่าและ 5 ตัวเฉลี่ยกัน → results/wider_search.json
│   ├── export_runs.py             บันทึกการเทรนทุกครั้งเป็นตาราง → results/experiment_*.csv
│   ├── ensemble_check.py          วัด 5 ตัวเฉลี่ยกันบนชุดทดสอบ → results/ensemble.json
│   ├── feature_search.py          ลองเข้ารหัส feature และเฉลี่ยน้ำหนัก 24 แบบ → results/feature_search.json
│   ├── rule_features.py           เช็กกฎการเสีย และวัด 4 features ใหม่ด้วย CV → results/rule_features.json
│   ├── rule_tuning.py             Random Search 120 การตั้งค่าบน 15 features → results/rule_tuning.json
│   ├── rule_confirm.py            ยืนยัน T027 ด้วยการแบ่งข้อมูลและ seed ใหม่ → results/rule_confirm.json
│   ├── threshold_oof.py           เกณฑ์ตามสัดส่วนต้นทุนจาก out-of-fold → results/threshold_oof.json
│   ├── rule_model_test.py         T027, MLP ตัวก่อน, RF และกฎบนชุดทดสอบ → results/rule_model_test.json
│   ├── roc_analysis.py            ROC, specificity, NPV → results/roc.json
│   ├── explain_model.py           SHAP ของชุดทดสอบ → results/shap.json
│   ├── export_onnx.py             ONNX float32 และ int8 → models/*.onnx, results/onnx.json
│   ├── make_figures.py            สร้างกราฟทั้งหมด → figures/
│   └── report_figure.py           รูปที่ 1–2 ของรายงาน Word (ต้องมีฟอนต์ TH Sarabun New)
├── train_final.py                 เทรน Baseline, MLP ตัวแรก และโมเดลสุดท้าย, วัดผล test 5 seeds, 5-Fold CV
├── models/                        model.pt, scaler.joblib, model_meta.json, summary.json, analysis.json, model.onnx และ mlp11/ (MLP ตัวแรก)
├── results/                       ผลดิบทุกการทดลอง (JSON และ CSV)
├── extension_lstm/                ส่วนเสริม: ทำนายอายุที่เหลือของเครื่องยนต์ด้วย MLP และ LSTM (NASA C-MAPSS)
├── docs/                          รายงาน สไลด์ และแบบฟอร์มเสนอหัวข้อ (PDF, Word, PowerPoint)
├── figures/                       กราฟ PNG และภาพหน้าเว็บ
├── app/
│   ├── app.py                     Flask routes
│   ├── predictor.py               โหลดโมเดลและทำนาย
│   ├── explain.py                 SHAP ของเครื่องที่เลือก
│   ├── indicators.py              ตัวชี้วัดที่บอกต้นเหตุ
│   ├── validation.py              ตรวจค่าที่กรอกและไฟล์ CSV
│   ├── templates/index.html       โครงหน้าเว็บ
│   └── static/                    style.css และ js/ แยกไฟล์ตามหน้า
├── tests/                         ชุดทดสอบอัตโนมัติของโมเดลและเว็บ
├── notebooks/                     โน้ตบุ๊ก Colab ที่รวมทุกขั้นตอน (Run all ได้)
├── start_web.bat                  ดับเบิลคลิกเพื่อเปิดเว็บบน Windows
├── deploy_space.py                เตรียมไฟล์สำหรับ Hugging Face Space (ไม่บังคับ)
├── requirements.txt               เวอร์ชัน library ที่ใช้จริง
└── requirements-analysis.txt      library เพิ่มสำหรับ ONNX (เว็บไม่ต้องใช้)
```

## วิธีติดตั้ง

ใช้ Python 3.11 (ทดสอบกับ 3.11.9)

```bash
git clone https://github.com/pongsapak2547/machineguard_pongsapak.git
cd machineguard_pongsapak
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

บน Windows ถ้าติดตั้ง PyTorch แล้วเจอ error `The filename or extension is too long` ให้สร้าง venv ไว้ใน path ที่สั้นกว่า เช่น `C:\venvs\xenu`

## วิธีเทรนใหม่

รันจากโฟลเดอร์โปรเจกต์ตามลำดับนี้

```bash
python -m experiments.run_experiments --phase 1    # tuning ทีละปัจจัย 32 config × 5 seeds
python -m experiments.run_experiments --phase 2    # ชุดผสม 9 config × 5 seeds
python -m experiments.rule_features                # เช็กกฎและวัด 4 features ใหม่
python -m experiments.rule_tuning                  # จูนใหม่บน 15 features (ราว 1–2 ชั่วโมงบน CPU 20 process)
python -m experiments.rule_confirm                 # ยืนยัน T027
python -m experiments.threshold_oof                # เกณฑ์แจ้งเตือน
python train_final.py                              # โมเดลสุดท้าย + ผล test + บันทึก models/
python -m experiments.rule_model_test              # เทียบกับ RF และกฎบนชุดทดสอบ
python -m experiments.extra_analysis               # models/analysis.json
python -m experiments.error_analysis               # เพิ่มส่วน errors ใน models/analysis.json
python -m experiments.roc_analysis                 # results/roc.json
python -m experiments.explain_model                # results/shap.json
```

ไฟล์ผลของทุกขั้นอยู่ใน `results/` แล้ว ถ้าต้องการแค่สร้างโมเดลสุดท้ายซ้ำ รัน `python train_final.py` อย่างเดียวได้ (ราว 15–25 นาที)

การค้นหาบน 11 features และ ONNX (`wider_search` ใช้เวลาเกือบ 2 ชั่วโมงบน CPU 14 process และหยุดแล้วรันต่อได้)

```bash
pip install -r requirements-analysis.txt
python -m experiments.random_search
python -m experiments.repeated_cv
python -m experiments.wider_search
python -m experiments.export_runs                  # results/experiment_*.csv
python -m experiments.ensemble_check               # results/ensemble.json
python -m experiments.feature_search               # results/feature_search.json
python -m experiments.export_onnx                  # models/*.onnx
```

สร้างไฟล์สรุปและกราฟเป็นขั้นสุดท้าย เพราะอ่านผลจากทุกขั้นด้านบน

```bash
python -m experiments.export_summary               # models/summary.json
python -m experiments.make_figures                 # figures/*.png
```

**หรือใช้ Google Colab:** เปิด [`notebooks/Xenu_Predictive_Maintenance_MLP.ipynb`](notebooks/Xenu_Predictive_Maintenance_MLP.ipynb) แล้วกด Runtime → Run all ได้เลย ใช้เวลาประมาณ 1–2 ชั่วโมง (ส่วนที่นานที่สุดคือรอบยืนยัน T027 ซึ่งเทรน 200 ครั้ง)

### การทำซ้ำผล (Reproducibility)

- ทุกการเทรน fix seed ครบ: `random.seed`, `np.random.seed`, `torch.manual_seed` และ `torch.Generator` ที่ใช้สุ่มลำดับ batch (`src/train.py`)
- การแบ่งข้อมูล, K-Fold, Logistic Regression และ Random Forest ใช้ `random_state=42`
- ใช้ 5 seeds: 42, 7, 123, 2024, 31337
- รันซ้ำบนเครื่องเดียวกันด้วยเวอร์ชัน library เดียวกันจะได้ผลตรงกัน
- จำนวน CPU thread มีผลกับผลลัพธ์ในระดับทศนิยม: การค้นหาและ CV ใช้ 1 thread ต่อ process ส่วน `train_final.py`, `rule_model_test.py`, `extra_analysis.py`, `roc_analysis.py` และ `ensemble_check.py` ใช้ 4 thread
- ถ้ารันบนเครื่องอื่น, PyTorch เวอร์ชันอื่น หรือบน Colab ตัวเลขอาจต่างเล็กน้อย

## วิธีรัน Web App

```bash
python -m app.app
```

เปิด http://127.0.0.1:5000 หรือบน Windows ดับเบิลคลิก `start_web.bat` แล้วเบราว์เซอร์จะเปิดให้เอง

| ตรวจเครื่องเดียว | ตรวจทั้งไลน์การผลิต |
|---|---|
| ![หน้าตรวจเครื่องเดียว](figures/web_single.png) | ![หน้าตรวจทั้งไลน์การผลิต](figures/web_batch.png) |

เว็บมี 4 หน้า:

- **หน้าแรก**
  - สรุปผลบนชุดทดสอบ และปุ่มเริ่มตรวจเครื่อง
  - การ์ดความเสียหาย 4 แบบ กดแล้วเปิดหน้าตรวจพร้อมเครื่องตัวอย่างจากชุดทดสอบ
- **ตรวจเครื่องเดียว**
  - ปรับค่าเซนเซอร์แล้วดูความน่าจะเป็นที่เครื่องจะเสียได้ทันที
  - ระดับความเร่งด่วน P1 / P2 / P3 และตัวชี้วัดที่บอกต้นเหตุ
  - กราฟ SHAP ว่าโมเดลใช้ค่าไหนตัดสินเครื่องนี้
  - กราฟ What-if ที่เลือกตัวแปรตามต้นเหตุให้อัตโนมัติ
  - ถ้าค่าเซนเซอร์อยู่นอกช่วงข้อมูลเทรน จะมีป้ายเตือนใต้ช่องนั้น
- **ตรวจทั้งไลน์การผลิต**
  - ทำนายชุดทดสอบ 1,500 เครื่อง หรืออัปโหลด CSV ของตัวเอง
  - แบ่งเครื่องเป็น P1 ตรวจทันที (ความน่าจะเป็นถึงเกณฑ์), P2 วางแผนเปลี่ยนเครื่องมือ (สึกตั้งแต่ 200 นาที) และ P3 เดินเครื่องต่อ พร้อมเหตุผลของแต่ละเครื่อง
  - P2 เป็นกฎเสริมนอกโมเดล ไม่นับในผลของโมเดลและต้นทุน
  - ปรับเกณฑ์แจ้งเตือนได้ และดูกราฟต้นทุน แผนที่ความเสี่ยง และตารางเรียงตามความเร่งด่วน
- **เกี่ยวกับโมเดล**
  - การเตรียมข้อมูล, สถาปัตยกรรม และผลการจูน
  - ชุดผสม, การเพิ่ม feature ตามกลไกการเสีย, การทดลอง 5 ตัวเฉลี่ยกัน, Learning curve, Confusion matrix, Recall แยกชนิด, การเทียบกับ LR/RF/กฎ และ Error analysis

ปุ่มพระจันทร์มุมขวาบนใช้สลับโหมดมืด

ตัวเลขทุกตัวบนเว็บอ่านจากไฟล์ใน `models/` ที่สคริปต์สร้างขึ้น ไม่มีตัวเลขที่พิมพ์ใส่เอง ถ้าต้องการใช้โมเดลที่เทรนบน Colab ให้คัดลอกไฟล์ใน `models/` จาก `xenu_outputs.zip` มาทับ หรือตั้งค่า environment variable `XENU_MODEL_DIR`

| API | ใช้ทำอะไร |
|---|---|
| `GET /api/info` | ข้อมูลโมเดล, เกณฑ์, ช่วงข้อมูล, ผลวิเคราะห์ |
| `POST /api/predict` | JSON `{type, air_temp, process_temp, rpm, torque, tool_wear}` → ความน่าจะเป็น, สถานะ, ตัวชี้วัด |
| `POST /api/explain` | JSON เหมือน predict → ค่า SHAP ของแต่ละตัวแปร |
| `POST /api/whatif` | เหมือน predict และเพิ่ม `variable` → เส้นความน่าจะเป็นเมื่อเปลี่ยนตัวแปรนั้น |
| `GET /api/sample` | ทำนายชุดทดสอบ 1,500 เครื่อง |
| `POST /api/batch` | อัปโหลด CSV (คอลัมน์เดียวกับ AI4I) → ทำนายทุกแถว |

ถ้าต้องการลิงก์สาธารณะ (ไม่บังคับ): รัน `python deploy_space.py` จะได้ `xenu-hf-space.zip` สำหรับอัปโหลดขึ้น Hugging Face Space แบบ Docker

## ชุดทดสอบอัตโนมัติ

```bash
python -m unittest
```

ตรวจว่าโมเดลที่บันทึกไว้ให้ผลบนชุดทดสอบตรงกับตัวเลขในรายงาน (จับได้ 45 จาก 51, แจ้งผิด 10, ต้นทุน 70), ไม่มีคอลัมน์ที่ทำให้เกิด data leakage และเว็บตอบข้อความที่เข้าใจได้เมื่อไฟล์หรือค่าที่กรอกผิดรูปแบบ

## การเตรียมข้อมูล

1. ลบ `UDI`, `Product ID` เพราะเป็นรหัสแถว
2. ลบ `TWF, HDF, PWF, OSF, RNF` ออกจาก input เพราะเป็นสาเหตุการเสียที่รู้หลังเครื่องเสียแล้ว (data leakage) คอลัมน์เหล่านี้ใช้เฉพาะตอนประเมินผลแยกชนิดความเสียหาย
3. One-hot encode `Type` (L/M/H)
4. แบ่ง train/validation/test 70/15/15 แบบ stratified (เครื่องเสีย 237/51/51)
5. StandardScaler fit กับ train เท่านั้น
6. Feature engineering: `Temp diff = Process − Air temp`, `Power = Torque × rpm × 2π/60`, `Strain = Tool wear × Torque`
7. Feature ตามกลไกการเสีย: `strain_ratio = Strain ÷ เพดานของเกรด`, `power_out = Power นอกช่วง 3,500–9,000 W`, `heat_risk = Temp diff < 8.6 K และ rpm < 1,380`, `wear_200 = Tool wear ≥ 200 นาที`

การเลือก feature, การตั้งค่า และ threshold ของโมเดลสุดท้ายใช้ข้อมูล train และ validation เท่านั้น แล้วจึงวัดบนชุดทดสอบ ชุดทดสอบเคยใช้วัดโมเดลรุ่นก่อนหน้ามาแล้ว และผลของทุกตัวที่เคยวัดเขียนไว้ในหัวข้อการจูน

## ข้อจำกัด

- Tool wear failure (TWF) จับได้เพียง 2/8 เคสในชุดทดสอบ เพราะในชุดข้อมูลการหักของเครื่องมือเกิดแบบสุ่มในช่วง 200–240 นาที
- Feature 4 ตัวสร้างจากกฎที่ใช้สร้างข้อมูลจำลองชุดนี้ ในโรงงานจริงขีดจำกัดของเครื่องอาจไม่ครบหรือไม่แม่นเท่านี้ ผลจึงอาจลดลง
- ต้นทุน 10:1 เป็นสมมติฐาน ถ้าโรงงานจริงมีสัดส่วนต่างไปควรเลือก threshold ใหม่ ซึ่งปรับได้ใน Web App
- AI4I 2020 เป็นข้อมูลสังเคราะห์ ก่อนใช้งานจริงต้องเทรนและทดสอบกับข้อมูลเซนเซอร์ของโรงงานนั้น
- ผลทำนายของค่าที่อยู่นอกช่วงข้อมูลเทรนอาจไม่น่าเชื่อถือ

## แหล่งข้อมูล

**AI4I 2020 Predictive Maintenance Dataset**, UCI Machine Learning Repository, license **CC BY 4.0**
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, 2020.

# 泰坦尼克号乘客生存预测（Titanic - Machine Learning from Disaster）

**Kaggle Titanic Survival Prediction** 独立工程解决方案。通过乘客船票关联社会关系网、称谓阶层解析、单人折算票价与分组交叉验证构建高泛化性的生存预测框架，以 **Classification Accuracy** 为评价指标。

---

## 核心实验与榜单表现

- **公开榜核心 ML 模型成绩**：**Accuracy = 0.83014**（提交编号 `58031489`）。
- **无标签泄漏严格本地验证基准**：按共同票号（`Ticket`）群组隔离划分交叉验证 OOF 准确率 **0.83389**（实测泛化稳健，规避随机 K 折同家庭跨折泄漏导致的虚高失真）。

---

## 原创技术方案

1. **纯特征协作票组与社会称谓解析（`src/train_baseline.py`）**：
   - 从姓名字符串解析社会称谓 (`Title`) 与稀有贵族头衔归一化，提取同票群体规模 (`TicketGroupSize`) 及折算人均实际票价 (`FarePerPerson`)；
   - 解析船票前缀售票处代码 (`TicketPrefix`) 与舱位甲板首字母 (`Deck`)，量化儿童与独自出行者的舱位救生优先级差异。
2. **票号严格分组交叉验证（Group-Disjoint CV）与异构树-线性协同**：
   - 强制同票号团体乘客整体进入训练集或验证集（`StratifiedGroupKFold`），杜绝亲属标签信息跨折泄漏；
   - 对接线性逻辑回归（捕捉全局加权偏置）、随机森林与极端随机树（捕捉性别-舱等-年龄分段交互阈值），输出平滑概率集成结果。

---

## 仓库结构

```text
titanic-survival/
├── src/
│   └── train_baseline.py  # 称谓/票组特征工程与群组隔离多模型验证管线
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt
python src/train_baseline.py --data-dir data --output outputs/submission.csv
```

\# SEDS — E0 vs E1 Experimental Comparison Report



\## 1. Experiment Overview



Project: Smart Esophageal Diagnosis System (SEDS)



Model Architecture: EfficientNet-B0



Task: Seven-class esophageal endoscopic image classification.



Experiments:

\- E0: Baseline EfficientNet-B0

\- E1: EfficientNet-B0 with controlled data augmentation



Objective:

To investigate whether additional training-time image augmentation

improves the classification performance of the SEDS model.



\## 2. Dataset



Integrated dataset: HyperKvasir and GastroVision.



Total images: 1,099



| Split | Images |

|---|---:|

| Training | 767 |

| Validation | 164 |

| Development-test | 168 |

| Total | 1,099 |



Seven classification categories:



1\. barretts

2\. barretts\_short\_segment

3\. barretts\_ungraded

4\. esophagitis\_a

5\. esophagitis\_b\_d

6\. esophagitis\_ungraded

7\. normal\_esophagus



\## 3. Experimental Configuration



| Parameter | E0 | E1 |

|---|---|---|

| Architecture | EfficientNet-B0 | EfficientNet-B0 |

| Pretrained weights | ImageNet | ImageNet |

| Input size | 224 × 224 | 224 × 224 |

| Batch size | 16 | 16 |

| Maximum epochs | 30 | 30 |

| Learning rate | 0.0001 | 0.0001 |

| Weight decay | 0.0001 | 0.0001 |

| Optimizer | AdamW | AdamW |

| Loss | Class-weighted Cross Entropy | Class-weighted Cross Entropy |

| Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |

| Early stopping | 7 epochs | 7 epochs |



\### E0 — Baseline



Training augmentation:

\- Horizontal flipping.

\- Small rotations (±10 degrees).



\### E1 — Controlled Augmentation



Retained the E0 augmentation pipeline and added:

\- Brightness variation (0.10).

\- Contrast variation (0.10).



Validation and development-test transformations remained unchanged.



\## 4. Validation Performance



The best checkpoints were selected using validation macro-F1.



| Metric | E0 | E1 |

|---|---:|---:|

| Best validation accuracy | 70.73% | 73.17% |

| Best validation macro-F1 | 0.5825 | 0.6067 |

| Best checkpoint epoch | 5 | 15 |



E1 achieved a 0.0242 absolute improvement in validation macro-F1.



\## 5. Development-Test Performance



| Metric | E0 | E1 |

|---|---:|---:|

| Accuracy | 64.29% | 76.79% |

| Macro Precision | 0.5361 | 0.6585 |

| Macro Recall | 0.5518 | 0.6653 |

| Macro F1 | 0.5366 | 0.6564 |

| Weighted F1 | 0.6441 | 0.7622 |



E1 showed:

\- 12.50 percentage-point higher accuracy.

\- 0.1198 higher macro-F1.

\- 0.1181 higher weighted F1.



These are observed differences from the current development-test evaluation.



\## 6. Class-Wise Performance



| Class | E0 F1 | E1 F1 |

|---|---:|---:|

| barretts | 0.25 | 0.50 |

| barretts\_short\_segment | 0.13 | 0.17 |

| barretts\_ungraded | 0.63 | 0.71 |

| esophagitis\_a | 0.70 | 0.83 |

| esophagitis\_b\_d | 0.70 | 0.82 |

| esophagitis\_ungraded | 0.56 | 0.76 |

| normal\_esophagus | 0.78 | 0.80 |



Six of the seven classes showed improved F1 scores.



The barretts\_short\_segment category remained the weakest-performing

class, with an F1 score of 0.1667 in E1.



Its development-test support was only eight images, so the estimate

is highly sensitive to individual predictions.



\## 7. Error Analysis



E1 continued to show difficulty distinguishing

barretts\_short\_segment from other categories.



Its development-test results were:



\- Precision: 0.25

\- Recall: 0.125

\- F1-score: 0.1667

\- Correct predictions: 1 out of 8



This indicates that minority-class performance remains an important

area for further investigation.



The observed results do not establish the clinical cause of these

classification errors.



\## 8. Overfitting Observations



E1 achieved its best validation macro-F1 at epoch 15.



Training macro-F1 continued increasing and reached approximately

0.9696 by epoch 22, while validation macro-F1 did not improve

consistently.



This indicates a substantial training-validation performance gap

and suggests that overfitting remains a concern.



\## 9. Research Interpretation



The E1 experiment produced higher validation and development-test

metrics than E0.



The additional brightness and contrast augmentation is a promising

experimental direction.



However, the results come from a single training run for each

experiment. They do not establish that augmentation alone caused

the observed improvement.



Further experiments and independent evaluation are required.



\## 10. Limitations



1\. The dataset contains relatively few samples for some Barrett's

&#x20;  categories.

2\. The development-test split has been used during earlier model

&#x20;  development and is not an untouched independent test set.

3\. Patient-level independence has not been established.

4\. Only one training run was performed for each experiment.

5\. The model has not undergone clinical validation.

6\. Classification performance does not establish diagnostic

&#x20;  reliability or clinical utility.



\## 11. Conclusion



The E1 controlled augmentation experiment achieved higher observed

performance than the E0 baseline.



Development-test macro-F1 increased from 0.5366 to 0.6564,

while accuracy increased from 64.29% to 76.79%.



The results support further investigation of augmentation strategies.



Nevertheless, Barrett's short-segment classification remains a

major challenge.



The next experiment, E2, will investigate the effect of a

class-imbalance sampling strategy while retaining the E1

augmentation pipeline.



All findings remain experimental and do not establish clinical

validity.



\## 12. Experiment Artifacts



E0:

\- evaluation\_summary.json

\- class\_metrics.csv

\- confusion\_matrix.csv

\- confusion\_matrix.png

\- test\_predictions.csv

\- seds\_efficientnet\_b0\_7class\_history.csv



E1:

\- evaluation\_summary\_e1.json

\- class\_metrics\_e1.csv

\- confusion\_matrix\_e1.csv

\- confusion\_matrix\_e1.png

\- test\_predictions\_e1.csv

\- seds\_e1\_training\_history.csv


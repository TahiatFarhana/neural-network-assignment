# Problem Set 01: Pneumonia Classification from Chest X-rays

## Objective
Classify paediatric chest X-rays as **Normal** or **Pneumonia** with a convolutional neural network.

## Dataset
JPEG images in `train`, `test` and `val` folders, each with `NORMAL` and `PNEUMONIA` subfolders. The notebook downloads it from the link given in the assignment; it is not stored in this repository.

## Approach and methodology
1. **Exploration:** count images per split and class, and view samples.
2. **Validation split:** `train` and `val` are pooled and about 15% is held out, grouped by patient ID (taken from file names) to limit leakage. `test` is kept separate.
3. **Preprocessing:** resize with padding to 180×180 and scale pixel values.
4. **Augmentation:** small rotation, zoom, shift and contrast changes. No flips, to preserve anatomy.
5. **Class imbalance:** class weights in the loss.
6. **Model A (custom CNN):** four blocks of convolution, batch normalisation, ReLU and max pooling (32 to 256 filters), then global average pooling, dropout and dense layers.
7. **Model B (comparison):** frozen ImageNet MobileNetV2 with a new classification head.
8. **Training:** Adam, binary cross-entropy, early stopping on validation AUC, learning rate reduction on plateau.
9. **Evaluation:** threshold chosen on validation data, then accuracy, sensitivity, specificity, AUC and confusion matrix on test. Grad-CAM shows which regions drive Model A.

## Findings

### Data
Pneumonia images outnumber normal ones, about three to one in the training and validation sets, so class weights were used. The test set is less imbalanced (390 pneumonia, 234 normal).

### Results on the test set
| Model | Validation AUC | Threshold | Test accuracy | Sensitivity | Specificity | Test AUC |
|---|---|---|---|---|---|---|
| Custom CNN | 0.9936 | 0.90 | 82.7% | 97.9% | 57.3% | 0.921 |
| MobileNetV2 | 0.9934 | 0.43 | 80.8% | 95.4% | 56.4% | 0.928 |

The custom CNN was selected because it had the higher validation AUC, but the margin (0.0002) is too small to call it clearly better. On test it had higher accuracy and sensitivity, while MobileNetV2 had a slightly higher AUC.

### Errors
The custom CNN missed 8 of 390 pneumonia cases but flagged 100 of 234 normal images as pneumonia. MobileNetV2 missed 18 and raised 102 false alarms. Both models catch most pneumonia but are poor at recognising normal X-rays.

Test scores are clearly lower than validation scores. One possible reason is that the test images differ from the training images, for example in how they were captured or selected. This was not verified.

### Training behaviour
The custom CNN's validation loss and accuracy swung sharply between epochs, and validation loss rose slightly in the last few, which suggests unstable training and possibly mild overfitting. Early stopping restored the best weights by validation AUC. MobileNetV2 trained much more smoothly. Its validation scores were above its training scores, which can happen when augmentation and dropout make training harder.

### Grad-CAM (custom CNN)
In the pneumonia examples, the model highlights the central and lower chest, around the heart and nearby lung. In many images it also responds strongly to the black padding, neck and shoulders. This suggests it partly relies on image shape or positioning rather than only on signs of disease, so its predictions should be treated with caution.

### Possible improvements
- Crop to the lung region to remove borders and shoulders.
- Fine-tune the top layers of MobileNetV2.
- Lower the custom CNN's learning rate for steadier training.

## Limitations
Data covers children aged one to five from one hospital, so results may not carry over to other groups. This is a course project, not a diagnostic tool.

## How to run
Open `pneumonia_cnn.ipynb` in Google Colab, select a T4 GPU, and choose **Run all**.

Car-scratch-or damage-detection.

This project implements a deep-learning system for detecting car body damage (such as scratches) using a fine-tuned ResNet18 Convolutional Neural Network (CNN).
A Streamlit interface allows users to train the model, view training metrics, load saved checkpoints, visualize image features, and run predictions on new car images.
The model automatically classifies images into predefined categories (e.g., scratch, no_scratch) and provides evaluation tools such as a confusion matrix, classification report, and prediction probabilities.
This project focuses on automatic detection of car scratches using a Convolutional Neural Network (CNN).
We fine-tune a ResNet18 model pre-trained on ImageNet to classify car surface images into:

Scratch / Damaged

No Scratch / Normal


The system includes a fully interactive Streamlit application which provides:

1. Training the CNN model with customizable hyperparameters.


2. Loading saved models and restoring their training metrics.


3. Visualizing training performance (loss curves, accuracy curves).


4. Evaluating the model using classification reports and confusion matrices.


5. Running inference on uploaded or folder-based images.


6. Exporting predictions to CSV files.



The project uses modern deep-learning concepts such as transfer learning, data augmentation, and metrics tracking, making it practical and aligned with real-world automotive inspection tasks.


--------------

This project presents a complete deep-learning pipeline for car scratch detection, built using ResNet18 — a popular Convolutional Neural Network pretrained on ImageNet.


1) problem definition and data collection :  (mahmoud)

Responsibilities:

Organizing the dataset into class-based folders (scratch, no_scratch).

Applying image resizing standards (e.g., 224×224).

Checking corrupted images and cleaning the dataset.

Ensuring correct file structure for training & testing.


What they actually did in the project:

Ensured the entire dataset works smoothly with the CNN pipeline.

Defined image transformations used inside the training dataloaders.


---

2) Data Augmentation & Transform Pipeline: (mohamed yakot)

Responsibilities:

Building the full image transform pipeline using torchvision.transforms.

Implementing augmentations:

RandomHorizontalFlip

RandomRotation

Resize

Normalization


---

3) Dataset Loader Development (emad)

Responsibilities:

Implementing SimpleImageDataset class.

Writing code that:

Reads images safely.

Applies transforms.

Returns image tensors + labels.


What they did in the project:

Built the dataset class used by the training loop.

Implemented the train/val splitting logic (stratified style).



---

4️) Model Architecture (ResNet18 Fine-Tuning) (emad)

Responsibilities:

Setting up the ResNet18 architecture.

Modifying the final fully-connected layer.

Implementing the freeze/unfreeze backbone functionality.


What they did in code:

Wrote the create_model() function, including:

Replacing model.fc.

Controlling which layers are trainable.


---

5️) Training loop & Metrics Tracking (mohamed yosry)

Responsibilities:

Implementing the CNN training loop.


What they did in code:

Built the entire epoch-by-epoch training process.

Added best-model saving mechanism.



---

6️) Streamlit User Interface (UI) Developer (yousef)

Responsibilities:

Building the main user interface for the project.

Adding:

Training panel

Model loading panel

Test image upload

Evaluation modul

Metrics visualization (loss curves, accuracy curves)

Predictions table + CSV exporter



What they actually did:

Developed all Streamlit UI sections.

Connected the UI to the backend training & inference functions.



---

7) Data Analysis : (Ahmed)

Responsibilities:

Implement calssification report and confusion matrix generation :


Train loss

validation loss

validation accuracy:


saving : 

model.pth

history.joblib

report.joblib

cm.joblib

---

8) Evaluation the model :  (abdalla)

implemention :

Load the saved model and class labels

The trained weights (model.pth) and class names (classes.joblib) are loaded into session memory.

This ensures consistent predictions even after restarting the application.


 Compute evaluation metrics :

Accuracy

Macro F1-Score

Per-class precision & recall (classification report)

Predictions saved to eval_results.csv

Confusion matrix saved as an image: confusion_heatmap.png

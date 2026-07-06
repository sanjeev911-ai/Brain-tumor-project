import json

# Define the complete Jupyter Notebook structure and raw JSON content
notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Brain Tumor 4-Class Classification using Custom CNN\n",
    "This notebook contains the complete pipeline for multi-class brain tumor classification using a custom Convolutional Neural Network (CNN). The dataset consists of 12,064 MRI images categorized into four distinct classes: **Pituitary, No Tumor, Meningioma, and Glioma**.\n",
    "\n",
    "### Pipeline Stages:\n",
    "1. Data Loading & Augmentation\n",
    "2. Model Architecture Design\n",
    "3. Training Pipeline setup with Callbacks\n",
    "4. Performance Evaluation (Classification Report & Confusion Matrix)\n",
    "5. Single-Image Inference Engine for User Uploads"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.metrics import classification_report, confusion_matrix\n",
    "\n",
    "import tensorflow as tf\n",
    "from tensorflow.keras import layers, models, optimizers, callbacks\n",
    "from tensorflow.keras.utils import image_dataset_from_directory"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup & Configuration\n",
    "Provide the main directory path containing the four class subfolders. Adjust batch sizes and image target shapes here."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Update this path to match your local extraction directory\n",
    "DATASET_DIR = \"path_to_your_dataset_folder\" \n",
    "\n",
    "IMG_SIZE = (224, 224)\n",
    "BATCH_SIZE = 32\n",
    "EPOCHS = 20"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Data Preprocessing & Augmentation\n",
    "We separate the dataset into an **80% Training split** and a **20% Validation split** using a fixed seed to ensure determinism. An integrated augmentation pipeline resolves potential geometric discrepancies across MRI acquisition protocols."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"--> Loading training partition...\")\n",
    "train_ds = image_dataset_from_directory(\n",
    "    DATASET_DIR,\n",
    "    validation_split=0.2,\n",
    "    subset=\"training\",\n",
    "    seed=42,\n",
    "    image_size=IMG_SIZE,\n",
    "    batch_size=BATCH_SIZE,\n",
    "    label_mode='categorical'\n",
    ")\n",
    "\n",
    "print(\"\\n--> Loading validation partition...\")\n",
    "val_ds = image_dataset_from_directory(\n",
    "    DATASET_DIR,\n",
    "    validation_split=0.2,\n",
    "    subset=\"validation\",\n",
    "    seed=42,\n",
    "    image_size=IMG_SIZE,\n",
    "    batch_size=BATCH_SIZE,\n",
    "    label_mode='categorical'\n",
    ")\n",
    "\n",
    "CLASS_NAMES = train_ds.class_names\n",
    "print(f\"\\nDetected target classes: {CLASS_NAMES}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Data Augmentation to counter regular overfitting patterns\n",
    "data_augmentation = tf.keras.Sequential([\n",
    "    layers.RandomFlip(\"horizontal\"),\n",
    "    layers.RandomRotation(0.15),\n",
    "    layers.RandomZoom(0.1),\n",
    "])\n",
    "\n",
    "# Optimizing runtime execution using caching and prefetching\n",
    "train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y)).prefetch(buffer_size=tf.data.AUTOTUNE)\n",
    "val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Custom CNN Architecture Design\n",
    "Our architecture employs four progressive convolutional blocks scaled with Batch Normalization layers to smooth internal covariate shift. Instead of flattening the terminal multidimensional feature representations (which inflates parameters), we deploy a Global Average Pooling layer."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def build_brain_tumor_cnn(input_shape=(224, 224, 3), num_classes=4):\n",
    "    model = models.Sequential()\n",
    "    \n",
    "    # Standardizes values out of raw range [0-255] directly into [0-1]\n",
    "    model.add(layers.Rescaling(1./255, input_shape=input_shape))\n",
    "\n",
    "    # Convolutional Block 1\n",
    "    model.add(layers.Conv2D(32, (3, 3), padding='same'))\n",
    "    model.add(layers.BatchNormalization())\n",
    "    model.add(layers.Activation('relu'))\n",
    "    model.add(layers.MaxPooling2D((2, 2)))\n",
    "    model.add(layers.Dropout(0.2))\n",
    "\n",
    "    # Convolutional Block 2\n",
    "    model.add(layers.Conv2D(64, (3, 3), padding='same'))\n",
    "    model.add(layers.BatchNormalization())\n",
    "    model.add(layers.Activation('relu'))\n",
    "    model.add(layers.MaxPooling2D((2, 2)))\n",
    "    model.add(layers.Dropout(0.25))\n",
    "\n",
    "    # Convolutional Block 3\n",
    "    model.add(layers.Conv2D(128, (3, 3), padding='same'))\n",
    "    model.add(layers.BatchNormalization())\n",
    "    model.add(layers.Activation('relu'))\n",
    "    model.add(layers.MaxPooling2D((2, 2)))\n",
    "    model.add(layers.Dropout(0.3))\n",
    "\n",
    "    # Convolutional Block 4\n",
    "    model.add(layers.Conv2D(128, (3, 3), padding='same'))\n",
    "    model.add(layers.BatchNormalization())\n",
    "    model.add(layers.Activation('relu'))\n",
    "    model.add(layers.MaxPooling2D((2, 2)))\n",
    "    model.add(layers.Dropout(0.3))\n",
    "\n",
    "    # Dense Classification Head\n",
    "    model.add(layers.GlobalAveragePooling2D())\n",
    "    model.add(layers.Dense(256))\n",
    "    model.add(layers.BatchNormalization())\n",
    "    model.add(layers.Activation('relu'))\n",
    "    model.add(layers.Dropout(0.4))\n",
    "    \n",
    "    model.add(layers.Dense(num_classes, activation='softmax'))\n",
    "    return model\n",
    "\n",
    "model = build_brain_tumor_cnn(num_classes=len(CLASS_NAMES))\n",
    "model.compile(\n",
    "    optimizer=optimizers.Adam(learning_rate=0.001),\n",
    "    loss='categorical_crossentropy',\n",
    "    metrics=['accuracy']\n",
    ")\n",
    "\n",
    "model.summary()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Model Optimization & Training Loop\n",
    "We embed two primary callbacks: `ReduceLROnPlateau` drops the learning rate dynamically if training optimization plateaus, while `EarlyStopping` guarantees termination if validation loss ceases to decline."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "lr_reduction = callbacks.ReduceLROnPlateau(monitor='val_loss', patience=2, factor=0.5, min_lr=1e-6, verbose=1)\n",
    "early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)\n",
    "\n",
    "print(\"--> Beginning network compilation and training fit iterations...\")\n",
    "history = model.fit(\n",
    "    train_ds,\n",
    "    validation_data=val_ds,\n",
    "    epochs=EPOCHS,\n",
    "    callbacks=[lr_reduction, early_stop]\n",
    ")\n",
    "\n",
    "# Save structural states\n",
    "model.save(\"brain_tumor_cnn_model.keras\")\n",
    "print(\"\\n--> Optimization structural model successfully saved to disk as 'brain_tumor_cnn_model.keras'\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Granular Model Evaluation\n",
    "This block extracts individual class evaluation statistics including Precision, Recall, and F1-scores, then maps anomalies visually onto a Confusion Matrix heatmap."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "y_true = []\n",
    "y_pred = []\n",
    "\n",
    "print(\"--> Computing inference matrices across validation partitions...\")\n",
    "for images, labels in val_ds:\n",
    "    preds = model.predict(images, verbose=0)\n",
    "    y_true.extend(np.argmax(labels.numpy(), axis=1))\n",
    "    y_pred.extend(np.argmax(preds, axis=1))\n",
    "\n",
    "y_true = np.array(y_true)\n",
    "y_pred = np.array(y_pred)\n",
    "\n",
    "print(\"\\n=== Classification Report ===\")\n",
    "print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))\n",
    "\n",
    "# Compute & render heatmap visuals\n",
    "cm = confusion_matrix(y_true, y_pred)\n",
    "plt.figure(figsize=(8, 6))\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)\n",
    "plt.title('Brain Tumor Classification Confusion Matrix')\n",
    "plt.xlabel('Predicted Label')\n",
    "plt.ylabel('True Label')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Real-Time Single Image Inference Engine\n",
    "Pass the path of an external, single unseen MRI scan to test the model's performance manually."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def predict_user_image(image_path, model_instance, class_labels):\n",
    "    \"\"\"\n"
    "    Parses a unique local MRI scan path, scales geometry, and prints diagnostic classes.\n"
    "    \"\"\"\n"
    "    if not os.path.exists(image_path):\n"
    "        print(f\"Error: Path target '{image_path}' could not be located.\")\n"
    "        return\n",
    "\n",
    "    # Load and scale targeting shape metrics\n",
    "    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)\n"
    "    img_array = tf.keras.utils.img_to_array(img)\n"
    "    img_array = tf.expand_dims(img_array, 0) # Append structural batch dimensions\n",
    "\n",
    "    # Execute batch network prediction\n",
    "    predictions = model_instance.predict(img_array, verbose=0)\n",
    "    score = predictions[0]\n"
    "    predicted_class_idx = np.argmax(score)\n"
    "    confidence = score[predicted_class_idx] * 100\n",
    "\n",
    "    print(\"\\n\" + \"=\"*40)\n",
    "    print(f\"Target Filename: {os.path.basename(image_path)}\")\n"
    "    print(f\"Predicted Diagnosis: {class_labels[predicted_class_idx].upper()}\")\n"
    "    print(f\"Confidence Rating: {confidence:.2f}%\")\n"
    "    print(\"=\"*40)\n",
    "    \n",
    "    # Output plotting metrics\n",
    "    plt.imshow(img)\n"
    "    plt.title(f\"Prediction: {class_labels[predicted_class_idx]} ({confidence:.1f}%)\")\n"
    "    plt.axis('off')\n"
    "    plt.show()\n",
    "\n",
    "# --- Usage Execution Instruction Block ---\n",
    "# target_scan = \"path/to/unseen_mri.jpg\"\n",
    "# predict_user_image(target_scan, model, CLASS_NAMES)"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

# Write out raw data structural text directly to file destination
output_filename = "brain_tumor_classification.ipynb"
with open(output_filename, "w", encoding="utf-8") as f:
    json.dump(notebook_content, f, indent=1)

print(f"Success! Notebook file generated perfectly as: '{output_filename}'")
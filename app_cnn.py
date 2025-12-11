# (mahmoud)-----------------------------
import os
import random
import time
import joblib
from glob import glob
from collections import Counter

import streamlit as st
import numpy as np
from PIL import Image
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import pandas as pd

class SimpleImageDataset(Dataset):
    
    def __init__(self, paths, labels, transform=None):
        self.paths = list(paths)
        self.labels = list(labels) if labels is not None else [None]*len(self.paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        try:
            img = Image.open(p).convert('RGB')
        except Exception:
            
            img = Image.new('RGB', (224,224), (0,0,0))
        if self.transform:
            img = self.transform(img)
        lbl = -1 if self.labels[idx] is None else int(self.labels[idx])
        return img, lbl

def create_dataloaders(train_dir, img_size=224, batch_size=16, max_per_class=0, val_frac=0.15):
    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    if not classes:
        raise RuntimeError("No class subfolders found in train_dir")

    # collect paths + labels
    paths = []
    labels = []
    counts = Counter()
    for i, cls in enumerate(classes):
        fpaths = sorted(glob(os.path.join(train_dir, cls, '*')))
        fpaths = [p for p in fpaths if p.lower().endswith(('.jpg','.jpeg','.png'))]
        counts[cls] = len(fpaths)
        if max_per_class and len(fpaths) > max_per_class:
            random.shuffle(fpaths)
            fpaths = fpaths[:max_per_class]
        for p in fpaths:
            paths.append(p)
            labels.append(i)

    if len(paths) == 0:
        raise RuntimeError("No images found in train_dir classes")



    # Augmentioin (yakot)-------------------------
    transform_train = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    transform_val = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])


    idxs_by_class = {i: [] for i in range(len(classes))}
    for idx, lbl in enumerate(labels):
        idxs_by_class[lbl].append(idx)

    train_idxs = []
    val_idxs = []
    for lbl, idxs in idxs_by_class.items():
        n = len(idxs)
        n_val = max(1, int(n * val_frac)) if n>1 else 0
        random.shuffle(idxs)
        val_idxs.extend(idxs[:n_val])
        train_idxs.extend(idxs[n_val:])

    train_paths = [paths[i] for i in train_idxs]
    train_labels = [labels[i] for i in train_idxs]
    val_paths = [paths[i] for i in val_idxs]
    val_labels = [labels[i] for i in val_idxs]

    train_ds = SimpleImageDataset(train_paths, train_labels, transform=transform_train)
    val_ds = SimpleImageDataset(val_paths, val_labels, transform=transform_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, classes, dict(counts)

#  -----------------------------------------------------------------------

# Model creation: ResNet18 fine.tune (emad)
def create_model(num_classes, freeze_backbone=True):
    model = models.resnet18(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)  # modified final classifier
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith('fc'):
                param.requires_grad = False
    return model

# -------------------------------------------------------------------------

# Training loop (mohamed)
def train_model(train_dir, output_dir, epochs=5, batch_size=16, lr=1e-3, img_size=224, max_per_class=0, freeze_backbone=True, device=None):
    os.makedirs(output_dir, exist_ok=True)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, classes, counts = create_dataloaders(train_dir, img_size=img_size, batch_size=batch_size, max_per_class=max_per_class)
    num_classes = len(classes)

    model = create_model(num_classes, freeze_backbone=freeze_backbone)
    model = model.to(device)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    history = {"train_loss":[], "val_loss":[], "val_acc":[]}

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device, dtype=torch.long)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            n_seen += imgs.size(0)
        train_loss = running_loss / max(1, n_seen)

        # validation
        model.eval()
        val_loss = 0.0
        val_seen = 0
        correct = 0
        total = 0
        preds = []
        trues = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device, dtype=torch.long)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                _, p = outputs.max(1)
                correct += (p == labels).sum().item()
                total += imgs.size(0)
                preds.extend(p.cpu().tolist())
                trues.extend(labels.cpu().tolist())
                val_seen += imgs.size(0)
        val_loss = val_loss / max(1, val_seen)
        val_acc = correct / max(1, total) if total>0 else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
            joblib.dump(classes, os.path.join(output_dir, "classes.joblib"))

        print(f"Epoch {epoch}/{epochs} - train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    
    try:
        model.load_state_dict(torch.load(os.path.join(output_dir, "model.pth"), map_location=device))
    except Exception:
        pass

    
    all_preds = []
    all_trues = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device, dtype=torch.long)
            outputs = model(imgs)
            _, p = outputs.max(1)
            all_preds.extend(p.cpu().tolist())
            all_trues.extend(labels.cpu().tolist())

    report = classification_report(all_trues, all_preds, target_names=classes, zero_division=0)
    cm = confusion_matrix(all_trues, all_preds, labels=list(range(len(classes))))
    # save training metrics so Load button can find them later
    try:
        # save history (loss/acc per epoch)
        joblib.dump(history, os.path.join(output_dir, "history.joblib"))
    except Exception:
        pass
    try:
        # save textual classification report
        joblib.dump(report, os.path.join(output_dir, "report.joblib"))
    except Exception:
        pass
    try:
        # save confusion matrix (numpy array)
        joblib.dump(cm, os.path.join(output_dir, "cm.joblib"))
    except Exception:
        pass
    try:
        # ensure classes file exists (may have been saved earlier, but safe to (re)save)
        joblib.dump(classes, os.path.join(output_dir, "classes.joblib"))
    except Exception:
        pass
    try:
        # also save a lightweight summary JSON-like dict (optional, handy)
        summary = {"best_val_acc": float(best_val_acc), "num_epochs": int(epochs), "counts": counts}
        joblib.dump(summary, os.path.join(output_dir, "train_summary.joblib"))
    except Exception:
        pass

    return {"report": report, "cm": cm, "classes": classes, "counts": counts, "history": history}, True

#  ----------------------------------------------------------------------------------------------------------------

# (emad)

def load_model_into_session(model_path, classes_path, device=None):
    """Load model weights and classes into st.session_state for later inference/eval."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    classes = joblib.load(classes_path)
    num_classes = len(classes)
    model = create_model(num_classes, freeze_backbone=False)  # inference: all params trainable flag doesn't matter
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    # store
    st.session_state['cnn_model'] = model
    st.session_state['cnn_classes'] = classes
    st.session_state['cnn_device'] = device
    st.success("Model and classes loaded into session.")

def predict_paths_using_session(image_paths, img_size=224):
    """Predict given list of paths using model in st.session_state (must be loaded)."""
    if 'cnn_model' not in st.session_state:
        raise RuntimeError("Model not loaded into session.")
    model = st.session_state['cnn_model']
    device = st.session_state.get('cnn_device', ('cuda' if torch.cuda.is_available() else 'cpu'))
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    preds = []
    probs = []
    for p in image_paths:
        try:
            img = Image.open(p).convert('RGB')
        except:
            img = Image.new('RGB', (img_size,img_size), (0,0,0))
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)
            pr = torch.softmax(out, dim=1).cpu().numpy()[0]
            pred_idx = int(pr.argmax())
            preds.append(st.session_state['cnn_classes'][pred_idx])
            probs.append(pr.tolist())
    return preds, probs
# ------------------------------------------------------------------------------------

# Streamlit GUI (yousef)
st.set_page_config(layout="wide", page_title="CNN PROJECT")
st.title("CNN Project")

st.markdown("Train With (ResNet18)")

with st.expander("Training controls", expanded=True):
    train_dir = st.text_input("Train folder path (with subfolders per class)", value="train")
    output_dir = st.text_input("Output folder to save model", value="output")
    epochs = st.number_input("Epochs", min_value=1, value=5)
    batch_size = st.number_input("Batch size", min_value=1, value=16)
    img_size = st.number_input("Image size (square)", min_value=64, value=224)
    lr = st.number_input("Learning rate", min_value=1e-6, format="%.6f", value=1e-3)
    max_per_class = st.number_input("Max images per class (0 = all)", min_value=0, value=0)
    freeze_backbone = st.checkbox("Freeze backbone (train only final fc)", value=True)
    train_button = st.button("Train Model")

# --------------------------------------------------(ahmed)

if st.button("Show training metrics"):
    
    history = st.session_state.get("history", None)
    report = st.session_state.get("holdout_report", None)
    cm = st.session_state.get("holdout_cm", None)
    classes = st.session_state.get("holdout_classes", None)

    if history is None:
        try:
            import joblib
            hist_path = os.path.join(output_dir, "history.joblib")
            rep_path = os.path.join(output_dir, "report.joblib")
            cm_path = os.path.join(output_dir, "cm.joblib")
            if os.path.exists(hist_path):
                history = joblib.load(hist_path)
            if os.path.exists(rep_path):
                report = joblib.load(rep_path)
            if os.path.exists(cm_path):
                cm = joblib.load(cm_path)
            if classes is None and os.path.exists(os.path.join(output_dir, "classes.joblib")):
                classes = joblib.load(os.path.join(output_dir, "classes.joblib"))
        except Exception:
            pass

    if history is None and (report is None or cm is None):
        st.error("No training metrics found. Train a model first (or point Output folder to a training run that saved metrics).")
    else:
        st.subheader("Training history / metrics")
    
        if history is not None:
            import matplotlib.pyplot as plt
            epochs = list(range(1, len(history.get("train_loss", [])) + 1))
            fig, ax = plt.subplots(1,1, figsize=(6,3))
            ax.plot(epochs, history.get("train_loss", []), label="train_loss")
            ax.plot(epochs, history.get("val_loss", []), label="val_loss")
            ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
            st.pyplot(fig)

            fig2, ax2 = plt.subplots(1,1, figsize=(6,3))
            ax2.plot(epochs, history.get("val_acc", []), label="val_acc")
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation Accuracy"); ax2.set_ylim(0,1)
            st.pyplot(fig2)

        if report is not None:
            st.subheader("Classification report")
            st.text(report if isinstance(report, str) else str(report))

        if cm is not None and classes is not None:
            st.subheader("Confusion matrix (val)")
            import numpy as np
            fig_cm, ax_cm = plt.subplots(figsize=(5,4))
            ax_cm.imshow(np.array(cm), cmap="Blues")
            ax_cm.set_xticks(range(len(classes))); ax_cm.set_xticklabels(classes, rotation=45)
            ax_cm.set_yticks(range(len(classes))); ax_cm.set_yticklabels(classes)
            for i in range(np.array(cm).shape[0]):
                for j in range(np.array(cm).shape[1]):
                    ax_cm.text(j,i, int(np.array(cm)[i,j]), ha="center", va="center")
            st.pyplot(fig_cm)

# -----------------------------------------------------
if 'holdout' not in st.session_state:
    st.session_state['holdout'] = None

if train_button:
    try:
        with st.spinner("Training... this may take a while"):
            result, ok = train_model(
                train_dir,
                output_dir,
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
                img_size=int(img_size),
                max_per_class=(None if int(max_per_class)==0 else int(max_per_class)),
                freeze_backbone=bool(freeze_backbone)
            )
        if not ok:
            st.error("Training failed: " + str(result))
        else:
            st.success("Training finished. Model saved to: " + output_dir)
            
            model_file = os.path.join(output_dir, "model.pth")
            classes_file = os.path.join(output_dir, "classes.joblib")
            if os.path.exists(model_file) and os.path.exists(classes_file):
                try:
                    load_model_into_session(model_file, classes_file)
                except Exception:
                    
                    pass
    except Exception as e:
        st.error("Error during training: " + str(e))



st.markdown("---")
st.header("Load the saved model")
model_path = st.text_input("Model .pth path", value=os.path.join(output_dir, "model.pth"))
classes_path = st.text_input("Classes joblib path", value=os.path.join(output_dir, "classes.joblib"))
img_size_inf = st.number_input("Inference image size", min_value=64, value=224, key="inf_size")


if st.button("Load Model into Session"):
    if not os.path.exists(model_path) or not os.path.exists(classes_path):
        st.error("Model or classes file not found. Make sure paths are correct.")
    else:
        try:
            try:
                
                load_model_into_session(model_path, classes_path)
            except NameError:
                
                try:
                    st.session_state.classes = joblib.load(classes_path)
                except Exception as e:
                    st.error("Failed to load classes file: " + str(e))
                    raise

                
                st.session_state.model_path = model_path
                st.success("Classes loaded and model path stored in session (fallback).")

            base_folder = os.path.dirname(model_path) if os.path.dirname(model_path) else output_dir
            hist_file = os.path.join(base_folder, "history.joblib")
            report_file = os.path.join(base_folder, "report.joblib")
            cm_file = os.path.join(base_folder, "cm.joblib")


            if os.path.exists(hist_file):
                try:
                    st.session_state.history = joblib.load(hist_file)
                except Exception as e:
                    st.warning(f"Failed to load history.joblib: {e}")

            
            if os.path.exists(report_file):
                try:
                    st.session_state.holdout_report = joblib.load(report_file)
                except Exception as e:
                    st.warning(f"Failed to load report.joblib: {e}")

            if os.path.exists(cm_file):
                try:
                    st.session_state.holdout_cm = joblib.load(cm_file)
                except Exception as e:
                    st.warning(f"Failed to load cm.joblib: {e}")

            
            if 'holdout_classes' not in st.session_state or st.session_state.holdout_classes is None:
                st.session_state.holdout_classes = st.session_state.get('classes', None)

            st.success("Model (and training metrics if found) loaded into session.")
        except Exception as e:
            st.error("Failed to load model: " + str(e))




st.markdown("---")
st.header("Test images (upload or browse folder)")

uploaded = st.file_uploader("Upload images", type=["jpg","jpeg","png"], accept_multiple_files=True)
test_folder = st.text_input("Or provide a test folder path ", value="test")

test_paths = []
if uploaded:
    tmp = "temp_test_upload"
    os.makedirs(tmp, exist_ok=True)
    for f in uploaded:
        dest = os.path.join(tmp, f.name)
        with open(dest, "wb") as fh:
            fh.write(f.read())
        test_paths.append(dest)
if test_folder and os.path.isdir(test_folder):
    imgs = sorted([p for p in glob(os.path.join(test_folder, '**', '*.*'), recursive=True) if p.lower().endswith(('.jpg','.jpeg','.png'))])
    test_paths.extend(imgs)

st.write(f"Prepared {len(test_paths)} test images")


if st.button("Run or predict images"):
    if 'cnn_model' in st.session_state:
        if len(test_paths) == 0:
            st.error("No test images provided.")
        else:
            try:
                preds, probs = predict_paths_using_session(test_paths, img_size=img_size_inf)
                df = pd.DataFrame({"path": test_paths, "pred": preds})
                st.dataframe(df)
                outcsv = os.path.join(output_dir, "predictions.csv")
                df.to_csv(outcsv, index=False)
                st.success("Saved predictions to " + outcsv)
            except Exception as e:
                st.error("Inference failed: " + str(e))
    else:
        st.error("Model not loaded into session. Use 'Load Model into Session' or train a model first.")
# --------------------------------------------------------------

# evaluate (abdalla)
st.markdown("")
if st.button("Evaluate Model"):
    
    if 'cnn_model' not in st.session_state:
        st.error("Model not loaded in session. Press 'Load Model into Session' or train a model.")
    elif len(test_paths) == 0:
        st.error("No test images provided. Upload or provide test folder (with subfolders per class).")
    else:
        
        y_true = []
        paths_with_labels = []
        for p in test_paths:
            parent = os.path.basename(os.path.dirname(p))
            if parent in st.session_state['cnn_classes']:
                y_true.append(parent)
                paths_with_labels.append(p)
        if len(paths_with_labels) == 0:
            st.error("No labeled test images found. For evaluation, test images must be inside subfolders named by class (e.g. test/ripe/img1.jpg).")
        else:
            
            preds, probs = predict_paths_using_session(paths_with_labels, img_size=img_size_inf)
            
            
            classes_list = st.session_state['cnn_classes']
            y_true_idx = [classes_list.index(x) for x in y_true]
            y_pred_idx = [classes_list.index(x) for x in preds]
            
            report = classification_report(y_true_idx, y_pred_idx, target_names=classes_list, zero_division=0)
            cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(len(classes_list))))
            acc = accuracy_score(y_true_idx, y_pred_idx)
            f1_macro = f1_score(y_true_idx, y_pred_idx, average='macro', zero_division=0)
            st.subheader("Classification report")
            st.text(report)
            st.subheader("Confusion matrix heatmap")
            fig, ax = plt.subplots(figsize=(6,5))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(classes_list))); ax.set_xticklabels(classes_list, rotation=45)
            ax.set_yticks(range(len(classes_list))); ax.set_yticklabels(classes_list)
            for r in range(cm.shape[0]):
                for c in range(cm.shape[1]):
                    ax.text(c,r,cm[r,c],ha="center",va="center")
            st.pyplot(fig)
            st.write(f"Accuracy: {acc:.3f}   Macro F1: {f1_macro:.3f}")
            
            df = pd.DataFrame({"image_path": paths_with_labels, "true": y_true, "pred": preds})
            for i, cls in enumerate(classes_list):
                df[f"prob_{cls}"] = [p[i] for p in probs[:len(df)]]
            outcsv = os.path.join(output_dir, "eval_results.csv")
            df.to_csv(outcsv, index=False)
            outimg = os.path.join(output_dir, "confusion_heatmap.png")
            fig.savefig(outimg, dpi=150, bbox_inches='tight')
            st.success(f"Saved eval CSV: {outcsv} and heatmap: {outimg}")

st.markdown("---")

st.caption("Design By :")
st.caption("Emad Abdalmnem")
st.caption("Mahmoud Shaban")
st.caption("Mohamed Yakot")
st.caption("Yousef Ahmed")
st.caption("Abdalla Bheary")
st.caption("Ahmed Emad")
st.caption("Mohamed Yosry")
# Google Colab Training Guide - LayoutTransformer

Complete guide for training the LayoutTransformer model on Google Colab with A100 GPU.

---

## Quick Start

### 1. Select A100 GPU in Colab

**IMPORTANT:** You need Google Colab Pro+ for A100 access.

1. Open Google Colab
2. Go to **Runtime → Change runtime type**
3. Set **Hardware accelerator** to **GPU**
4. Set **GPU type** to **A100**
5. Click **Save**

### 2. Upload the Notebook

Upload [`colab_setup.ipynb`](colab_setup.ipynb) to Google Colab, or click this link:

**[Open in Colab](YOUR_COLAB_NOTEBOOK_LINK_HERE)**

### 3. Run All Cells

Click **Runtime → Run all** and the notebook will:
- Mount Google Drive
- Clone this repository
- Install dependencies
- Verify A100 GPU
- Start training with optimized configs
- Monitor with TensorBoard

**Training Time:** ~1-2 hours for 60 epochs

---

## Model Configurations

### A100 Configuration (Recommended)

**Model:** [`neural_models/configs/model_config_a100.yaml`](neural_models/configs/model_config_a100.yaml)

**Training:** [`neural_models/configs/training_config_a100.yaml`](neural_models/configs/training_config_a100.yaml)

**Specifications:**
- Model size: **~30M parameters**
- d_model: 512 (hidden dimension)
- Encoder layers: 6
- Decoder layers: 6
- Batch size: 64
- Mixed precision: BFloat16 (A100 optimized)
- Expected VRAM: ~20GB (well within A100's 40-80GB)

**Expected Performance:**
- Epoch time: ~1-2 minutes
- Total training: ~1-2 hours (60 epochs)
- **8-10x faster** than RTX 3050

### RTX 3050 Configuration (Fallback)

**Model:** [`neural_models/configs/model_config.yaml`](neural_models/configs/model_config.yaml)

**Training:** [`neural_models/configs/training_config.yaml`](neural_models/configs/training_config.yaml)

**Specifications:**
- Model size: **~7.6M parameters**
- d_model: 256
- Encoder layers: 4
- Decoder layers: 4
- Batch size: 16
- Mixed precision: Float16
- Expected VRAM: ~6GB

Use this if you accidentally get a T4/V100 GPU instead of A100.

---

## Data Files Setup

Training data is **NOT** included in the git repository (to keep repo size small). You have **two options**:

### Option A: Upload Pre-processed Data (Recommended)

**Fastest method - use this if you already have the data files.**

1. Upload these files to your Google Drive:
   - `training_data.csv` (49MB)
   - `templates_full.json` (26MB)

2. Create a folder in Google Drive:
   ```
   /MyDrive/layout_data/
   ```

3. Place the files there:
   ```
   /MyDrive/layout_data/training_data.csv
   /MyDrive/layout_data/templates_full.json
   ```

4. Update the path in [`colab_setup.ipynb`](colab_setup.ipynb) Cell 5:
   ```python
   DRIVE_DATA_PATH = "/content/drive/MyDrive/layout_data"
   ```

5. Run Cell 5 to copy data to Colab

6. Run the conversion script:
   ```bash
   python scripts/data_processing/convert_csv_to_layouts_json.py
   ```

### Option B: Regenerate from Source Templates

**Slower method - use this if you don't have pre-processed data.**

1. Upload `templates_full.json` to Google Drive (or to Colab directly)

2. Uncomment and run Cell 5 (Option B) in the notebook:
   ```python
   !python scripts/data_processing/extract_template_data.py 2
   !python scripts/data_processing/convert_csv_to_layouts_json.py
   ```

3. This will regenerate all training data from scratch (~5-10 minutes)

---

## Manual Training (Command Line)

If you prefer manual control instead of using the notebook, you can run training directly:

### Step 1: Clone Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd "Ready to Go"
```

### Step 2: Install Dependencies
```bash
pip install -q -r requirements_colab.txt
```

### Step 3: Prepare Data
Follow **Option A** or **Option B** from above.

### Step 4: Start Training with A100 Config
```bash
python neural_models/training/train.py \
    --model_config neural_models/configs/model_config_a100.yaml \
    --training_config neural_models/configs/training_config_a100.yaml
```

### Step 5: Monitor with TensorBoard
```bash
tensorboard --logdir /content/drive/MyDrive/layout_transformer/logs
```

---

## Checkpoints and Logs

All checkpoints and logs are saved to **Google Drive** for persistence across Colab sessions.

### Checkpoint Location
```
/content/drive/MyDrive/layout_transformer/checkpoints/
```

**Files saved:**
- `best_model.pth` - Best model based on validation loss
- `checkpoint_epoch_N.pth` - Checkpoint every epoch

### Log Location
```
/content/drive/MyDrive/layout_transformer/logs/
```

**Files saved:**
- TensorBoard event files
- Training logs

### Downloading Checkpoints

After training completes, download the best model:

1. Open Google Drive
2. Navigate to `/MyDrive/layout_transformer/checkpoints/`
3. Download `best_model.pth`
4. Copy to your local project: `neural_models/training/checkpoints/`

Or use Colab's download function (in Cell 8 of notebook).

---

## Monitoring Training

### TensorBoard

The notebook automatically starts TensorBoard in Cell 7.

**Metrics tracked:**
- Train/Val loss
- R² score (position accuracy)
- MAE (mean absolute error in pixels)
- Overlap rate (% of overlapping elements)
- Boundary violations
- Learning rate
- GPU memory usage

### Console Logs

Training logs are printed to console every batch (every 100 batches) showing:
- Epoch number and phase
- Train loss breakdown (position, size, overlap, boundary)
- Validation metrics (loss, R², MAE, overlap rate)
- Epoch time

---

## Troubleshooting

### Out of Memory (OOM) Errors

**Symptom:** Training crashes with "CUDA out of memory"

**Solution 1:** Reduce batch size in [`training_config_a100.yaml`](neural_models/configs/training_config_a100.yaml):
```yaml
training:
  batch_size: 32  # Reduce from 64
```

**Solution 2:** Reduce model size in [`model_config_a100.yaml`](neural_models/configs/model_config_a100.yaml):
```yaml
model:
  d_model: 384  # Reduce from 512
  n_encoder_layers: 4  # Reduce from 6
  n_decoder_layers: 4  # Reduce from 6
```

### Runtime Disconnections

**Symptom:** Colab disconnects during training

**Solution:**
- Checkpoints are saved every epoch to Google Drive
- Training automatically resumes from last checkpoint (if implemented)
- Keep Colab tab active to prevent disconnection
- Use Colab Pro+ for longer runtime limits

### Slow Training Speed

**Symptom:** Training takes >5 minutes per epoch

**Possible Causes:**
1. **Not using A100 GPU** - Verify GPU type in Cell 4. If you see T4 or V100, change runtime to A100.
2. **Data loading bottleneck** - Check `num_workers` in config (should be 4)
3. **Small batch size** - Increase batch_size to 64 (if VRAM allows)
4. **CPU fallback** - Verify CUDA is enabled: `torch.cuda.is_available()` should return `True`

### Data Files Not Found

**Symptom:** Error "layouts.json not found" or "training_data.csv not found"

**Solution:**
1. Verify paths in Cell 5 of notebook
2. Check that files exist in Google Drive
3. Run conversion script: `python scripts/data_processing/convert_csv_to_layouts_json.py`
4. Check output: `neural_models/data/processed/layouts.json` should exist

### Wrong GPU Type

**Symptom:** Cell 4 shows "T4" or "V100" instead of "A100"

**Solution:**
1. Go to **Runtime → Change runtime type**
2. Set GPU type to **A100**
3. Click **Save**
4. Restart runtime and re-run notebook

### Installation Errors

**Symptom:** Pip install fails or package conflicts

**Solution 1:** Update pip first:
```bash
pip install --upgrade pip
```

**Solution 2:** Install PyTorch manually with CUDA 11.8:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**Solution 3:** Clear pip cache:
```bash
pip cache purge
```

---

## Expected Results

### Training Metrics

**Good training should show:**
- **Train loss:** Decreasing from ~1.0 → ~0.1-0.2
- **Val loss:** Decreasing steadily (should follow train loss)
- **Val R²:** Increasing from ~0.0 → ~0.85-0.95
- **Val MAE:** Decreasing to ~10-20px
- **Overlap rate:** Decreasing to <5%

### Performance Comparison

| Metric | RTX 3050 | A100 | Improvement |
|--------|----------|------|-------------|
| Parameters | 7.6M | 30M | **4x more** |
| Batch size | 16 | 64 | **4x larger** |
| Epoch time | ~10-15 min | ~1-2 min | **~8x faster** |
| Total time | ~10 hours | ~1-2 hours | **~8x faster** |
| VRAM usage | ~6GB | ~20GB | 3.3x more |
| Model quality | Good | **Better** | Larger capacity |

---

## After Training

### 1. Download Best Model

Download `best_model.pth` from Google Drive:
```
/MyDrive/layout_transformer/checkpoints/best_model.pth
```

### 2. Copy to Local Project

Place the model in your local project:
```
neural_models/training/checkpoints/best_model.pth
```

### 3. Use in Visualization App

Update the visualization app to load the trained model:

**File:** [`visualization_app/app.py`](visualization_app/app.py)

```python
# Load trained model
checkpoint_path = "../neural_models/training/checkpoints/best_model.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

### 4. Test Predictions

Run the visualization app to test layout predictions on new templates!

---

## Tips and Best Practices

### 1. Monitor VRAM Usage
- Check GPU memory in TensorBoard
- A100 should use ~20GB for the default config
- If using >70GB, reduce batch size

### 2. Use Early Stopping
- Training will stop automatically if validation loss stops improving
- Patience set to 8 epochs by default
- Best model is always saved

### 3. Save Checkpoints Frequently
- Checkpoints save every epoch by default
- Saved to Google Drive for persistence
- Can resume training from any checkpoint

### 4. Compare Configs
- Try both A100 and RTX 3050 configs
- A100 config should perform better (more parameters)
- RTX config is faster to train but lower capacity

### 5. Data Augmentation (Future)
- Currently disabled in config
- Can enable for better generalization
- May increase training time

---

## Next Steps

After successful training:

1. ✅ **Download best model** from Google Drive
2. ✅ **Test in visualization app** with real templates
3. ✅ **Compare predictions** vs ground truth layouts
4. ✅ **Fine-tune hyperparameters** if needed
5. ✅ **Share results** and model performance metrics

---

## Support

**Issues?** Check the [Troubleshooting](#troubleshooting) section above.

**Still stuck?** Open an issue on GitHub with:
- Error message
- GPU type (from Cell 4)
- Config files used
- Training logs

---

## Repository Structure

```
Ready to Go/
├── colab_setup.ipynb              # ← ONE-CLICK COLAB SETUP
├── COLAB_README.md                # ← THIS FILE
├── requirements_colab.txt         # ← Colab dependencies
├── neural_models/
│   ├── configs/
│   │   ├── model_config_a100.yaml      # A100 model config
│   │   ├── training_config_a100.yaml   # A100 training config
│   │   ├── model_config.yaml           # RTX 3050 config (fallback)
│   │   └── training_config.yaml        # RTX 3050 training (fallback)
│   ├── training/
│   │   └── train.py                    # Training script (updated)
│   └── data/
│       └── processed/
│           └── layouts.json            # Generated from CSV
├── scripts/
│   └── data_processing/
│       ├── extract_template_data.py
│       └── convert_csv_to_layouts_json.py
└── .gitignore                     # Updated (excludes large files)
```

---

**Happy Training! 🚀**

For questions or feedback, please open a GitHub issue.

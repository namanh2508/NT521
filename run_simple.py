"""
Simplified version of run.py for training ExploitGen from scratch
Requirements:
1. Run data/preprocess.py first to generate train/dev/test CSV files
2. Make sure you have data/assembly/train.csv and data/assembly/test.csv
3. (Optional) Set USE_DAPT=True if you have DAPT pretrained models
"""

from model import CodeBert_Seq2Seq
from utils import set_seed
import os

set_seed()

# ============================================================
# CONFIGURATION - CẤU HÌNH MÔ HÌNH
# ============================================================

# Chọn ngôn ngữ
LANGUAGE = 'assembly'  # Options: 'assembly', 'python'
task_name = 'exploitgen_training'

# ============================================================
# MODEL SELECTION - CHỌN STAGE TRAINING
# ============================================================
# Luồng training đầy đủ theo paper:
# Stage 1: DAPT (Domain-Adaptive PT) trên SPOC → PseudoCodeBERT
# Stage 2: TAPT (Task-Adaptive PT) trên Python/Assembly → FG-CodeBERT
# Stage 3: Train Dual Encoders từ FG-CodeBERT → 2 Encoders riêng
# Stage 4: Dual Encoder Fusion → ExploitGen Final

# CHỌN STAGE MUỐN TRAIN:
TRAINING_STAGE = 'final_fusion'  # Options: 'vanilla', 'tapt', 'dual_encoder', 'final_fusion'

# ============================================================
# STAGE 1: DAPT - PseudoCodeBERT [ĐÃ CÓ TRÊN DRIVE]
# ============================================================
# Model đã train trên SPOC dataset (8.4M samples)
STAGE1_DAPT = {
    'model': 'models/dapt-model',  # PseudoCodeBERT từ Drive
}

# ============================================================
# STAGE 2: TAPT - FG-CodeBERT [TRAIN BẰNG run_simple.py]
# ============================================================
# Train PseudoCodeBERT tiếp trên Python/Assembly dataset
# Input: PseudoCodeBERT từ Stage 1
# Output: FG-CodeBERT (saved vào output/)
STAGE2_TAPT = {
    'input_model': 'models/dapt-model',  # PseudoCodeBERT
    'output_dir': 'output/tapt',          # FG-CodeBERT sẽ lưu ở đây
}

# ============================================================
# STAGE 3: DUAL ENCODERS [ĐÃ CÓ TRÊN DRIVE]
# ============================================================
# 2 encoders đã train riêng từ FG-CodeBERT:
# - Raw encoder: train trên (raw NL, code) pairs
# - Template encoder: train trên (template, code) pairs
STAGE3_ENCODERS = {
    'raw_encoder': 'models/stage1-raw-encoder',          # Từ Drive
    'temp_encoder': 'models/stage1-template-encoder',    # Từ Drive (fix tên)
}

# ============================================================
# STAGE 4: EXPLOITGEN FINAL [TRAIN BẰNG run_simple.py]
# ============================================================
# Training dual encoder fusion với 2 encoders từ Stage 3
# Input: 2 encoders từ Stage 3 (hỗ trợ cả .safetensors và .bin)
# Output: ExploitGen final model
STAGE4_FINAL = {
    'raw_encoder': 'models/stage1-raw-encoder',    # Có model.safetensors
    'temp_encoder': 'models/stage1-temp-encoder',  # Có model.safetensors
    'checkpoint': None,  # Hoặc path tới checkpoint để continue training
}

# ============================================================
# VANILLA CODEBERT (Baseline - Không training gì)
# ============================================================
VANILLA_CODEBERT = 'microsoft/codebert-base'

# Data paths (relative to project root)
data_dir = f'data/{LANGUAGE}'
train_file = os.path.join(data_dir, 'train.csv')
dev_file = os.path.join(data_dir, 'dev.csv')
test_file = os.path.join(data_dir, 'test.csv')

# Output directory
output_dir = f'output/{LANGUAGE}/{task_name}'
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# DETERMINE MODEL PATHS BASED ON TRAINING STAGE
# ============================================================
if TRAINING_STAGE == 'vanilla':
    # Option 1: Vanilla CodeBERT (baseline - không training gì)
    raw_encoder_path = VANILLA_CODEBERT
    temp_encoder_path = VANILLA_CODEBERT
    checkpoint_path = None
    model_type_str = "Vanilla CodeBERT (Baseline)"
    stage_info = "Baseline - Dùng CodeBERT gốc, không qua DAPT/TAPT"
    
elif TRAINING_STAGE == 'tapt':
    # Option 2: STAGE 2 - TAPT Training
    # Train PseudoCodeBERT tiếp trên Python/Assembly
    raw_encoder_path = STAGE2_TAPT['input_model']  # PseudoCodeBERT
    temp_encoder_path = STAGE2_TAPT['input_model']  # Cùng model
    checkpoint_path = None
    output_dir = STAGE2_TAPT['output_dir']
    model_type_str = "Stage 2: TAPT (Task-Adaptive Pre-Training)"
    stage_info = "Train PseudoCodeBERT trên Python/Assembly → FG-CodeBERT"
    
    # Validate DAPT model exists
    if not os.path.exists(raw_encoder_path):
        print(f"\n❌ ERROR: PseudoCodeBERT not found at: {raw_encoder_path}")
        print("Please download DAPT model from Drive or use TRAINING_STAGE='vanilla'")
        exit(1)
        
elif TRAINING_STAGE == 'dual_encoder':
    # Option 3: STAGE 3 - Train Dual Encoders
    # Đã có sẵn trên Drive, không cần train
    print("\n⚠️  Stage 3 (Dual Encoders) đã được train bởi tác giả!")
    print("Models đã có sẵn:")
    print(f"  - {STAGE3_ENCODERS['raw_encoder']}")
    print(f"  - {STAGE3_ENCODERS['temp_encoder']}")
    print("\nBạn nên chọn TRAINING_STAGE='final_fusion' để train Stage 4")
    exit(0)
    
elif TRAINING_STAGE == 'final_fusion':
    # Option 4: STAGE 4 - Final ExploitGen với Dual Encoder Fusion
    raw_encoder_path = STAGE4_FINAL['raw_encoder']
    temp_encoder_path = STAGE4_FINAL['temp_encoder']
    checkpoint_path = STAGE4_FINAL['checkpoint']
    model_type_str = "Stage 4: ExploitGen Final (Dual Encoder Fusion)"
    stage_info = "Train fusion của 2 encoders → ExploitGen final model"
    
    # Validate dual encoders exist
    if not os.path.exists(raw_encoder_path):
        print(f"\n❌ ERROR: Raw encoder not found at: {raw_encoder_path}")
        print("Please download Stage 3 models from Drive")
        exit(1)
    if not os.path.exists(temp_encoder_path):
        print(f"\n❌ ERROR: Template encoder not found at: {temp_encoder_path}")
        print("Please download Stage 3 models from Drive")
        exit(1)
    
    if checkpoint_path and not os.path.exists(checkpoint_path):
        print(f"\n⚠️  WARNING: Checkpoint not found at: {checkpoint_path}")
        print("Will train from Stage 3 encoders without checkpoint")
        checkpoint_path = None
        
else:
    print(f"\n❌ ERROR: Invalid TRAINING_STAGE: {TRAINING_STAGE}")
    print("Valid options: 'vanilla', 'tapt', 'dual_encoder', 'final_fusion'")
    exit(1)

# ============================================================
# PRINT CONFIGURATION
# ============================================================
print("=" * 70)
print("📋 TRAINING CONFIGURATION")
print("=" * 70)
print(f"  Language:         {LANGUAGE}")
print(f"  Training Stage:   {TRAINING_STAGE}")
print(f"  Model Type:       {model_type_str}")
print(f"  Stage Info:       {stage_info}")
print(f"  Raw Encoder:      {raw_encoder_path}")
print(f"  Template Encoder: {temp_encoder_path}")
if checkpoint_path:
    print(f"  Checkpoint:       {checkpoint_path}")
print(f"  Train file:       {train_file}")
print(f"  Dev file:         {dev_file}")
print(f"  Test file:        {test_file}")
print(f"  Output dir:       {output_dir}")
print("=" * 70)

# Check if data files exist
if not os.path.exists(train_file):
    print(f"\n❌ ERROR: Training file not found: {train_file}")
    print(f"Please run 'python data/preprocess.py' first to generate the data files.")
    exit(1)

# Step 1: Initialize model with pretrained weights
print("\n" + "="*60)
if TRAINING_STAGE == 'vanilla':
    print("STEP 1: Initializing Vanilla CodeBERT")
    print("        (Baseline - no pre-training)")
elif TRAINING_STAGE == 'tapt':
    print("STEP 1: Initializing Stage 2 - TAPT")
    print("        (Train PseudoCodeBERT on Python/Assembly)")
elif TRAINING_STAGE == 'final_fusion':
    print("STEP 1: Initializing Stage 4 - Final Fusion")
    print("        (Train dual encoder fusion)")
print("="*60)

model = CodeBert_Seq2Seq(
    # Encoder paths (DAPT models hoặc vanilla CodeBERT)
    raw_path=raw_encoder_path,      # Encoder cho Raw NL input
    ip_path=temp_encoder_path,      # Encoder cho Template input
    
    # Model configuration
    decoder_layers=6,
    fix_encoder=False,  # Allow encoder fine-tuning
    beam_size=10, # ( paper used 10 )
    max_source_length=64,
    max_target_length=64,
    
    # Pretrained checkpoint (nếu có)
    load_model_path=checkpoint_path,
    
    # Model features
    layer_attention=True,
    l2_norm=True,
    fusion=True
)

if TRAINING_STAGE == 'vanilla':
    print("\n✅ Model initialized with vanilla CodeBERT!")
    print("   ⚠️  Note: Baseline only - no DAPT/TAPT")
    print("   📊 Expected: Lower performance than other stages")
    
elif TRAINING_STAGE == 'tapt':
    print("\n✅ Model initialized with PseudoCodeBERT (from DAPT)!")
    print("   📌 Training Stage 2: TAPT on Python/Assembly")
    print("   🎯 Output: FG-CodeBERT (Task-adapted model)")
    print(f"   💾 Will save to: {output_dir}")
    
elif TRAINING_STAGE == 'final_fusion':
    print("\n✅ Model initialized with Dual Encoders (from Stage 3)!")
    print("   📌 Training Stage 4: Dual Encoder Fusion")
    print("   🎯 Output: ExploitGen Final (Paper results)")
    if checkpoint_path:
        print("   💾 Continuing from checkpoint")
    else:
        print("   💾 Training from scratch with dual encoders")

# Step 2: Train the model
print("\n" + "="*60)
print("STEP 2: Training model")
print("="*60)

model.train(
    train_filename=train_file,
    train_batch_size=32,
    num_train_epochs=30,   
    learning_rate=4e-5,   
    
    # Validation during training
    do_eval=True,
    dev_filename=dev_file,
    eval_batch_size=64,
    
    # Save checkpoints here
    output_dir=output_dir
)

print(f"\n✅ Training completed! Model saved to: {output_dir}")

# Step 3: Test the model
print("\n" + "="*60)
print("STEP 3: Testing model on test set")
print("="*60)

# Load the best checkpoint
best_model_path = os.path.join(output_dir, 'checkpoint-best-rouge', 'pytorch_model.bin')

if not os.path.exists(best_model_path):
    print(f"⚠️ WARNING: Best model not found at {best_model_path}")
    print("Using the last trained model instead...")
    best_model_path = None

# Reinitialize model with trained weights
model = CodeBert_Seq2Seq(
    raw_path=raw_encoder_path,     
    ip_path=temp_encoder_path,
    decoder_layers=6,
    fix_encoder=False,
    beam_size=10, # ( paper used 10 )
    max_source_length=64,
    max_target_length=64,
    load_model_path=best_model_path,
    layer_attention=True,
    l2_norm=True,
    fusion=True
)

# Run test
test_output_dir = f'test_output/{LANGUAGE}/{task_name}'
model.test(
    test_filename=test_file,
    test_batch_size=16,
    output_dir=test_output_dir
)

print(f"\n✅ Testing completed! Results saved to: {test_output_dir}")

# Step 4: Example inference
print("\n" + "="*60)
print("STEP 4: Example inference")
print("="*60)

if LANGUAGE == 'assembly':
    example_input = "get the hexadecimal value of var0 and reverse its order then store the value in var1"
    example_template = "get hexadecimal value of var0 and reverse its order then store value in var1"
else:
    example_input = "create a list comprehension to generate a list of squares of numbers from 0 to 9"
    example_template = "create list comprehension to generate list of squares of numbers from var0 to var1"

print(f"Input: {example_input}")
print(f"Template: {example_template}")

try:
    result = model.predict(source=example_input, similarity=example_template)
    print(f"Generated code: {result}")
except Exception as e:
    print(f"⚠️ Inference failed: {e}")

print("\n" + "="*60)
print("All steps completed!")
print("="*60)




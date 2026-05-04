# AWS Free Tier Training Guide for Deepfake Verifier

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [AWS Setup](#aws-setup)
3. [EC2 Instance Configuration](#ec2-instance-configuration)
4. [Environment Setup](#environment-setup)
5. [Dataset Preparation](#dataset-preparation)
6. [Training Execution](#training-execution)
7. [Model Download](#model-download)
8. [Troubleshooting](#troubleshooting)
9. [Cost Monitoring](#cost-monitoring)

---

## Prerequisites

✅ **Required**:

- AWS Account (free tier eligible)
- Local machine with SSH client (Windows PowerShell / Mac Terminal / Linux)
- GitHub repository access
- Internet connection for downloads

✅ **Skills**:

- Basic terminal/command-line usage
- SSH knowledge (basics)

---

## AWS Setup

### Step 1: Create AWS Account

1. Visit [aws.amazon.com](https://aws.amazon.com)
2. Click **"Create AWS Account"**
3. Provide email, password, and payment method
4. Verify email and phone
5. Choose **Free Plan**

### Step 2: Create IAM User (Security Best Practice)

1. AWS Console → **IAM Dashboard**
2. **Users** → **Create User**
3. Username: `deepfake-training`
4. Attach Policy: **AmazonEC2FullAccess** + **AmazonS3FullAccess**
5. Create **Access Key** and download CSV (save securely)

### Step 3: Configure AWS CLI (Optional but Recommended)

```powershell
# Install AWS CLI on Windows
choco install awscli
# or download from: https://aws.amazon.com/cli/

# Configure credentials
aws configure
# Enter Access Key ID
# Enter Secret Access Key
# Default region: us-east-1
# Default output format: json
```

---

## EC2 Instance Configuration

### Step 1: Launch EC2 Instance

1. AWS Console → **EC2**
2. **Instances** → **Launch Instance**

### Step 2: Select AMI (Amazon Machine Image)

- **Image**: Ubuntu Server 22.04 LTS (free tier eligible)
- **Architecture**: 64-bit (x86)

### Step 3: Choose Instance Type

| Type        | vCPU | Memory | Cost/Month | Notes                  |
| ----------- | ---- | ------ | ---------- | ---------------------- |
| `t3.micro`  | 1    | 1 GB   | FREE ✅    | Very slow for training |
| `t3.small`  | 2    | 2 GB   | FREE ✅    | Recommended minimum    |
| `t3.medium` | 2    | 4 GB   | $0.042/hr  | Better performance     |

**Recommendation**: Start with `t3.small` (free)

### Step 4: Configure Instance Details

- **Number of instances**: 1
- **Network**: Default VPC
- **Auto-assign Public IP**: Enable
- **IAM Role**: None (unless using S3)

### Step 5: Add Storage

- **Size**: 30 GB (free tier limit)
- **Volume Type**: gp2 (General Purpose)
- **Delete on Termination**: Yes

### Step 6: Add Tags (Optional)

```
Key: Name
Value: deepfake-training
```

### Step 7: Security Group

**Create New Security Group**: `deepfake-sg`

- **SSH** (22): Source = Your IP or 0.0.0.0/0
- **HTTPS** (443): 0.0.0.0/0
- **HTTP** (80): 0.0.0.0/0 (for downloads)

### Step 8: Review & Launch

1. Click **Launch**
2. **Create New Key Pair**: `deepfake-verifier`
3. Download `.pem` file → Save to: `C:\Users\YourUser\.ssh\`
4. Change permissions: `chmod 400 deepfake-verifier.pem`
5. **Launch Instance** ✅

### Step 9: Obtain Public IP

1. EC2 Dashboard → Your instance
2. Copy **Public IPv4 Address** (e.g., `54.123.45.67`)

---

## Environment Setup

### Step 1: SSH into Instance (Windows PowerShell)

```powershell
# Set variables
$pemPath = "$env:USERPROFILE\.ssh\deepfake-verifier.pem"
$publicIP = "54.123.45.67"  # Replace with your IP

# Connect
ssh -i $pemPath ubuntu@$publicIP
```

### Step 2: Update System

```bash
sudo apt update
sudo apt upgrade -y
```

### Step 3: Install Python Dependencies

```bash
sudo apt install -y \
  python3.10 \
  python3-pip \
  python3-venv \
  git \
  curl \
  wget \
  ffmpeg
```

### Step 4: Clone Repository

```bash
cd ~ && git clone https://github.com/Ansh28104/Deepfake-Verification.git
cd Deepfake-Verification
```

### Step 5: Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 6: Install Python Packages

```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements (CPU-optimized PyTorch)
pip install -r requirements.txt

# Install CPU-only PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Step 7: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CPU: {torch.cpu.is_available()}')"
```

---

## Dataset Preparation

### Option A: Use Existing Dataset Folder

```bash
# Check available datasets
ls -la dataset/

# Copy local dataset to EC2 (from your local machine)
scp -i $pemPath -r "D:\path\to\your\dataset" ubuntu@$publicIP:~/Deepfake-Verification/dataset/
```

### Option B: Download Dataset on EC2

```bash
# Create dataset directory
mkdir -p dataset/training-data

# Example: Download sample data from Hugging Face
cd dataset/training-data
# Add commands to download your dataset here
```

### Option C: Prepare Minimal Test Dataset

```bash
# Create test structure for quick validation
mkdir -p dataset/test-data/{real,fake}
# Add sample video files (at least 2-3 per class)
```

### Dataset Structure Requirement

```
dataset/
├── faceforensics/
│   ├── real/
│   │   └── *.mp4
│   └── fake/
│       └── *.mp4
│
├── Celeb-DF/
│   ├── Celeb-real/
│   │   └── *.mp4
│   ├── YouTube-real/
│   │   └── *.mp4
│   └── Celeb-synthesis/
│       └── *.mp4
```

---

## Training Execution

### Pre-Training Checklist

- [ ] SSH connected to EC2
- [ ] Virtual environment activated (`source venv/bin/activate`)
- [ ] Dataset present in `dataset/` folder
- [ ] Enough disk space: `df -h`
- [ ] Monitor CPU: `top` (or `htop`)

### Training Commands

#### 1. **Light Model (Faster)**

```bash
cd ~/Deepfake-Verification

# Quick test (3 epochs, batch size 2)
python scripts/train_finetune.py \
  --mode light \
  --epochs 3 \
  --batch-size 2 \
  --data-root dataset/faceforensics
```

#### 2. **Heavy Model (More Accurate)**

```bash
python scripts/train_finetune.py \
  --mode heavy \
  --epochs 2 \
  --batch-size 1 \
  --data-root dataset/faceforensics
```

#### 3. **Multi-Dataset Training**

```bash
python scripts/train_finetune.py \
  --mode light \
  --epochs 5 \
  --batch-size 2 \
  --data-root dataset/faceforensics \
  --data-root dataset/Celeb-DF
```

#### 4. **With Checkpoint Quality Gates**

```bash
python scripts/train_finetune.py \
  --mode light \
  --epochs 5 \
  --batch-size 2 \
  --data-root dataset/faceforensics \
  --checkpoint-min-val-acc 0.75 \
  --checkpoint-min-macro-f1 0.70
```

### Expected Training Times (t3.small CPU)

| Model | Epochs | Batch Size | Approx. Time |
| ----- | ------ | ---------- | ------------ |
| Light | 3      | 2          | 4-6 hours    |
| Heavy | 2      | 1          | 6-8 hours    |

### Monitor Training

```bash
# SSH in another terminal
ssh -i $pemPath ubuntu@$publicIP

# Monitor system resources
htop
# or
top
```

---

## Model Download

### Download Trained Models to Local Machine

```powershell
# Windows PowerShell - Download models
$pemPath = "$env:USERPROFILE\.ssh\deepfake-verifier.pem"
$publicIP = "54.123.45.67"
$localPath = "$env:USERPROFILE\Downloads\deepfake-models"

# Create local directory
mkdir -Force $localPath

# Download .pth files
scp -i $pemPath ubuntu@${publicIP}:~/Deepfake-Verification/models/*.pth $localPath\

# Download metadata
scp -i $pemPath ubuntu@${publicIP}:~/Deepfake-Verification/models/*.meta.json $localPath\

# List downloaded files
Get-ChildItem $localPath
```

### Verify Downloaded Models

```bash
# From PowerShell
cd $localPath
dir

# Expected files:
# - efficientnet_b4_finetuned.pth
# - efficientnet_b4_finetuned.meta.json
# - vit_b16_finetuned.pth
# - vit_b16_finetuned.meta.json
```

---

## Troubleshooting

### Issue: "Connection Refused" when SSH

**Solution**:

```powershell
# 1. Check security group allows SSH
# 2. Verify instance is running
# 3. Wait 2-3 minutes after launch
# 4. Try with longer timeout:
ssh -i $pemPath -o ConnectTimeout=10 ubuntu@$publicIP
```

### Issue: Out of Disk Space

**Solution**:

```bash
# Check disk usage
df -h

# Delete old training logs
rm -rf logs/

# Clear pip cache
pip cache purge
```

### Issue: Out of Memory During Training

**Solution**:

```bash
# Reduce batch size
python scripts/train_finetune.py --mode light --batch-size 1 --epochs 3

# Or use t3.medium instance (more memory)
```

### Issue: Slow Training (CPU Bottleneck)

**Expected**: CPU training is 10-50x slower than GPU

- Use smaller dataset for testing
- Reduce epoch count
- Consider AWS Spot Instances with GPU (see Advanced section)

### Issue: Dataset Not Found

```bash
# Verify dataset exists
find dataset/ -name "*.mp4" | head -20

# Check file structure
tree dataset/ -L 3
```

### Issue: Permission Denied on .pem File

```powershell
# Windows - Fix permissions
icacls "C:\Users\YourUser\.ssh\deepfake-verifier.pem" /reset
icacls "C:\Users\YourUser\.ssh\deepfake-verifier.pem" /grant:r "%username%:F"
```

---

## Cost Monitoring

### Free Tier Usage

✅ **Free**:

- EC2 t3.small/micro: 750 hours/month
- 30GB EBS storage
- 1GB data transfer out/month

❌ **Paid (Avoid)**:

- GPU instances (ml.p3.2xlarge, g3, p2, p3)
- Training >750 hours
- Data transfer >1GB
- Elastic IPs (if not used)

### Monitor Costs

1. AWS Console → **Billing & Cost Management**
2. Click **Cost Explorer**
3. Set date range to current month
4. Watch for unexpected charges

### Stop Instance (Pause Training)

```powershell
# From AWS Console
# 1. EC2 → Instances
# 2. Right-click instance
# 3. Instance State → Stop
# 4. Charges paused (but storage still billed)
```

### Terminate Instance (Delete Everything)

```powershell
# WARNING: This deletes all data
# 1. EC2 → Instances
# 2. Right-click instance
# 3. Instance State → Terminate
# 4. Confirm termination
```

---

## Advanced Tips

### Use tmux for Long-Running Sessions

```bash
# Install tmux
sudo apt install -y tmux

# Start session
tmux new-session -d -s training

# Run training in detached session
tmux send-keys -t training "cd ~/Deepfake-Verification && source venv/bin/activate && python scripts/train_finetune.py --mode light --epochs 5" Enter

# Reconnect later
tmux attach -t training
```

### Upload Results to S3

```bash
# Create S3 bucket (free tier: 5GB storage)
aws s3 mb s3://deepfake-verifier-models

# Upload models after training
aws s3 cp ~/Deepfake-Verification/models/ s3://deepfake-verifier-models/ --recursive
```

### Use Spot Instances (Advanced - Up to 90% Cheaper)

Requires more complex setup but can add GPU for ~$0.30/hour instead of $3.06/hour

---

## Quick Command Reference

```bash
# SSH into instance
ssh -i ~/.ssh/deepfake-verifier.pem ubuntu@<PUBLIC_IP>

# Activate environment
source venv/bin/activate

# Train light model
python scripts/train_finetune.py --mode light --epochs 3 --batch-size 2

# Train heavy model
python scripts/train_finetune.py --mode heavy --epochs 2 --batch-size 1

# Verify models
python scripts/verify_checkpoints.py

# Download models (from local machine)
scp -i ~/.ssh/deepfake-verifier.pem ubuntu@<PUBLIC_IP>:~/Deepfake-Verification/models/*.pth ~/Downloads/
```

---

## Support & Resources

- **AWS Documentation**: https://docs.aws.amazon.com/
- **PyTorch Documentation**: https://pytorch.org/docs/
- **SSH Troubleshooting**: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AccessingInstances.html
- **Free Tier Details**: https://aws.amazon.com/free/

---

**Last Updated**: May 5, 2026

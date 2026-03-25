#!/bin/bash
set -e  # stop on any error

# ── Colors for output ─────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# ── Config ────────────────────────────────────────────────────────
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/venv"
DATASET_DIR="$PROJECT_DIR/dataset"
LOG_DIR="$PROJECT_DIR/logs"

# ── Helpers ───────────────────────────────────────────────────────
log()     { echo -e "${CYAN}[$(date '+%H:%M:%S')]${NC} $1"; }
success() { echo -e "${GREEN}[$(date '+%H:%M:%S')] ✅ $1${NC}"; }
warn()    { echo -e "${YELLOW}[$(date '+%H:%M:%S')] ⚠️  $1${NC}"; }
error()   { echo -e "${RED}[$(date '+%H:%M:%S')] ❌ $1${NC}"; exit 1; }
section() { echo -e "\n${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
            echo -e "${BLUE}  $1${NC}"
            echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}\n"; }

# ── Parse arguments ───────────────────────────────────────────────
SKIP_DOWNLOAD=0
SKIP_TOKENIZE=0
SKIP_TRAIN=0
SKIP_EVAL=0
SKIP_EXPORT=0
RESUME=0

usage() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --skip-download    Skip dataset download/build"
    echo "  --skip-tokenize    Skip tokenization"
    echo "  --skip-train       Skip training"
    echo "  --skip-eval        Skip evaluation"
    echo "  --skip-export      Skip export"
    echo "  --resume           Resume training from checkpoint"
    echo "  --help             Show this help"
    echo ""
    echo "Examples:"
    echo "  ./run_pipeline.sh                                      # full pipeline"
    echo "  ./run_pipeline.sh --resume                             # resume training"
    echo "  ./run_pipeline.sh --skip-download                      # skip download only"
    echo "  ./run_pipeline.sh --skip-download --skip-tokenize      # train only"
    echo "  ./run_pipeline.sh --skip-download --skip-train         # tokenize only"
    exit 0
}

for arg in "$@"; do
    case $arg in
        --skip-download) SKIP_DOWNLOAD=1 ;;
        --skip-tokenize) SKIP_TOKENIZE=1 ;;
        --skip-train)    SKIP_TRAIN=1 ;;
        --skip-eval)     SKIP_EVAL=1 ;;
        --skip-export)   SKIP_EXPORT=1 ;;
        --resume)        RESUME=1 ;;
        --help)          usage ;;
        *) warn "Unknown option: $arg" ;;
    esac
done

# ─────────────────────────────────────────────────────────────────
section "🚀 FrenchLitGPT — Full Pipeline"
log "Project dir : $PROJECT_DIR"
log "Started at  : $(date)"

# ── Step 0: Environment setup ─────────────────────────────────────
section "Step 0 — Environment"

# Check Python
if ! command -v python3 &>/dev/null; then
    error "python3 not found. Install it with: sudo apt install python3"
fi
log "Python: $(python3 --version)"

# Create venv if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    log "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
    success "venv created at $VENV_DIR"
else
    log "venv found at $VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"
success "venv activated — $(which python3)"

# Set CPU thread vars optimized for i7-6600U (2 physical cores)
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
log "OMP_NUM_THREADS=$OMP_NUM_THREADS"
log "MKL_NUM_THREADS=$MKL_NUM_THREADS"

# Install dependencies — timeout guard so a slow pip does not crash the run
log "Checking dependencies..."
pip install --quiet --timeout 60 --upgrade pip 2>/dev/null || \
    warn "pip upgrade timed out — continuing with existing version"
pip install --quiet --timeout 60 numpy torch requests datasets pandas pyarrow 2>/dev/null || \
    warn "pip install had issues — deps likely already installed, continuing"

success "Dependencies ready"

# Create required dirs
mkdir -p "$LOG_DIR"
mkdir -p "$DATASET_DIR/data"
mkdir -p "$DATASET_DIR/french_corpus"

# ── Step 1: Download / Build datasets ────────────────────────────
section "Step 1 — Dataset Download"

if [ $SKIP_DOWNLOAD -eq 1 ]; then
    warn "Skipping download (--skip-download)"
else
    # Find builder script — check several locations
    BUILDER=""
    for candidate in \
        "$PROJECT_DIR/dataset/build_corpus_local.py" \
        "$PROJECT_DIR/dataset/build_corpus.py" \
        "$PROJECT_DIR/build_corpus_local.py" \
        "$PROJECT_DIR/build_corpus.py"; do
        if [ -f "$candidate" ]; then
            BUILDER="$candidate"
            break
        fi
    done

    if [ -z "$BUILDER" ]; then
        warn "No corpus builder script found — skipping download"
        warn "Expected: dataset/build_corpus.py or dataset/build_corpus_local.py"
        SKIP_DOWNLOAD=1
    else
        log "Builder : $BUILDER"
        COMBINED="$DATASET_DIR/french_corpus/french_literature_combined.txt"

        if [ -f "$COMBINED" ]; then
            warn "Corpus already exists: $COMBINED ($(du -sh $COMBINED | cut -f1))"
            read -p "  Re-build? (y/N): " confirm
            if [[ "$confirm" =~ ^[Yy]$ ]]; then
                log "Re-building corpus..."
                python3 "$BUILDER" 2>&1 | tee "$LOG_DIR/download.log"
            else
                log "Using existing corpus"
            fi
        else
            log "Building corpus..."
            python3 "$BUILDER" 2>&1 | tee "$LOG_DIR/download.log"
        fi
        success "Download/build complete"
    fi
fi

# ── Step 2: Tokenization ──────────────────────────────────────────
section "Step 2 — Tokenization"

if [ $SKIP_TOKENIZE -eq 1 ]; then
    warn "Skipping tokenization (--skip-tokenize)"
else
    # Verify tokenizer script exists
    TOKENIZER="$PROJECT_DIR/dataset/tokenize_corpus.py"
    if [ ! -f "$TOKENIZER" ]; then
        error "Tokenizer not found at $TOKENIZER — please copy tokenize_corpus.py to dataset/"
    fi

    # Smart corpus detection — priority order, best/largest first
    CORPUS_PATH=""
    for candidate in \
        "$DATASET_DIR/french_corpus/french_literature_combined.txt" \
        "$DATASET_DIR/french_corpus/literature.txt" \
        "$DATASET_DIR/french_corpus/gutenberg_fr.txt" \
        "$DATASET_DIR/tinymoliere.txt"; do
        if [ -f "$candidate" ]; then
            CORPUS_PATH="$candidate"
            break
        fi
    done

    if [ -z "$CORPUS_PATH" ]; then
        error "No corpus found. Checked: french_literature_combined.txt, literature.txt, gutenberg_fr.txt, tinymoliere.txt"
    fi

    CORPUS_SIZE=$(du -sh "$CORPUS_PATH" | cut -f1)
    log "Corpus     : $CORPUS_PATH"
    log "Corpus size: $CORPUS_SIZE"

    python3 "$TOKENIZER" \
        "$CORPUS_PATH" \
        "$DATASET_DIR/data" \
        2>&1 | tee "$LOG_DIR/tokenize.log"

    success "Tokenization complete"
fi

# Verify token files exist
if [ ! -f "$DATASET_DIR/data/train.bin" ]; then
    error "train.bin not found — tokenization may have failed. Check logs/tokenize.log"
fi
TRAIN_SIZE=$(du -sh "$DATASET_DIR/data/train.bin" | cut -f1)
VAL_SIZE=$(du -sh "$DATASET_DIR/data/val.bin" | cut -f1)
VOCAB_SIZE=$(python3 -c \
    "import json; d=json.load(open('$DATASET_DIR/data/vocab.json')); print(d['vocab_size'])" \
    2>/dev/null || echo "?")
log "train.bin  : $TRAIN_SIZE"
log "val.bin    : $VAL_SIZE"
log "vocab size : $VOCAB_SIZE unique characters"

# ── Step 3: Training ──────────────────────────────────────────────
section "Step 3 — Training"

if [ $SKIP_TRAIN -eq 1 ]; then
    warn "Skipping training (--skip-train)"
else
    if [ ! -f "$PROJECT_DIR/train.py" ]; then
        error "train.py not found at $PROJECT_DIR/train.py"
    fi

    if [ $RESUME -eq 1 ]; then
        log "Resuming training from checkpoint..."
    else
        log "Starting training from scratch..."
        if [ -f "$PROJECT_DIR/checkpoints/best.pt" ]; then
            warn "Existing checkpoint found at checkpoints/best.pt"
            read -p "  Overwrite and train from scratch? (y/N): " confirm
            if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
                warn "Tip: use --resume to continue from checkpoint"
                error "Aborted to protect existing checkpoint"
            fi
        fi
    fi

    mkdir -p "$PROJECT_DIR/checkpoints"
    log "Training log → $LOG_DIR/train.log"
    log "Watch live  → tail -f $LOG_DIR/train.log"
    echo ""

    python3 -u "$PROJECT_DIR/train.py" \
        2>&1 | tee "$LOG_DIR/train.log"

    success "Training complete"
fi

# Verify checkpoint
if [ ! -f "$PROJECT_DIR/checkpoints/best.pt" ]; then
    error "No checkpoint found — training may have failed. Check logs/train.log"
fi
CKPT_SIZE=$(du -sh "$PROJECT_DIR/checkpoints/best.pt" | cut -f1)
log "Checkpoint : $PROJECT_DIR/checkpoints/best.pt ($CKPT_SIZE)"

# ── Step 4: Evaluation ────────────────────────────────────────────
section "Step 4 — Evaluation"

if [ $SKIP_EVAL -eq 1 ]; then
    warn "Skipping evaluation (--skip-eval)"
else
    if [ ! -f "$PROJECT_DIR/evaluate.py" ]; then
        warn "evaluate.py not found — skipping evaluation"
    else
        log "Running evaluation..."
        python3 "$PROJECT_DIR/evaluate.py" \
            2>&1 | tee "$LOG_DIR/eval.log"
        success "Evaluation complete"
    fi
fi

# ── Step 5: Export ────────────────────────────────────────────────
section "Step 5 — Export"

if [ $SKIP_EXPORT -eq 1 ]; then
    warn "Skipping export (--skip-export)"
else
    if [ ! -f "$PROJECT_DIR/export.py" ]; then
        warn "export.py not found — skipping export"
    else
        log "Exporting model..."
        mkdir -p "$PROJECT_DIR/export"
        python3 "$PROJECT_DIR/export.py" \
            2>&1 | tee "$LOG_DIR/export.log"
        success "Export complete"
    fi
fi

# ── Done ──────────────────────────────────────────────────────────
section "🎉 Pipeline Complete"

echo -e "${GREEN}"
echo "  Logs:"
for f in "$LOG_DIR"/*.log; do
    [ -f "$f" ] && echo "    $f  ($(du -sh $f | cut -f1))"
done
echo ""
echo "  Checkpoints:"
for f in "$PROJECT_DIR/checkpoints"/*.pt; do
    [ -f "$f" ] && echo "    $f  ($(du -sh $f | cut -f1))"
done
echo ""
echo "  Exported model:"
if [ -d "$PROJECT_DIR/export" ]; then
    for f in "$PROJECT_DIR/export"/*; do
        [ -f "$f" ] && echo "    $f  ($(du -sh $f | cut -f1))"
    done
fi
echo ""
echo "  To generate text:"
echo "    source venv/bin/activate"
echo "    python3 generate.py"
echo -e "${NC}"

log "Finished at : $(date)"

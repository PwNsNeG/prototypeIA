# 1. Go to your project root (one level up from dataset/)
cd ~/github/prototypeIA
# 2. Create a virtual environment
python3 -m venv venv
# 3. Activate it
source venv/bin/activate
# 4. You should now see (venv) at the start of your prompt
# Install everything you'll need for the full LLM cycle
pip install numpy torch
# 5. Verify
python3 -c "import numpy, torch; print('numpy:', numpy.__version__, '| torch:', torch.__version__)"

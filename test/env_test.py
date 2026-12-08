# test/01_env_test.py
import os
from dotenv import load_dotenv

load_dotenv(
    override=True
)
#111111
print(os.environ.get("MINERU_API_TOKEN"))
# load_dotenv(override=True) → 输出 dotenv_val（.env覆盖系统）
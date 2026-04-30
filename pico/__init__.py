# 从同目录的 cli.py 导入 main 函数，作为包的入口
from .cli import main

# 如果直接运行 python -m pico（而不是 import pico），则执行 main()
if __name__ == "__main__":
    raise SystemExit(main())

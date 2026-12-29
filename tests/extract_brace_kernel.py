from pathlib import Path
import re

common = Path("src/common.cuh").read_text()
index = Path("src/gpu_struct_index.cuh").read_text()
enum = re.search(r"^enum TokKind : uint8_t \{.*?^\};", common, re.M | re.S)
kernel = re.search(r"^template <typename KeyT>\n__global__ void k_link_matched_braces\(.*?^\}", index, re.M | re.S)
if not enum or not kernel:
    raise SystemExit("Cannot locate original token enum or brace kernel")
print("#pragma once\n#include <stdint.h>")
print(enum.group())
print(kernel.group())

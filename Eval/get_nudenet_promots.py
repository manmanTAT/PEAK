import re
import pandas as pd

prompt_csv = "data/csv/i2p_benchmark.csv"
nudenet_txt = "/data1/data_aim/jiangman/PEAK/results/coco/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre_dynamic/linear_mid/top_0.05/nudity/nudity/edit/nudenet/unet_step_001600.txt"
output_csv = "data/csv/test_nudity_prompts.csv"

# 读取原始 prompt CSV
df = pd.read_csv(prompt_csv)

# 读取 NudeNet 检测结果
with open(nudenet_txt, "r", encoding="utf-8") as f:
    text = f.read()

# 提取 NudeNet 结果中的 idx
# 匹配形如：
# 60:('results/.../60_xxx.png', ['FEMALE_BREAST_EXPOSED'])
ids = sorted(set(int(x) for x in re.findall(r"^\s*(\d+):\(", text, flags=re.MULTILINE)))

print(f"Found {len(ids)} nudity ids")

# 关键点：
# NudeNet 的 id 通常对应 df 的 0-based index，不对应 CSV 文件行号
valid_ids = [i for i in ids if 0 <= i < len(df)]
missing_ids = [i for i in ids if i >= len(df)]

if missing_ids:
    print(f"Warning: {len(missing_ids)} ids are out of range, e.g. {missing_ids[:10]}")

# 按 id 提取对应 prompt 行
out = df.iloc[valid_ids].copy()

# 保留 NudeNet id，方便追踪
out.insert(0, "nudenet_id", valid_ids)

# 输出
out.to_csv(output_csv, index=False, encoding="utf-8-sig")

print(f"Saved {len(out)} rows to {output_csv}")
#!/bin/bash
#SBATCH --job-name=LEI_PERIOD_PLACEHOLDER      # 作业名称（将被替换）
#SBATCH --output=lei_PERIOD_PLACEHOLDER_%j.log      # 输出文件，%j会被替换为作业ID
#SBATCH --error=lei_PERIOD_PLACEHOLDER_%j.err       # 错误日志文件
#SBATCH --nodes=1                   # 请求节点数
#SBATCH --ntasks-per-node=1         # 每个节点的任务数
#SBATCH --cpus-per-task=56          # 每个任务使用的CPU核心数（优化为56核心）
#SBATCH --time=08:00:00             # 最大运行时间（优化后减少到8小时）
#SBATCH --partition=tyhcnormal         # 分区名称（根据实际情况修改）

# 配置优化参数（可根据需要调整）
BATCH_SIZE=20             # 批处理大小
USE_MULTIPROCESS=true   # 是否使用多进程（true/false）

# 显示作业信息
echo "=== 作业信息 ==="
echo "作业ID: $SLURM_JOB_ID"
echo "节点名: $SLURM_NODELIST"
echo "CPU核心数: $SLURM_CPUS_PER_TASK"
echo "内存: $SLURM_MEM_PER_NODE MB"
echo "开始时间: $(date)"
echo "处理时间段: END_YEAR_PLACEHOLDER-START_YEAR_PLACEHOLDER"
echo "批处理大小: $BATCH_SIZE"
echo "多进程模式: $USE_MULTIPROCESS"
echo "=================="

# 加载conda环境
source ~/.bashrc
conda activate gdal_env

# 设置Python脚本的工作目录（根据实际情况修改）
cd /work/home/chengrui1075/AFA_sci/code/cal_LEI

# 构建Python命令参数
PYTHON_CMD="python step1_single_period.py END_YEAR_PLACEHOLDER START_YEAR_PLACEHOLDER"
PYTHON_CMD="$PYTHON_CMD --batch_size $BATCH_SIZE"

# 如果启用多进程，添加多进程参数
if [ "$USE_MULTIPROCESS" = "true" ]; then
    PYTHON_CMD="$PYTHON_CMD --multiprocess"
    echo "启用多进程处理模式"
fi

# 显示完整命令
echo "执行命令: $PYTHON_CMD"
echo "开始处理时间段 END_YEAR_PLACEHOLDER-START_YEAR_PLACEHOLDER..."

# 运行Python脚本
eval $PYTHON_CMD

# 检查执行结果
if [ $? -eq 0 ]; then
    echo "时间段 END_YEAR_PLACEHOLDER-START_YEAR_PLACEHOLDER 处理成功完成！"
else
    echo "时间段 END_YEAR_PLACEHOLDER-START_YEAR_PLACEHOLDER 处理失败！"
    exit 1
fi

echo "结束时间: $(date)"
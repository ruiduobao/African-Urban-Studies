# 并行化LEI计算系统使用指南

## 📋 概述

本系统将原来的单节点LEI计算任务拆分为多个并行任务，每个时间段在独立的超算节点上运行，大幅提升处理速度。

### 🚀 性能提升
- **原方案**: 单节点顺序处理9个时间段，预计耗时 9 × 单个时间段耗时
- **新方案**: 9个节点并行处理，理论耗时 ≈ 单个时间段耗时
- **加速比**: 约9倍（取决于集群资源可用性）

## 📁 文件结构

```
计算LEI/
├── step1.进行多年的LEI统计_超算.py          # 原始单节点脚本（保留）
├── cal_differ.sh                           # 原始SLURM脚本（保留）
├── step1_single_period.py                  # 新：单时间段处理脚本
├── single_period_job.sh                    # 新：单时间段SLURM模板
├── submit_all_periods.sh                   # 新：批量提交管理脚本
└── README_并行化LEI计算.md                  # 本文档
```

## 🛠️ 使用方法

### 1. 准备工作

确保以下文件和目录存在：
- 城市ID栅格：`/work/home/chengrui1075/AFA_sci/data/城市fid矢量栅格/city_id_raster.tif`
- 建成区数据：`/work/home/chengrui1075/AFA_sci/data/GISA/逐年GISA/`
- 增长数据：`/work/home/chengrui1075/AFA_sci/data/GISA栅格差值数据/`

### 2. 上传文件到超算

将以下文件上传到超算的工作目录：
```bash
/work/home/chengrui1075/AFA_sci/code/
├── step1_single_period.py
├── single_period_job.sh
└── submit_all_periods.sh
```

### 3. 设置执行权限

```bash
cd /work/home/chengrui1075/AFA_sci/code
chmod +x submit_all_periods.sh
chmod +x single_period_job.sh
```

### 4. 批量提交作业

```bash
# 提交所有时间段的作业
./submit_all_periods.sh submit
```

### 5. 监控作业状态

```bash
# 查看详细作业状态
./submit_all_periods.sh status

# 或使用SLURM原生命令
squeue -u $USER
```

### 6. 合并结果

等所有作业完成后，合并结果：
```bash
./submit_all_periods.sh merge
```

## 📊 处理的时间段

系统将并行处理以下9个时间段：
1. 1978-1972
2. 1985-1978
3. 1990-1985
4. 1995-1990
5. 2000-1995
6. 2005-2000
7. 2010-2005
8. 2015-2010
9. 2020-2015

## 🔧 管理命令详解

### 提交作业
```bash
./submit_all_periods.sh submit
```
- 为每个时间段生成独立的SLURM脚本
- 自动提交所有作业到队列
- 记录作业ID到日志文件

### 查看状态
```bash
./submit_all_periods.sh status
```
- 显示每个时间段的作业状态
- 统计运行中、等待中、已完成、失败的作业数
- 计算整体完成进度

### 取消作业
```bash
./submit_all_periods.sh cancel
```
- 取消所有已提交的LEI计算作业
- 适用于需要紧急停止的情况

### 重新提交失败作业
```bash
./submit_all_periods.sh resubmit
```
- 自动识别失败的作业
- 重新提交失败的时间段
- 生成新的作业ID记录

### 合并结果
```bash
./submit_all_periods.sh merge
```
- 将所有时间段的CSV结果合并为单个文件
- 自动处理表头和数据行
- 输出统计信息

### 清理脚本
```bash
./submit_all_periods.sh clean
```
- 删除生成的临时作业脚本
- 节省存储空间

## 📈 资源配置

### 单个作业资源
- **节点数**: 1
- **CPU核心**: 32（相比原来的64减少，允许更多并行作业）
- **运行时间**: 12小时（相比原来的24小时减少）
- **分区**: tyhcnormal

### 总资源需求
- **并行节点**: 9个
- **总CPU核心**: 288个
- **峰值内存**: 约18GB（每节点2GB）

## 📝 输出文件

### 单个时间段结果
```
/work/home/chengrui1075/AFA_sci/data/LEI_分析结果/
├── lei_analysis_1978-1972.csv
├── lei_analysis_1985-1978.csv
├── ...
└── lei_analysis_2020-2015.csv
```

### 合并结果
```
/work/home/chengrui1075/AFA_sci/data/LEI_分析结果/
└── lei_analysis_results_merged.csv
```

### 日志文件
```
/work/home/chengrui1075/AFA_sci/code/
├── batch_logs/                    # 批量管理日志
│   ├── submitted_jobs.txt         # 提交的作业ID记录
│   └── resubmitted_jobs_*.txt     # 重新提交的作业记录
├── job_scripts/                   # 生成的作业脚本
│   ├── lei_1978-1972.sh
│   └── ...
├── lei_1978-1972_*.log           # 各时间段的处理日志
├── lei_1978-1972_*.err           # 各时间段的错误日志
└── ...
```

## ⚠️ 注意事项

### 1. 集群资源
- 确保集群有足够的可用节点（建议至少9个）
- 高峰期可能需要等待资源
- 可以根据集群负载调整CPU核心数

### 2. 数据完整性
- 提交前确认所有输入数据文件存在
- 定期检查作业状态，及时处理失败作业
- 合并前确认所有时间段都已完成

### 3. 存储空间
- 每个时间段约产生50-200MB的结果文件
- 日志文件可能较大，定期清理
- 确保输出目录有足够空间

### 4. 错误处理
- 单个时间段失败不影响其他时间段
- 使用`resubmit`命令重新处理失败的时间段
- 检查错误日志文件排查问题

## 🔍 故障排除

### 作业提交失败
```bash
# 检查SLURM配置
sinfo
squeue -u $USER

# 检查脚本权限
ls -la *.sh
```

### 作业运行失败
```bash
# 查看错误日志
cat lei_PERIOD_*.err

# 查看详细日志
cat /work/home/chengrui1075/AFA_sci/data/LEI_分析结果/logs/lei_analysis_PERIOD_*.log
```

### 结果文件缺失
```bash
# 检查输出目录
ls -la /work/home/chengrui1075/AFA_sci/data/LEI_分析结果/

# 重新提交特定时间段
sbatch job_scripts/lei_PERIOD.sh
```

## 📞 技术支持

如遇到问题，请检查：
1. 输入数据文件是否完整
2. 超算环境配置是否正确
3. 存储空间是否充足
4. 集群资源是否可用

---

**作者**: 锐多宝 (ruiduobao)  
**日期**: 2025-07-16  
**版本**: 1.0
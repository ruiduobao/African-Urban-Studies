#!/bin/bash
"""
目的：批量提交所有时间段的LEI计算作业到超算集群
功能：
1. 为每个时间段生成独立的SLURM作业脚本
2. 自动提交所有作业到超算队列
3. 提供作业状态监控和管理功能
4. 支持失败作业的重新提交

💡 并行化优势：每个时间段在独立节点上运行，大幅提升处理速度

作者：锐多宝 (ruiduobao)
日期：2025-07-16
"""

# ==================== 配置参数 ====================

# 时间段配置（与原始脚本保持一致）
declare -a TIME_PERIODS=(
    "1987 1985"
    "1989 1987"
    "1991 1989"
    "1993 1991"
    "1995 1993"
    "1997 1995"
    "1999 1997"
    "2001 1999"
    "2003 2001"
    "2005 2003"
    "2007 2005"
    "2009 2007"
    "2011 2009"
    "2013 2011"
    "2015 2013"
    "2017 2015"
    "2019 2017"
    "2021 2019"
)
# 脚本路径配置
SCRIPT_DIR="/work/home/chengrui1075/AFA_sci/code/cal_LEI"
TEMPLATE_JOB="single_period_job.sh"
JOB_SCRIPTS_DIR="${SCRIPT_DIR}/job_scripts"
LOG_DIR="${SCRIPT_DIR}/batch_logs"

# ==================== 优化参数配置 ====================

DEFAULT_BATCH_SIZE=20         # 默认批处理大小
DEFAULT_MULTIPROCESS=true   # 默认使用多进程

# 针对不同时间段的特殊配置（可选）
declare -A PERIOD_CONFIGS
# 示例：为特定时间段设置不同参数
# PERIOD_CONFIGS["2020-2015"]="BATCH_SIZE=2 USE_MULTIPROCESS=false"
# PERIOD_CONFIGS["2015-2010"]="BATCH_SIZE=6 USE_MULTIPROCESS=true"

# 创建必要的目录
mkdir -p "$JOB_SCRIPTS_DIR"
mkdir -p "$LOG_DIR"

# ==================== 功能函数 ====================

# 显示帮助信息
show_help() {
    echo "=== 优化版LEI计算批量提交脚本 ==="
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  submit    - 提交所有时间段的作业"
    echo "  status    - 查看所有作业状态"
    echo "  cancel    - 取消所有作业"
    echo "  resubmit  - 重新提交失败的作业"
    echo "  merge     - 合并所有时间段的结果"
    echo "  clean     - 清理生成的作业脚本"
    echo "  config    - 显示当前配置参数"
    echo "  help      - 显示此帮助信息"
    echo ""
    echo "优化特性:"
    echo "  ✓ 内存优化：自动计算块大小，避免内存溢出"
    echo "  ✓ 分批处理：智能内存管理和垃圾回收"
    echo "  ✓ 多进程支持：可选的并行处理加速"
    echo "  ✓ 参数可配置：支持不同时间段的定制化配置"
    echo ""
    echo "示例:"
    echo "  $0 submit     # 提交所有作业（使用默认优化参数）"
    echo "  $0 status     # 查看作业状态"
    echo "  $0 config     # 查看当前配置"
    echo "  $0 merge      # 合并结果文件"
    echo ""
    echo "配置说明:"
    echo "  块大小: 自动根据系统内存计算 (10000-50000)"
    echo "  默认批大小: $DEFAULT_BATCH_SIZE (推荐2-8)"
    echo "  多进程模式: $DEFAULT_MULTIPROCESS (true/false)"
    echo ""
    echo "💡 如需自定义参数，请编辑脚本中的PERIOD_CONFIGS配置"
}

# 生成单个时间段的作业脚本
generate_job_script() {
    local end_year=$1
    local start_year=$2
    local period_str="${end_year}-${start_year}"
    local job_script="${JOB_SCRIPTS_DIR}/lei_${period_str}.sh"
    
    echo "生成作业脚本: $job_script"
    
    # 复制模板并替换占位符
    cp "$TEMPLATE_JOB" "$job_script"
    
    # 替换基本占位符
    sed -i "s/PERIOD_PLACEHOLDER/${period_str}/g" "$job_script"
    sed -i "s/END_YEAR_PLACEHOLDER/${end_year}/g" "$job_script"
    sed -i "s/START_YEAR_PLACEHOLDER/${start_year}/g" "$job_script"
    
    # 应用优化参数配置
    local batch_size=$DEFAULT_BATCH_SIZE
    local use_multiprocess=$DEFAULT_MULTIPROCESS
    
    # 检查是否有特定时间段的配置
    if [[ -n "${PERIOD_CONFIGS[$period_str]}" ]]; then
        echo "  应用特殊配置: ${PERIOD_CONFIGS[$period_str]}"
        # 解析特殊配置
        eval "${PERIOD_CONFIGS[$period_str]}"
        batch_size=${BATCH_SIZE:-$batch_size}
        use_multiprocess=${USE_MULTIPROCESS:-$use_multiprocess}
    fi
    
    # 更新作业脚本中的参数
    sed -i "s/BATCH_SIZE=20/BATCH_SIZE=${batch_size}/g" "$job_script"
    sed -i "s/USE_MULTIPROCESS=true/USE_MULTIPROCESS=${use_multiprocess}/g" "$job_script"
    
    echo "  -> $job_script (批大小: $batch_size, 多进程: $use_multiprocess)"
}

# 提交所有作业
submit_all_jobs() {
    echo "=== 开始批量提交LEI计算作业 ==="
    echo "总时间段数: ${#TIME_PERIODS[@]}"
    echo ""
    
    # 存储作业ID
    local job_ids_file="${LOG_DIR}/submitted_jobs.txt"
    echo "# 提交时间: $(date)" > "$job_ids_file"
    echo "# 格式: 时间段 作业ID" >> "$job_ids_file"
    
    local submitted_count=0
    local failed_count=0
    
    # 为每个时间段生成并提交作业
    for period in "${TIME_PERIODS[@]}"; do
        read -r end_year start_year <<< "$period"
        local period_str="${end_year}-${start_year}"
        
        echo "处理时间段: $period_str"
        
        # 生成作业脚本
        generate_job_script "$end_year" "$start_year"
        
        # 提交作业
        local job_script="${JOB_SCRIPTS_DIR}/lei_${period_str}.sh"
        local job_output=$(sbatch "$job_script" 2>&1)
        
        if [[ $job_output =~ Submitted\ batch\ job\ ([0-9]+) ]]; then
            local job_id="${BASH_REMATCH[1]}"
            echo "  ✓ 作业已提交: $job_id"
            echo "$period_str $job_id" >> "$job_ids_file"
            ((submitted_count++))
        else
            echo "  ✗ 提交失败: $job_output"
            ((failed_count++))
        fi
        
        echo ""
    done
    
    echo "=== 提交总结 ==="
    echo "成功提交: $submitted_count 个作业"
    echo "提交失败: $failed_count 个作业"
    echo "作业ID记录: $job_ids_file"
    
    if [ $submitted_count -gt 0 ]; then
        echo ""
        echo "💡 使用以下命令监控作业状态:"
        echo "   $0 status"
        echo "   squeue -u \$USER"
        echo ""
        echo "💡 优化参数配置:"
        echo "   块大小: 自动计算 (基于系统内存)"
        echo "   默认批大小: $DEFAULT_BATCH_SIZE"
        echo "   多进程模式: $DEFAULT_MULTIPROCESS"
    fi
}

# 查看作业状态
check_job_status() {
    echo "=== 作业状态检查 ==="
    
    local job_ids_file="${LOG_DIR}/submitted_jobs.txt"
    
    if [ ! -f "$job_ids_file" ]; then
        echo "未找到作业记录文件: $job_ids_file"
        echo "请先运行: $0 submit"
        return 1
    fi
    
    echo "读取作业记录: $job_ids_file"
    echo ""
    
    local total_jobs=0
    local running_jobs=0
    local completed_jobs=0
    local failed_jobs=0
    local pending_jobs=0
    
    # 读取作业ID并检查状态
    while IFS=' ' read -r period_str job_id; do
        # 跳过注释行
        [[ $period_str =~ ^#.*$ ]] && continue
        
        ((total_jobs++))
        
        # 查询作业状态
        local job_status=$(squeue -j "$job_id" -h -o "%T" 2>/dev/null)
        
        if [ -z "$job_status" ]; then
            # 作业不在队列中，检查是否已完成
            local sacct_output=$(sacct -j "$job_id" -n -o "State" 2>/dev/null | head -1 | tr -d ' ')
            
            if [[ "$sacct_output" == "COMPLETED" ]]; then
                echo "$period_str (ID: $job_id): ✓ 已完成"
                ((completed_jobs++))
            elif [[ "$sacct_output" =~ ^(FAILED|CANCELLED|TIMEOUT)$ ]]; then
                echo "$period_str (ID: $job_id): ✗ 失败 ($sacct_output)"
                ((failed_jobs++))
            else
                echo "$period_str (ID: $job_id): ? 未知状态"
            fi
        else
            if [[ "$job_status" == "RUNNING" ]]; then
                echo "$period_str (ID: $job_id): ⚡ 运行中"
                ((running_jobs++))
            elif [[ "$job_status" == "PENDING" ]]; then
                echo "$period_str (ID: $job_id): ⏳ 等待中"
                ((pending_jobs++))
            else
                echo "$period_str (ID: $job_id): 📋 $job_status"
            fi
        fi
    done < "$job_ids_file"
    
    echo ""
    echo "=== 状态统计 ==="
    echo "总作业数: $total_jobs"
    echo "运行中: $running_jobs"
    echo "等待中: $pending_jobs"
    echo "已完成: $completed_jobs"
    echo "失败: $failed_jobs"
    
    # 计算进度
    if [ $total_jobs -gt 0 ]; then
        local progress=$((($completed_jobs * 100) / $total_jobs))
        echo "完成进度: $progress%"
    fi
}

# 取消所有作业
cancel_all_jobs() {
    echo "=== 取消所有LEI计算作业 ==="
    
    local job_ids_file="${LOG_DIR}/submitted_jobs.txt"
    
    if [ ! -f "$job_ids_file" ]; then
        echo "未找到作业记录文件: $job_ids_file"
        return 1
    fi
    
    local cancelled_count=0
    
    while IFS=' ' read -r period_str job_id; do
        [[ $period_str =~ ^#.*$ ]] && continue
        
        echo "取消作业: $period_str (ID: $job_id)"
        if scancel "$job_id" 2>/dev/null; then
            echo "  ✓ 已取消"
            ((cancelled_count++))
        else
            echo "  - 无需取消（可能已完成或不存在）"
        fi
    done < "$job_ids_file"
    
    echo ""
    echo "取消了 $cancelled_count 个作业"
}

# 重新提交失败的作业
resubmit_failed_jobs() {
    echo "=== 重新提交失败的作业 ==="
    
    local job_ids_file="${LOG_DIR}/submitted_jobs.txt"
    local new_job_ids_file="${LOG_DIR}/resubmitted_jobs_$(date +%Y%m%d_%H%M%S).txt"
    
    if [ ! -f "$job_ids_file" ]; then
        echo "未找到作业记录文件: $job_ids_file"
        return 1
    fi
    
    echo "# 重新提交时间: $(date)" > "$new_job_ids_file"
    echo "# 格式: 时间段 作业ID" >> "$new_job_ids_file"
    
    local resubmitted_count=0
    
    while IFS=' ' read -r period_str job_id; do
        [[ $period_str =~ ^#.*$ ]] && continue
        
        # 检查作业状态
        local sacct_output=$(sacct -j "$job_id" -n -o "State" 2>/dev/null | head -1 | tr -d ' ')
        
        if [[ "$sacct_output" =~ ^(FAILED|CANCELLED|TIMEOUT)$ ]]; then
            echo "重新提交失败作业: $period_str (原ID: $job_id, 状态: $sacct_output)"
            
            # 重新提交
            local job_script="${JOB_SCRIPTS_DIR}/lei_${period_str}.sh"
            local job_output=$(sbatch "$job_script" 2>&1)
            
            if [[ $job_output =~ Submitted\ batch\ job\ ([0-9]+) ]]; then
                local new_job_id="${BASH_REMATCH[1]}"
                echo "  ✓ 重新提交成功: $new_job_id"
                echo "$period_str $new_job_id" >> "$new_job_ids_file"
                ((resubmitted_count++))
            else
                echo "  ✗ 重新提交失败: $job_output"
            fi
        fi
    done < "$job_ids_file"
    
    echo ""
    echo "重新提交了 $resubmitted_count 个失败作业"
    
    if [ $resubmitted_count -gt 0 ]; then
        echo "新作业ID记录: $new_job_ids_file"
    fi
}

# 合并所有时间段的结果
merge_results() {
    echo "=== 合并所有时间段的LEI分析结果 ==="
    
    local output_dir="/work/home/chengrui1075/AFA_sci/data/LEI_分析结果"
    local merged_file="${output_dir}/lei_analysis_results_merged.csv"
    local temp_file="${output_dir}/temp_merged.csv"
    
    echo "输出目录: $output_dir"
    echo "合并文件: $merged_file"
    echo ""
    
    # 检查结果文件
    local found_files=0
    local header_written=false
    
    # 清空临时文件
    > "$temp_file"
    
    for period in "${TIME_PERIODS[@]}"; do
        read -r end_year start_year <<< "$period"
        local period_str="${end_year}-${start_year}"
        local result_file="${output_dir}/lei_analysis_${period_str}.csv"
        
        if [ -f "$result_file" ]; then
            echo "找到结果文件: $result_file"
            
            if [ "$header_written" = false ]; then
                # 写入表头（第一个文件）
                head -1 "$result_file" >> "$temp_file"
                header_written=true
            fi
            
            # 写入数据（跳过表头）
            tail -n +2 "$result_file" >> "$temp_file"
            ((found_files++))
        else
            echo "缺失结果文件: $result_file"
        fi
    done
    
    echo ""
    
    if [ $found_files -gt 0 ]; then
        # 移动临时文件到最终位置
        mv "$temp_file" "$merged_file"
        
        # 统计合并结果
        local total_lines=$(wc -l < "$merged_file")
        local data_lines=$((total_lines - 1))  # 减去表头
        
        echo "=== 合并完成 ==="
        echo "合并了 $found_files 个时间段的结果"
        echo "总数据行数: $data_lines"
        echo "合并文件: $merged_file"
        
        # 显示文件大小
        local file_size=$(du -h "$merged_file" | cut -f1)
        echo "文件大小: $file_size"
        
    else
        echo "❌ 没有找到任何结果文件，无法合并"
        rm -f "$temp_file"
        return 1
    fi
}

# 清理生成的作业脚本
clean_job_scripts() {
    echo "=== 清理生成的作业脚本 ==="
    
    if [ -d "$JOB_SCRIPTS_DIR" ]; then
        local script_count=$(find "$JOB_SCRIPTS_DIR" -name "lei_*.sh" | wc -l)
        
        if [ $script_count -gt 0 ]; then
            echo "删除 $script_count 个作业脚本..."
            rm -f "${JOB_SCRIPTS_DIR}/lei_"*.sh
            echo "✓ 清理完成"
        else
            echo "没有找到需要清理的作业脚本"
        fi
    else
        echo "作业脚本目录不存在: $JOB_SCRIPTS_DIR"
    fi
}

# 显示当前配置参数
show_config() {
    echo "=== 当前优化参数配置 ==="
    echo ""
    echo "默认配置:"
    echo "  块大小 (CHUNK_SIZE): 自动计算 (基于系统内存)"
    echo "  批处理大小 (BATCH_SIZE): $DEFAULT_BATCH_SIZE"
    echo "  多进程模式 (MULTIPROCESS): $DEFAULT_MULTIPROCESS"
    echo ""
    echo "时间段配置:"
    echo "  总时间段数: ${#TIME_PERIODS[@]}"
    
    local period_count=0
    for period in "${TIME_PERIODS[@]}"; do
        read -r end_year start_year <<< "$period"
        local period_str="${end_year}-${start_year}"
        ((period_count++))
        
        if [[ -n "${PERIOD_CONFIGS[$period_str]}" ]]; then
            echo "  $period_count. $period_str: ${PERIOD_CONFIGS[$period_str]} (自定义)"
        else
            echo "  $period_count. $period_str: 使用默认配置"
        fi
    done
    
    echo ""
    echo "路径配置:"
    echo "  脚本目录: $SCRIPT_DIR"
    echo "  作业脚本目录: $JOB_SCRIPTS_DIR"
    echo "  日志目录: $LOG_DIR"
    echo "  模板文件: $TEMPLATE_JOB"
    
    echo ""
    echo "资源配置建议:"
    echo "  保守配置: BATCH_SIZE=2, MULTIPROCESS=false"
    echo "  平衡配置: BATCH_SIZE=20, MULTIPROCESS=true (当前默认)"
    echo "  激进配置: BATCH_SIZE=8, MULTIPROCESS=true"
    
    echo ""
    echo "💡 要修改配置，请编辑脚本中的以下变量:"
    echo "   - DEFAULT_BATCH_SIZE, DEFAULT_MULTIPROCESS"
    echo "   - PERIOD_CONFIGS 数组（针对特定时间段）"
    echo "   - 块大小现在由 step1_single_period.py 自动计算"
}

# ==================== 主程序 ====================

# 检查参数
if [ $# -eq 0 ]; then
    show_help
    exit 1
fi

# 切换到脚本目录
cd "$SCRIPT_DIR" || {
    echo "错误: 无法切换到脚本目录: $SCRIPT_DIR"
    exit 1
}

# 检查模板文件
if [ ! -f "$TEMPLATE_JOB" ]; then
    echo "错误: 模板作业脚本不存在: $TEMPLATE_JOB"
    exit 1
fi

# 根据参数执行相应操作
case "$1" in
    submit)
        submit_all_jobs
        ;;
    status)
        check_job_status
        ;;
    cancel)
        cancel_all_jobs
        ;;
    resubmit)
        resubmit_failed_jobs
        ;;
    merge)
        merge_results
        ;;
    clean)
        clean_job_scripts
        ;;
    config)
        show_config
        ;;
    help)
        show_help
        ;;
    *)
        echo "错误: 未知选项 '$1'"
        echo ""
        show_help
        exit 1
        ;;
esac

echo "操作完成。"
#!/bin/bash
"""
快速启动脚本：一键完成LEI并行化计算

目的：简化用户操作，提供一键式的LEI计算解决方案
功能：
1. 自动检查环境和依赖
2. 提交所有并行作业
3. 实时监控作业进度
4. 自动合并最终结果
5. 生成处理报告

💡 使用方法：./quick_start.sh

作者：锐多宝 (ruiduobao)
日期：2025-07-16
"""

# ==================== 配置参数 ====================

# 脚本配置
SCRIPT_DIR="/work/home/chengrui1075/AFA_sci/code"
LOG_FILE="${SCRIPT_DIR}/quick_start_$(date +%Y%m%d_%H%M%S).log"
CHECK_INTERVAL=300  # 状态检查间隔（秒）
MAX_WAIT_TIME=43200  # 最大等待时间（12小时）

# 优化参数配置（与submit_all_periods.sh保持一致）
SHOW_CONFIG_ON_START=true  # 是否在启动时显示配置
AUTO_RESUBMIT_FAILED=false  # 是否自动重新提交失败作业

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ==================== 功能函数 ====================

# 打印带颜色的消息
print_message() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}" | tee -a "$LOG_FILE"
}

# 打印标题
print_title() {
    local title=$1
    echo "" | tee -a "$LOG_FILE"
    echo "===========================================" | tee -a "$LOG_FILE"
    print_message "$BLUE" "$title"
    echo "===========================================" | tee -a "$LOG_FILE"
}

# 检查环境和依赖
check_environment() {
    print_title "🔍 环境检查"
    
    local error_count=0
    
    # 检查当前目录
    if [ "$(pwd)" != "$SCRIPT_DIR" ]; then
        print_message "$YELLOW" "⚠️  当前目录不是脚本目录，正在切换..."
        cd "$SCRIPT_DIR" || {
            print_message "$RED" "❌ 无法切换到脚本目录: $SCRIPT_DIR"
            ((error_count++))
        }
    fi
    
    # 检查必要的脚本文件
    local required_files=(
        "step1_single_period.py"
        "single_period_job.sh"
        "submit_all_periods.sh"
    )
    
    for file in "${required_files[@]}"; do
        if [ -f "$file" ]; then
            print_message "$GREEN" "✓ 找到文件: $file"
        else
            print_message "$RED" "❌ 缺失文件: $file"
            ((error_count++))
        fi
    done
    
    # 检查执行权限
    if [ -x "submit_all_periods.sh" ]; then
        print_message "$GREEN" "✓ submit_all_periods.sh 有执行权限"
    else
        print_message "$YELLOW" "⚠️  正在设置执行权限..."
        chmod +x submit_all_periods.sh
        chmod +x single_period_job.sh
    fi
    
    # 检查conda环境
    if conda info --envs | grep -q "gdal_env"; then
        print_message "$GREEN" "✓ 找到conda环境: gdal_env"
    else
        print_message "$YELLOW" "⚠️  未找到gdal_env环境，请确保已正确配置"
    fi
    
    # 检查SLURM命令
    if command -v sbatch &> /dev/null; then
        print_message "$GREEN" "✓ SLURM命令可用"
    else
        print_message "$RED" "❌ SLURM命令不可用"
        ((error_count++))
    fi
    
    # 检查输入数据目录
    local data_dirs=(
        "/work/home/chengrui1075/AFA_sci/data/城市fid矢量栅格"
        "/work/home/chengrui1075/AFA_sci/data/GISA/逐年GISA"
        "/work/home/chengrui1075/AFA_sci/data/GISA栅格差值数据2年一次"
    )
    
    for dir in "${data_dirs[@]}"; do
        if [ -d "$dir" ]; then
            print_message "$GREEN" "✓ 数据目录存在: $(basename "$dir")"
        else
            print_message "$RED" "❌ 数据目录不存在: $dir"
            ((error_count++))
        fi
    done
    
    # 显示当前配置（如果启用）
    if [ "$SHOW_CONFIG_ON_START" = true ]; then
        print_message "$BLUE" "📋 显示当前优化配置..."
        ./submit_all_periods.sh config | tee -a "$LOG_FILE"
    fi
    
    if [ $error_count -eq 0 ]; then
        print_message "$GREEN" "🎉 环境检查通过！"
        return 0
    else
        print_message "$RED" "💥 环境检查发现 $error_count 个问题，请先解决"
        return 1
    fi
}

# 提交所有作业
submit_jobs() {
    print_title "🚀 提交并行作业"
    
    print_message "$BLUE" "正在提交所有时间段的LEI计算作业..."
    
    # 执行提交命令
    if ./submit_all_periods.sh submit | tee -a "$LOG_FILE"; then
        print_message "$GREEN" "✓ 作业提交完成"
        return 0
    else
        print_message "$RED" "❌ 作业提交失败"
        return 1
    fi
}

# 监控作业进度
monitor_jobs() {
    print_title "📊 监控作业进度"
    
    local start_time=$(date +%s)
    local last_status=""
    
    print_message "$BLUE" "开始监控作业状态（每${CHECK_INTERVAL}秒检查一次）..."
    print_message "$YELLOW" "💡 您可以按 Ctrl+C 退出监控，作业将继续在后台运行"
    
    while true; do
        local current_time=$(date +%s)
        local elapsed_time=$((current_time - start_time))
        
        # 检查是否超时
        if [ $elapsed_time -gt $MAX_WAIT_TIME ]; then
            print_message "$YELLOW" "⏰ 达到最大等待时间（12小时），停止监控"
            print_message "$BLUE" "💡 作业仍在后台运行，请稍后手动检查状态"
            break
        fi
        
        # 获取作业状态
        local status_output=$(./submit_all_periods.sh status 2>&1)
        
        # 提取关键信息
        local total_jobs=$(echo "$status_output" | grep "总作业数:" | awk '{print $2}')
        local completed_jobs=$(echo "$status_output" | grep "已完成:" | awk '{print $2}')
        local running_jobs=$(echo "$status_output" | grep "运行中:" | awk '{print $2}')
        local pending_jobs=$(echo "$status_output" | grep "等待中:" | awk '{print $2}')
        local failed_jobs=$(echo "$status_output" | grep "失败:" | awk '{print $2}')
        local progress=$(echo "$status_output" | grep "完成进度:" | awk '{print $2}')
        
        # 构建状态摘要
        local current_status="完成:${completed_jobs:-0} 运行:${running_jobs:-0} 等待:${pending_jobs:-0} 失败:${failed_jobs:-0} 进度:${progress:-0%}"
        
        # 只在状态变化时打印
        if [ "$current_status" != "$last_status" ]; then
            local elapsed_hours=$((elapsed_time / 3600))
            local elapsed_minutes=$(((elapsed_time % 3600) / 60))
            
            print_message "$BLUE" "[$(date '+%H:%M:%S')] 已运行 ${elapsed_hours}h${elapsed_minutes}m - $current_status"
            last_status="$current_status"
        fi
        
        # 检查是否全部完成
        if [ "${completed_jobs:-0}" = "${total_jobs:-0}" ] && [ "${total_jobs:-0}" -gt 0 ]; then
            print_message "$GREEN" "🎉 所有作业已完成！"
            break
        fi
        
        # 检查是否有失败作业
        if [ "${failed_jobs:-0}" -gt 0 ]; then
            print_message "$YELLOW" "⚠️  检测到 ${failed_jobs} 个失败作业"
            
            if [ "$AUTO_RESUBMIT_FAILED" = true ]; then
                print_message "$BLUE" "🔄 自动重新提交失败作业..."
                ./submit_all_periods.sh resubmit | tee -a "$LOG_FILE"
            else
                # 询问是否重新提交失败作业
                read -p "是否重新提交失败作业？(y/n): " -t 30 resubmit_choice
                if [ "$resubmit_choice" = "y" ] || [ "$resubmit_choice" = "Y" ]; then
                    print_message "$BLUE" "正在重新提交失败作业..."
                    ./submit_all_periods.sh resubmit | tee -a "$LOG_FILE"
                fi
            fi
        fi
        
        # 等待下次检查
        sleep $CHECK_INTERVAL
    done
}

# 合并结果
merge_results() {
    print_title "📋 合并处理结果"
    
    print_message "$BLUE" "正在合并所有时间段的结果..."
    
    if ./submit_all_periods.sh merge | tee -a "$LOG_FILE"; then
        print_message "$GREEN" "✓ 结果合并完成"
        return 0
    else
        print_message "$RED" "❌ 结果合并失败"
        return 1
    fi
}

# 生成处理报告
generate_report() {
    print_title "📄 生成处理报告"
    
    local report_file="${SCRIPT_DIR}/lei_processing_report_$(date +%Y%m%d_%H%M%S).txt"
    
    {
        echo "LEI并行化计算处理报告"
        echo "生成时间: $(date)"
        echo "处理日志: $LOG_FILE"
        echo ""
        echo "=== 最终状态 ==="
        ./submit_all_periods.sh status
        echo ""
        echo "=== 输出文件 ==="
        ls -la /work/home/chengrui1075/AFA_sci/data/LEI_分析结果/*.csv 2>/dev/null || echo "未找到CSV文件"
        echo ""
        echo "=== 日志文件 ==="
        ls -la /work/home/chengrui1075/AFA_sci/data/LEI_分析结果/logs/*.log 2>/dev/null || echo "未找到日志文件"
    } > "$report_file"
    
    print_message "$GREEN" "📄 处理报告已生成: $report_file"
}

# 清理函数
cleanup() {
    print_message "$YELLOW" "\n🧹 正在清理临时文件..."
    ./submit_all_periods.sh clean &>/dev/null
    print_message "$GREEN" "✓ 清理完成"
}

# 信号处理
trap cleanup EXIT
trap 'print_message "$YELLOW" "\n⚠️  收到中断信号，正在退出..."' INT TERM

# ==================== 主程序 ====================

main() {
    # 开始记录日志
    echo "LEI并行化计算快速启动脚本" > "$LOG_FILE"
    echo "开始时间: $(date)" >> "$LOG_FILE"
    echo "" >> "$LOG_FILE"
    
    print_title "🚀 LEI并行化计算快速启动"
    print_message "$BLUE" "日志文件: $LOG_FILE"
    
    # 步骤1: 环境检查
    if ! check_environment; then
        print_message "$RED" "💥 环境检查失败，请解决问题后重试"
        exit 1
    fi
    
    # 步骤2: 提交作业
    if ! submit_jobs; then
        print_message "$RED" "💥 作业提交失败，请检查错误信息"
        exit 1
    fi
    
    # 步骤3: 监控进度
    monitor_jobs
    
    # 步骤4: 合并结果
    if ! merge_results; then
        print_message "$YELLOW" "⚠️  结果合并失败，请手动执行: ./submit_all_periods.sh merge"
    fi
    
    # 步骤5: 生成报告
    generate_report
    
    # 完成
    print_title "🎉 处理完成"
    print_message "$GREEN" "✅ LEI并行化计算已完成！"
    print_message "$BLUE" "📁 结果文件位置: /work/home/chengrui1075/AFA_sci/data/LEI_分析结果/"
    print_message "$BLUE" "📄 详细日志: $LOG_FILE"
    
    # 显示最终统计
    echo "" | tee -a "$LOG_FILE"
    print_message "$BLUE" "=== 最终统计 ==="
    ./submit_all_periods.sh status | tail -10 | tee -a "$LOG_FILE"
}

# 显示使用说明
if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo "LEI并行化计算快速启动脚本 (优化版)"
    echo ""
    echo "用法: $0"
    echo ""
    echo "功能:"
    echo "  1. 自动检查环境和依赖"
    echo "  2. 显示当前优化配置参数"
    echo "  3. 提交所有并行作业"
    echo "  4. 实时监控作业进度"
    echo "  5. 智能处理失败作业"
    echo "  6. 自动合并最终结果"
    echo "  7. 生成处理报告"
    echo ""
    echo "优化特性:"
    echo "  - 内存优化: 分块处理，减少内存占用"
    echo "  - 分批处理: 避免I/O瓶颈"
    echo "  - 多进程支持: 可选的并行加速"
    echo "  - 智能监控: 自动检测和处理失败作业"
    echo "  - 配置显示: 启动时显示当前优化参数"
    echo ""
    echo "配置选项 (在脚本中修改):"
    echo "  SHOW_CONFIG_ON_START: 是否在启动时显示配置 (默认: true)"
    echo "  AUTO_RESUBMIT_FAILED: 是否自动重新提交失败作业 (默认: false)"
    echo "  CHECK_INTERVAL: 状态检查间隔秒数 (默认: 300)"
    echo "  MAX_WAIT_TIME: 最大等待时间秒数 (默认: 43200)"
    echo ""
    echo "注意:"
    echo "  - 确保在超算环境中运行"
    echo "  - 确保有足够的计算资源 (建议256GB内存)"
    echo "  - 监控过程中可按Ctrl+C退出，作业继续运行"
    echo "  - 优化参数可通过 ./submit_all_periods.sh config 查看"
    echo ""
    exit 0
fi

# 执行主程序
main
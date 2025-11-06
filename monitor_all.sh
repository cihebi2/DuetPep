#!/bin/bash

# Phase 3 全局监控脚本
# 使用方法: bash monitor_all.sh

while true; do
    clear
    echo "=========================================="
    echo "    Phase 3 执行监控面板"
    echo "    $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    echo ""

    # GPU状态
    echo "📊 GPU 使用状态:"
    echo "----------------------------------------"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | while IFS=',' read -r idx name util mem_used mem_total; do
        mem_percent=$((mem_used * 100 / mem_total))
        if [ "$util" -gt 80 ]; then
            status="🟢 高效"
        elif [ "$util" -gt 50 ]; then
            status="🟡 中等"
        else
            status="🔴 低效"
        fi
        printf "GPU %s: %3d%% 使用率 | %5d/%5d MB (%d%%) | %s\n" "$idx" "$util" "$mem_used" "$mem_total" "$mem_percent" "$status"
    done
    echo ""

    # 进程状态
    echo "⚙️ 运行中的任务:"
    echo "----------------------------------------"
    ps aux | grep -E "python.*(phase|baseline|contrastive|trimodal|gin)" | grep -v grep | while read -r line; do
        pid=$(echo "$line" | awk '{print $2}')
        cpu=$(echo "$line" | awk '{print $3}')
        mem=$(echo "$line" | awk '{print $4}')
        time=$(echo "$line" | awk '{print $10}')
        cmd=$(echo "$line" | awk '{for(i=11;i<=NF;i++) printf "%s ", $i}')

        # 提取脚本名
        script_name=$(echo "$cmd" | grep -oP 'python \K[^ ]+' | xargs basename 2>/dev/null)

        printf "PID %5s | CPU: %5s%% | MEM: %5s%% | 时间: %10s | %s\n" "$pid" "$cpu" "$mem" "$time" "$script_name"
    done

    if ! ps aux | grep -E "python.*(phase|baseline|contrastive|trimodal|gin)" | grep -v grep > /dev/null; then
        echo "⚠️  没有检测到运行中的训练任务!"
    fi
    echo ""

    # 最新日志
    echo "📝 最新训练进展:"
    echo "----------------------------------------"

    # 对话框2 - 对比学习
    if [ -f "logs/phase3_contrastive_fixed.log" ]; then
        latest=$(tail -1 logs/phase3_contrastive_fixed.log 2>/dev/null | head -c 80)
        echo "对话框2 (对比学习): $latest"
    else
        echo "对话框2 (对比学习): 等待启动..."
    fi

    # 对话框4 - 三模态
    if [ -f "logs/phase3_trimodal_optimized.log" ]; then
        latest=$(tail -1 logs/phase3_trimodal_optimized.log 2>/dev/null | head -c 80)
        echo "对话框4 (三模态): $latest"
    elif [ -f "logs/phase2_trimodal_training.log" ]; then
        latest=$(tail -1 logs/phase2_trimodal_training.log 2>/dev/null | head -c 80)
        echo "对话框4 (三模态-旧): $latest"
    else
        echo "对话框4 (三模态): 等待启动..."
    fi

    # 对话框5 - GIN
    if [ -f "logs/phase3_gin.log" ]; then
        latest=$(tail -1 logs/phase3_gin.log 2>/dev/null | head -c 80)
        echo "对话框5 (GIN): $latest"
    else
        echo "对话框5 (GIN): 等待启动..."
    fi
    echo ""

    # 输出文件检查
    echo "📁 关键输出文件:"
    echo "----------------------------------------"

    # 检查模型文件
    echo -n "模型文件: "
    model_count=$(ls -la models/*.pt 2>/dev/null | wc -l)
    echo "$model_count 个已保存"

    # 检查结果文件
    echo -n "结果文件: "
    result_count=$(ls -la results/phase3_*.json 2>/dev/null | wc -l)
    echo "$result_count 个已生成"

    # 检查最新模型
    if [ -f "models/phase2_trimodal_best.pt" ]; then
        size=$(ls -lh models/phase2_trimodal_best.pt | awk '{print $5}')
        mod_time=$(ls -l models/phase2_trimodal_best.pt | awk '{print $6, $7, $8}')
        echo "最新模型: phase2_trimodal_best.pt ($size, $mod_time)"
    fi
    echo ""

    # 警告信息
    echo "⚠️  注意事项:"
    echo "----------------------------------------"

    # 检查GPU利用率
    low_gpu=$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | awk -F',' '$2 < 20 {print $1}')
    if [ ! -z "$low_gpu" ]; then
        echo "🔴 GPU $low_gpu 利用率低于20%，请检查任务分配!"
    fi

    # 检查是否有NaN
    if grep -q "nan\|NaN" logs/phase3_*.log 2>/dev/null; then
        echo "🔴 检测到NaN值，请立即检查!"
    fi

    # 检查磁盘空间
    disk_usage=$(df -h . | awk 'NR==2 {print $5}' | sed 's/%//')
    if [ "$disk_usage" -gt 90 ]; then
        echo "🔴 磁盘使用率超过90%!"
    fi
    echo ""

    echo "=========================================="
    echo "按 Ctrl+C 退出监控"
    echo "刷新间隔: 10秒"
    echo "=========================================="

    sleep 10
done
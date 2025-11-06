#!/bin/bash

# Phase 2 汇总运行脚本
# 协调5个对话框的任务执行

echo "=========================================================="
echo "           Phase 2 - ncAA Multi-Modal Learning           "
echo "=========================================================="
echo ""
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 设置工作目录
WORK_DIR="/root/private_data/aa_peptide/student"
cd $WORK_DIR

# 创建必要的目录
echo "[1/6] 创建目录结构..."
mkdir -p data/augmented
mkdir -p models
mkdir -p results
mkdir -p logs
mkdir -p visualizations

# 检查GPU状态
echo "[2/6] 检查GPU状态..."
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv
echo ""

# 并行执行任务1-3 (不需要GPU)
echo "[3/6] 启动CPU任务 (Task 1, 2, 3, 5)..."
echo ""

# Task 1: 数据增强
(
    echo "Task 1: 数据增强开始 (对话框1)"
    python phase2_data_augmentation.py > logs/task1_augmentation.log 2>&1
    if [ $? -eq 0 ]; then
        echo "✅ Task 1 完成: 数据增强成功"
    else
        echo "❌ Task 1 失败: 查看 logs/task1_augmentation.log"
    fi
) &
PID1=$!

# Task 2: 对比学习优化 (小规模测试，不占用主GPU)
(
    echo "Task 2: 对比学习优化开始 (对话框2)"
    CUDA_VISIBLE_DEVICES="" python phase2_contrastive_optimization.py > logs/task2_contrastive.log 2>&1
    if [ $? -eq 0 ]; then
        echo "✅ Task 2 完成: 对比学习优化成功"
    else
        echo "❌ Task 2 失败: 查看 logs/task2_contrastive.log"
    fi
) &
PID2=$!

# Task 3: 知识图谱构建
(
    echo "Task 3: 知识图谱构建开始 (对话框3)"
    python phase2_knowledge_graph.py > logs/task3_kg.log 2>&1
    if [ $? -eq 0 ]; then
        echo "✅ Task 3 完成: 知识图谱构建成功"
    else
        echo "❌ Task 3 失败: 查看 logs/task3_kg.log"
    fi
) &
PID3=$!

# Task 5: Baseline评估 (部分模型可用GPU)
(
    echo "Task 5: Baseline评估开始 (对话框5)"
    CUDA_VISIBLE_DEVICES="2" python phase2_extended_baselines.py > logs/task5_baselines.log 2>&1
    if [ $? -eq 0 ]; then
        echo "✅ Task 5 完成: Baseline评估成功"
    else
        echo "❌ Task 5 失败: 查看 logs/task5_baselines.log"
    fi
) &
PID5=$!

# 等待Task 1完成 (Task 4依赖于增强数据)
echo ""
echo "[4/6] 等待数据增强完成 (Task 4依赖)..."
wait $PID1

# Task 4: 三模态融合 (需要GPU和增强数据)
echo "[5/6] 启动GPU任务 (Task 4)..."
(
    echo "Task 4: 三模态融合训练开始 (对话框4)"
    CUDA_VISIBLE_DEVICES="0" python phase2_trimodal_train.py > logs/task4_trimodal.log 2>&1
    if [ $? -eq 0 ]; then
        echo "✅ Task 4 完成: 三模态融合训练成功"
    else
        echo "❌ Task 4 失败: 查看 logs/task4_trimodal.log"
    fi
) &
PID4=$!

# 等待所有任务完成
echo ""
echo "[6/6] 等待所有任务完成..."
wait $PID2 $PID3 $PID4 $PID5

echo ""
echo "=========================================================="
echo "                     执行结果汇总                         "
echo "=========================================================="
echo ""

# 检查各任务结果
TOTAL_PASS=0
TOTAL_FAIL=0

# Task 1 检查
if [ -f "data/augmented/train_full.pkl" ]; then
    echo "✅ Task 1: 数据增强 - PASS"
    echo "   - 增强样本数: $(python -c "import pickle; f=open('data/augmented/train_full.pkl','rb'); d=pickle.load(f); print(len(d))")"
    ((TOTAL_PASS++))
else
    echo "❌ Task 1: 数据增强 - FAIL"
    ((TOTAL_FAIL++))
fi

# Task 2 检查
if [ -f "results/phase2_contrastive_results.json" ]; then
    echo "✅ Task 2: 对比学习优化 - PASS"
    LOSS=$(python -c "import json; d=json.load(open('results/phase2_contrastive_results.json')); print(f\"{d['test_loss']:.4f}\")")
    echo "   - Test Loss: $LOSS"
    ((TOTAL_PASS++))
else
    echo "❌ Task 2: 对比学习优化 - FAIL"
    ((TOTAL_FAIL++))
fi

# Task 3 检查
if [ -f "data/knowledge_graph/kg_full.gpickle" ]; then
    echo "✅ Task 3: 知识图谱 - PASS"
    echo "   - 节点数: $(python -c "import networkx as nx; g=nx.read_gpickle('data/knowledge_graph/kg_full.gpickle'); print(g.number_of_nodes())")"
    echo "   - 边数: $(python -c "import networkx as nx; g=nx.read_gpickle('data/knowledge_graph/kg_full.gpickle'); print(g.number_of_edges())")"
    ((TOTAL_PASS++))
else
    echo "❌ Task 3: 知识图谱 - FAIL"
    ((TOTAL_FAIL++))
fi

# Task 4 检查
if [ -f "models/phase2_trimodal_best.pt" ]; then
    echo "✅ Task 4: 三模态融合 - PASS"
    ALIGN=$(python -c "import json; d=json.load(open('results/phase2_trimodal_results.json')); print(f\"{d['test_alignment']:.4f}\")")
    echo "   - Alignment: $ALIGN"
    ((TOTAL_PASS++))
else
    echo "❌ Task 4: 三模态融合 - FAIL"
    ((TOTAL_FAIL++))
fi

# Task 5 检查
if [ -f "results/phase2_baseline_summary.csv" ]; then
    echo "✅ Task 5: Baseline评估 - PASS"
    MODEL_COUNT=$(python -c "import pandas as pd; df=pd.read_csv('results/phase2_baseline_summary.csv'); print(df['model'].nunique())")
    echo "   - 评估模型数: $MODEL_COUNT"
    ((TOTAL_PASS++))
else
    echo "❌ Task 5: Baseline评估 - FAIL"
    ((TOTAL_FAIL++))
fi

echo ""
echo "=========================================================="
echo "总结: $TOTAL_PASS PASS / $TOTAL_FAIL FAIL"

if [ $TOTAL_PASS -eq 5 ]; then
    echo "🎉 Phase 2 全部任务成功完成!"
    echo ""
    echo "下一步:"
    echo "1. 运行最终评估: python final_evaluation.py"
    echo "2. 生成论文图表: python generate_figures.py"
    echo "3. 准备实验报告: python generate_report.py"
else
    echo "⚠️  有 $TOTAL_FAIL 个任务失败，请检查日志文件"
fi

echo ""
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================================="

# 生成HTML报告
cat > results/phase2_report.html << EOF
<!DOCTYPE html>
<html>
<head>
    <title>Phase 2 Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .pass { color: green; font-weight: bold; }
        .fail { color: red; font-weight: bold; }
        table { border-collapse: collapse; width: 100%; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
    </style>
</head>
<body>
    <h1>Phase 2 Execution Report</h1>
    <p>Generated: $(date '+%Y-%m-%d %H:%M:%S')</p>

    <h2>Summary</h2>
    <p>Total Tasks: 5</p>
    <p class="pass">Passed: $TOTAL_PASS</p>
    <p class="fail">Failed: $TOTAL_FAIL</p>

    <h2>Task Details</h2>
    <table>
        <tr>
            <th>Task</th>
            <th>Status</th>
            <th>Output</th>
            <th>Log</th>
        </tr>
        <tr>
            <td>Task 1: Data Augmentation</td>
            <td>$([ -f "data/augmented/train_full.pkl" ] && echo '<span class="pass">PASS</span>' || echo '<span class="fail">FAIL</span>')</td>
            <td>data/augmented/</td>
            <td><a href="../logs/task1_augmentation.log">View Log</a></td>
        </tr>
        <tr>
            <td>Task 2: Contrastive Optimization</td>
            <td>$([ -f "results/phase2_contrastive_results.json" ] && echo '<span class="pass">PASS</span>' || echo '<span class="fail">FAIL</span>')</td>
            <td>models/phase2_dual_best.pt</td>
            <td><a href="../logs/task2_contrastive.log">View Log</a></td>
        </tr>
        <tr>
            <td>Task 3: Knowledge Graph</td>
            <td>$([ -f "data/knowledge_graph/kg_full.gpickle" ] && echo '<span class="pass">PASS</span>' || echo '<span class="fail">FAIL</span>')</td>
            <td>data/knowledge_graph/</td>
            <td><a href="../logs/task3_kg.log">View Log</a></td>
        </tr>
        <tr>
            <td>Task 4: Tri-modal Fusion</td>
            <td>$([ -f "models/phase2_trimodal_best.pt" ] && echo '<span class="pass">PASS</span>' || echo '<span class="fail">FAIL</span>')</td>
            <td>models/phase2_trimodal_best.pt</td>
            <td><a href="../logs/task4_trimodal.log">View Log</a></td>
        </tr>
        <tr>
            <td>Task 5: Baseline Evaluation</td>
            <td>$([ -f "results/phase2_baseline_summary.csv" ] && echo '<span class="pass">PASS</span>' || echo '<span class="fail">FAIL</span>')</td>
            <td>results/phase2_baseline_summary.csv</td>
            <td><a href="../logs/task5_baselines.log">View Log</a></td>
        </tr>
    </table>
</body>
</html>
EOF

echo ""
echo "📊 HTML报告已生成: results/phase2_report.html"
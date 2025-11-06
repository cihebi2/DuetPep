"""
快速测试improved_heads.py的Bug修复
验证维度是否正确
"""

import torch
import sys
from pathlib import Path

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src" / "models"))

from improved_heads import create_improved_model

def test_model_forward():
    """测试模型前向传播"""
    print("="*60)
    print("测试improved_heads.py Bug修复")
    print("="*60)

    # 配置
    checkpoint_path = "/root/private_data/aa_peptide/student/checkpoints/teacher_stage2_ncaa/best_model.pt"

    # 测试不同的配置
    test_configs = [
        {
            "name": "Baseline (2-layer MLP + CLS pooling)",
            "head_type": "standard",
            "pooling_type": "cls"
        },
        {
            "name": "Deep MLP (3-layer) + CLS pooling",
            "head_type": "deep",
            "num_layers": 3,
            "pooling_type": "cls"
        },
        {
            "name": "Deep MLP (4-layer) + CLS pooling",
            "head_type": "deep",
            "num_layers": 4,
            "pooling_type": "cls"
        },
        {
            "name": "Standard head + Attention pooling",
            "head_type": "standard",
            "pooling_type": "attention"
        },
        {
            "name": "Standard head + MeanMax pooling",
            "head_type": "standard",
            "pooling_type": "meanmax"
        }
    ]

    for i, config in enumerate(test_configs, 1):
        print(f"\n{'-'*60}")
        print(f"测试 {i}/{len(test_configs)}: {config['name']}")
        print(f"{'-'*60}")

        try:
            # 创建模型
            model = create_improved_model(
                checkpoint_path=checkpoint_path,
                task_type="regression",
                freeze_encoder=False,
                dropout=0.1,
                head_type=config.get("head_type", "standard"),
                num_layers=config.get("num_layers", 3),
                pooling_type=config.get("pooling_type", "cls"),
                use_residual=True
            )

            model.eval()

            # 创建测试数据
            batch_size = 16
            seq_len = 31  # ncAA词表最大长度

            input_ids = torch.randint(0, 31, (batch_size, seq_len))
            attention_mask = torch.ones(batch_size, seq_len)

            # 前向传播
            with torch.no_grad():
                output = model(input_ids, attention_mask)

            # 验证输出维度
            print(f"✅ 前向传播成功")
            print(f"   输入维度: input_ids={input_ids.shape}, attention_mask={attention_mask.shape}")
            print(f"   输出维度: {output.shape}")
            print(f"   预期维度: torch.Size([{batch_size}])")

            if output.shape == torch.Size([batch_size]):
                print(f"✅ 维度正确！")
            else:
                print(f"❌ 维度错误！预期[{batch_size}]，实际{output.shape}")
                return False

        except Exception as e:
            print(f"❌ 测试失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    print(f"\n{'='*60}")
    print(f"✅ 所有测试通过！Bug已修复！")
    print(f"{'='*60}\n")
    return True

if __name__ == "__main__":
    success = test_model_forward()
    sys.exit(0 if success else 1)

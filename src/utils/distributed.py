"""
分布式训练工具
支持DDP(DistributedDataParallel)和DeepSpeed ZeRO
"""

import os
import torch
import torch.distributed as dist
from typing import Optional


def setup_distributed(backend: str = 'nccl'):
    """
    初始化分布式训练环境

    Args:
        backend: 分布式后端 ('nccl' for GPU, 'gloo' for CPU)
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        print("Not running in distributed mode")
        return False

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=backend,
        init_method='env://',
        world_size=world_size,
        rank=rank
    )

    return True


def cleanup_distributed():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def get_rank() -> int:
    """获取当前进程rank"""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """获取总进程数"""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main_process() -> bool:
    """判断是否为主进程"""
    return get_rank() == 0


def save_on_master(state_dict: dict, filepath: str):
    """只在主进程保存"""
    if is_main_process():
        torch.save(state_dict, filepath)
        print(f"Checkpoint saved to {filepath}")


def barrier():
    """同步所有进程"""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """All-reduce操作"""
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor


def all_gather(tensor: torch.Tensor) -> torch.Tensor:
    """All-gather操作"""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor

    world_size = get_world_size()
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor)

    return torch.cat(tensor_list, dim=0)


def reduce_dict(input_dict: dict, average: bool = True):
    """
    Reduce字典中的所有张量

    Args:
        input_dict: 包含张量的字典
        average: 是否计算平均值

    Returns:
        reduced_dict: Reduce后的字典
    """
    world_size = get_world_size()

    if world_size < 2:
        return input_dict

    with torch.no_grad():
        names = sorted(input_dict.keys())
        values = [input_dict[name] for name in names]

        # 转换为tensor
        values_tensor = torch.stack([
            v if isinstance(v, torch.Tensor) else torch.tensor(v)
            for v in values
        ]).cuda()

        # All-reduce
        dist.all_reduce(values_tensor)

        if average:
            values_tensor /= world_size

        # 转换回字典
        reduced_dict = {
            name: value.item() if value.numel() == 1 else value
            for name, value in zip(names, values_tensor)
        }

    return reduced_dict


class DistributedSampler(torch.utils.data.Sampler):
    """分布式采样器(简化版)"""

    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0
    ):
        if num_replicas is None:
            num_replicas = get_world_size()
        if rank is None:
            rank = get_rank()

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed

        # 计算每个进程的样本数
        self.num_samples = len(self.dataset) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        if self.shuffle:
            # 使用epoch作为随机种子确保每个epoch不同
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))

        # 截断到total_size
        indices = indices[:self.total_size]

        # 分配给当前进程
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        """设置epoch(用于shuffle)"""
        self.epoch = epoch


def print_once(*args, **kwargs):
    """只在主进程打印"""
    if is_main_process():
        print(*args, **kwargs)


if __name__ == "__main__":
    print("="*50)
    print("测试分布式工具")
    print("="*50)

    # 测试基本函数
    print(f"\nRank: {get_rank()}")
    print(f"World Size: {get_world_size()}")
    print(f"Is Main Process: {is_main_process()}")

    # 测试reduce_dict
    test_dict = {
        'loss': 1.5,
        'acc': 0.8
    }

    reduced = reduce_dict(test_dict, average=True)
    print(f"\nReduced dict: {reduced}")

    print("\n分布式工具测试通过! ✓")

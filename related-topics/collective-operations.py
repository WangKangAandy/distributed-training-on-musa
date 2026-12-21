"""用四个 CPU 进程演示八种集合通信。"""

import torch
import torch.distributed as dist


def run():
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size != 4:
        raise ValueError("本例需要四个进程，请用 --nproc-per-node=4")
    root = 2  # 广播、分发的源进程，收集、归约的目标进程
    results = {}

    # 2.1 同一份输入复制给所有进程。
    if rank == root:
        data = torch.tensor([10, 20, 30, 40])
    else:
        data = torch.empty(4, dtype=torch.int64)
    dist.broadcast(data, src=root)
    results["Broadcast"] = data.tolist()

    # 2.2 只有源进程提供发送列表。
    blocks = list(data.chunk(size)) if rank == root else None
    piece = torch.empty(1, dtype=data.dtype)
    dist.scatter(piece, scatter_list=blocks, src=root)
    results["Scatter"] = piece.tolist()

    # 2.3 只有目标进程分配接收列表。
    gathered = [torch.empty_like(piece) for _ in range(size)] if rank == root else None
    dist.gather(piece, gather_list=gathered, dst=root)
    results["Gather"] = torch.cat(gathered).tolist() if rank == root else None

    # 2.4 保留 piece，下一例还要使用它。
    total = piece.clone()
    dist.reduce(total, dst=root, op=dist.ReduceOp.SUM)
    results["Reduce"] = total.tolist() if rank == root else None

    # 3.1 每个进程都要准备接收列表。
    parts = [torch.empty_like(piece) for _ in range(size)]
    dist.all_gather(parts, piece)
    results["AllGather"] = torch.cat(parts).tolist()

    # 3.2 四个进程分别持有 1～4、5～8、9～12、13～16。
    x = torch.arange(1, 5) + 4 * rank
    full = x.clone()
    dist.all_reduce(full, op=dist.ReduceOp.SUM)
    results["AllReduce"] = full.tolist()

    # 3.3 每个进程只接收一个位置的和。
    shard = torch.empty(1, dtype=x.dtype)
    dist.reduce_scatter_tensor(shard, x, op=dist.ReduceOp.SUM)
    results["ReduceScatter"] = shard.tolist()

    # 3.4 输入按目标排列，输出按来源排列。
    received = torch.empty_like(x)
    dist.all_to_all_single(received, x)
    results["AllToAll"] = received.tolist()

    # 4.4 收集归约后的分片，核对完整结果。
    dist.all_gather(parts, shard)
    torch.testing.assert_close(torch.cat(parts), full)

    # 仅为统一打印，将小型结果交给 rank 0。
    rows = [None] * size if rank == 0 else None
    dist.gather_object(results, rows, dst=0)
    if rank == 0:
        for name in results:
            print(name)
            for i, row in enumerate(rows):
                if row[name] is not None:
                    print(f"  rank {i}: {row[name]}")


if __name__ == "__main__":
    dist.init_process_group(backend="gloo")
    try:
        run()
    finally:
        dist.destroy_process_group()
